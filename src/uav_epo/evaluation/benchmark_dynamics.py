"""Dynamics-aware paired EPO vs classical UAV planner benchmark.

All methods use the *same* MultiDroneBuildingEnv.step() simulator, with its
acceleration/speed/drag, swept static collisions, termination and goal test.
A* / RRT / A*+smooth / RRT* produce plans; the SAME waypoint follower runs
all geometric plans. EPO produces acceleration actions directly.

From the repository root:
    .\\venv\\Scripts\\python.exe -m src.uav_epo.evaluation.benchmark_dynamics --maps synthetic --methods astar rrt --problems 8

Each single-UAV flight starts from the same delivery-and-return mission.
Classical route planners use the full static map. Checkpoint evaluation
uses the checkpoint's realism and hazard settings for every method.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..baselines.astar import AStarGridPlanner
from ..baselines.common import euclidean_path_length
from ..baselines.execution import plan_full_mission
from ..baselines.rrt import RRTPlanner
from ..config import (
    BENCHMARK_EPISODE_STEPS,
    DEVICE,
    DRAG,
    DT,
    GOAL_RADIUS,
    MAX_ACC,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
    set_seed,
)
from ..envs.drone_env import make_benchmark_env
from .benchmark import benchmark_map_plot_path
from .metrics import benchmark_scenario_schedule, wilson_interval
from ..training.checkpoints import load_trained_epo_trainer

METHODS = ('epo', 'astar', 'rrt', 'astar_smooth', 'rrt_star')
LABELS = {'epo': 'EPO', 'astar': 'A*', 'rrt': 'RRT',
          'astar_smooth': 'A*+smooth', 'rrt_star': 'RRT*'}


@dataclass
class Flight:
    name: str
    outcome: str
    plan_found: bool
    planning_s: float
    control_s: float
    steps: int
    executed_length_m: float
    final_distance_m: float
    min_clearance_m: float
    path: list
    geometric_length_m: float = float('nan')

    def as_row(self, problem, map_name, d0):
        return {'problem': problem, 'map': map_name, 'algorithm': self.name,
                'mission_direct_m': d0, 'outcome': self.outcome,
                'success': int(self.outcome == 'success'),
                'collision': int(self.outcome in ('building', 'drone', 'hazard')),
                'timeout': int(self.outcome == 'timeout'),
                'planning_failure': int(self.outcome == 'no_path'),
                'plan_found': int(self.plan_found),
                'flight_time_s': self.steps * DT,
                'steps': self.steps, 'executed_path_m': self.executed_length_m,
                'geometric_path_m': self.geometric_length_m,
                'executed_path_ratio': (self.executed_length_m / d0 if self.outcome == 'success' and d0 > 0 else float('nan')),
                'final_distance_m': self.final_distance_m,
                'min_clearance_m': self.min_clearance_m,
                'planning_time_s': self.planning_s,
                'controller_time_s': self.control_s,
                'total_decision_time_s': self.planning_s + self.control_s,
                'mean_controller_ms': 1000 * self.control_s / max(1, self.steps)}


class WaypointFollower:
    """One deterministic velocity/PD-like controller for ALL geometric planners.

    Tracks a point ahead along the polyline (not just the next corner), brakes
    for tight turns and for the final goal, and converts desired velocity to a
    physical acceleration action with drag feed-forward.
    """
    def __init__(self, path, lookahead=4.0, kp=1.8, kd=1.4, cruise=0.85,
                 corner_speed=2.5):
        self.path = np.asarray(path, dtype=np.float64).reshape(-1, 3)
        self.lookahead = float(lookahead)
        self.kp = float(kp)
        self.kd = float(kd)
        self.cruise = float(cruise)
        self.corner_speed = float(corner_speed)
        self.index = 0
        self.lengths = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.lengths)])

    def action(self, pos, vel, goal):
        pos = np.asarray(pos, dtype=np.float64)
        vel = np.asarray(vel, dtype=np.float64)
        # Advance only when passing/approaching a segment end. Never jump over
        # an unreached corner merely because a later waypoint is closer.
        while self.index < len(self.path) - 2:
            a, b = self.path[self.index:self.index + 2]
            v = b - a
            frac = np.dot(pos - a, v) / max(float(v @ v), 1e-9)
            if frac > 0.98 or np.linalg.norm(pos - b) < max(1.0, self.lookahead * 0.4):
                self.index += 1
            else:
                break
        a, b = self.path[self.index:self.index + 2]
        v = b - a
        frac = float(np.clip(np.dot(pos - a, v) / max(float(v @ v), 1e-9), 0.0, 1.0))
        progress = self.cum[self.index] + frac * self.lengths[self.index]
        target_s = min(progress + self.lookahead, self.cum[-1])
        k = min(int(np.searchsorted(self.cum, target_s, side='right')) - 1, len(self.lengths) - 1)
        k = max(0, k)
        t = (target_s - self.cum[k]) / max(float(self.lengths[k]), 1e-9)
        target = self.path[k] + t * (self.path[k + 1] - self.path[k])
        remaining = float(np.linalg.norm(np.asarray(goal, dtype=float) - pos))
        err = target - pos
        dist = float(np.linalg.norm(err))
        # Stop within goal-radius: low speed near goal avoids overshooting.
        stop_distance = max(remaining - GOAL_RADIUS * 0.5, 0.0)
        desired_speed = min(MAX_SPEED * self.cruise,
                            math.sqrt(max(0.0, 2.0 * (0.65 * MAX_ACC) * stop_distance)))
        # Reduce speed when turning sharply at a nearby waypoint.
        if self.index < len(self.path) - 2:
            d1 = self.path[self.index + 1] - self.path[self.index]
            d2 = self.path[self.index + 2] - self.path[self.index + 1]
            cosang = float(np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-9))
            corner_dist = np.linalg.norm(pos - self.path[self.index + 1])
            if cosang < 0.7 and corner_dist < 2.5 * self.lookahead:
                desired_speed = min(desired_speed, self.corner_speed + corner_dist * 0.3)
        desired_v = err / max(dist, 1e-9) * min(desired_speed, self.kp * dist)
        # Acceleration PD + drag compensation, clipped identically by env.step().
        acc = self.kd * (desired_v - vel) / DT + DRAG * vel
        return np.clip(acc / MAX_ACC, -1.0, 1.0).astype(np.float32)


def restore_state(env, state):
    """Reset the exact same initial state before EVERY algorithm."""
    env.set_state(state)
    env.steps = 0
    env.crop_steps = 0
    env.crop_life_cur = max(env.crop_life_cur, env.max_episode_steps + 2)
    return env._get_obs()


def fly(env, state, name, plan=None, trainer=None, max_steps=MAX_EPISODE_STEPS,
        lookahead=4.0, kp=1.8, kd=1.4, cruise=0.85, noise_seed=0, hazard_controller=None):
    """Replay physical UAV. Only recorded info['final_pos'] is used after step
    because the environment automatically respawns a finished agent."""
    env.reseed_noise(noise_seed)
    obs = restore_state(env, state)
    pos0 = state['pos'][0].copy()
    home = state['home'][0]
    path = [pos0]
    min_clear = float(env.map.clearance_many(np.asarray([pos0]))[0])
    if trainer is None:
        if plan is None or not plan.extra.get('return_planned'):
            return Flight(name, 'no_path', False,
                          float(plan.planning_time) if plan is not None else 0.,
                          0., 0, 0., float(np.linalg.norm(pos0 - home)), min_clear, path)
        split = plan.extra['delivery_index']
        follower = WaypointFollower(plan.path[:split + 1], lookahead=lookahead, kp=kp, kd=kd, cruise=cruise)
        plan_time = plan.planning_time
        geom_len = plan.path_length
    else:
        follower = None
        plan_time = 0.
        geom_len = float('nan')
        phi = trainer.phi[0:1]
    control_time = 0.
    outcome = 'timeout'
    for step in range(max_steps):
        t0 = time.perf_counter()
        if follower is not None:
            world_action = follower.action(env.est_pos(terminal=True)[0], env.est_vel()[0], env.goal[0])
            action = env.world_to_local(world_action[None])[0]
        else:
            import torch
            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                act, _, _ = trainer.policy.act(o, phi, deterministic=True)
                action = act.cpu().numpy()[0]  # CPU synchronisation included in timing
        control_time += time.perf_counter() - t0
        hazard_actions = hazard_controller(env) if hazard_controller is not None else None
        obs, _, terminated, truncated, info = env.step(action[None], hazard_actions=hazard_actions)
        actual = info['final_pos'][0].copy()
        path.append(actual)
        if follower is not None and info['delivery_reached'][0]:
            follower = WaypointFollower([actual, *plan.path[split + 1:]],
                                        lookahead=lookahead, kp=kp, kd=kd, cruise=cruise)
        min_clear = min(min_clear, float(env.map.clearance_many(actual[None])[0]))
        if bool(info['reached'][0]):
            outcome = 'success'
        elif bool(info['drone_hit'][0]):
            outcome = 'drone'
        elif bool(info['building_hit'][0]):
            outcome = 'building'
        elif bool(info['hazard_hit'][0]):
            outcome = 'hazard'
        if bool(terminated[0] or truncated[0]):
            break
    return Flight(name, outcome, True, float(plan_time), control_time,
                  len(path) - 1, euclidean_path_length(path),
                  float(np.linalg.norm(path[-1] - home)), min_clear, path, float(geom_len))


def planners(args):
    objects = {}
    if 'astar' in args.methods:
        objects['astar'] = AStarGridPlanner(max_cells=args.astar_max_cells)
    if 'rrt' in args.methods:
        objects['rrt'] = RRTPlanner(max_iterations=args.rrt_iters)
    if 'astar_smooth' in args.methods:
        from ..baselines.astar import AStarSmoothPlanner
        objects['astar_smooth'] = AStarSmoothPlanner(max_cells=args.astar_max_cells)
    if 'rrt_star' in args.methods:
        from ..baselines.rrt import RRTStarPlanner
        objects['rrt_star'] = RRTStarPlanner(max_iterations=args.rrt_iters, seed=args.seed)
    return objects


def plot_first(env, flights, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    # Display a 2D occupancy backdrop; geometrically correct collision is 3D.
    ax.imshow(env.map.H.T, origin='lower', interpolation='nearest', cmap='Greys',
              extent=[env.map.xmin, env.map.xmin + env.map.nx * env.map.res,
                      env.map.ymin, env.map.ymin + env.map.ny * env.map.res], alpha=0.38)
    styles = ['-', '--', '-.', (0, (6, 2, 1, 2)), (0, (3, 2))]
    marks = ['o', 's', '^', 'D', 'v']
    for idx, f in enumerate(flights):
        if len(f.path) < 2:
            continue
        p = np.asarray(f.path)
        ax.plot(p[:, 0], p[:, 1], color='black', linestyle=styles[idx % len(styles)],
                marker=marks[idx % len(marks)], markevery=max(1, len(p) // 14),
                markersize=3.5, markerfacecolor='white', linewidth=1.25,
                label=f'{f.name}: {f.outcome}')
    if flights:
        ax.scatter(*flights[0].path[0][:2], s=55, marker='o', facecolors='white', edgecolors='black', zorder=6, label='start')
        # All methods share the same goal, recovered from the active crop.
        goal = np.asarray(getattr(env, '_plot_goal', flights[0].path[-1]))
        ax.scatter(goal[0], goal[1], s=65, marker='x', color='black', zorder=6, label='delivery')
        ax.scatter(*env.home[0, :2], s=65, marker='s', color='black', zorder=6, label='home')
    ax.set(xlabel='x [m]', ylabel='y [m]', title='Executed delivery and return trajectories')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25, ls='--')
    ax.legend(fontsize=8, facecolor='white', edgecolor='black')
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=250, facecolor='white')
    plt.close(fig)


def summarize(rows, algorithms):
    report = {}
    for alg in algorithms:
        rr = [r for r in rows if r['algorithm'] == LABELS[alg]]
        n = len(rr)
        k = sum(r['success'] for r in rr)
        lo, hi = wilson_interval(k, n)
        successful = [r for r in rr if r['success']]
        report[LABELS[alg]] = {
            'problems': n, 'success_rate': k / n if n else None,
            'success_wilson_95': [lo, hi],
            'collision_rate': sum(r['collision'] for r in rr) / n if n else None,
            'timeout_rate': sum(r['timeout'] for r in rr) / n if n else None,
            'planning_failure_rate': sum(r['planning_failure'] for r in rr) / n if n else None,
            'mean_flight_time_success_s': float(np.mean([r['flight_time_s'] for r in successful])) if successful else None,
            'mean_executed_path_success_m': float(np.mean([r['executed_path_m'] for r in successful])) if successful else None,
            'mean_executed_ratio_success': float(np.mean([r['executed_path_ratio'] for r in successful])) if successful else None,
            'mean_planning_time_s': float(np.mean([r['planning_time_s'] for r in rr])) if rr else None,
            'mean_controller_time_s': float(np.mean([r['controller_time_s'] for r in rr])) if rr else None,
        }
    # Paired ratio only on problems successfully completed by ALL methods.
    paired = []
    for p in sorted({r['problem'] for r in rows}):
        matching = [r for r in rows if r['problem'] == p]
        if len(matching) == len(algorithms) and all(r['success'] for r in matching):
            paired.extend(matching)
    report['paired_all_success_n'] = len(paired) // len(algorithms)
    report['paired_executed_ratio'] = {
        LABELS[a]: float(np.mean([r['executed_path_ratio'] for r in paired if r['algorithm'] == LABELS[a]]))
        if paired else None for a in algorithms}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--maps', nargs='+', default=['synthetic'])
    parser.add_argument('--ckpt', help='Trained EPO checkpoint; required if methods include epo')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['epo', 'astar', 'rrt'],
                        help='Use --methods astar rrt for a baseline-only smoke test')
    parser.add_argument('--problems', type=int, default=100)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--max-steps', type=int, default=BENCHMARK_EPISODE_STEPS)
    parser.add_argument('--astar-max-cells', type=int, default=40000)
    parser.add_argument('--rrt-iters', type=int, default=4000)
    parser.add_argument('--lookahead', type=float, default=4.0)
    parser.add_argument('--kp', type=float, default=1.8)
    parser.add_argument('--kd', type=float, default=1.4)
    parser.add_argument('--cruise', type=float, default=0.85)
    parser.add_argument('--output-dir', default='dynamics_benchmark')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args(argv)
    if args.problems < 1 or args.max_steps < 1:
        parser.error('--problems and --max-steps must be positive')
    if args.problems < len(args.maps):
        parser.error('--problems must allow at least one scenario per map')
    if len(set(args.methods)) != len(args.methods):
        parser.error('--methods cannot contain duplicates')
    if 'epo' in args.methods and not args.ckpt:
        parser.error('EPO requires --ckpt; or omit epo with --methods astar rrt')
    set_seed(args.seed)
    trainer = load_trained_epo_trainer(args.ckpt, geojson_paths=args.maps) if args.ckpt and 'epo' in args.methods else None
    if trainer is not None:
        trainer.policy.eval()
    # Checkpoint/trainer construction consumes random numbers; keep map/task
    # sampling independent of whether EPO is included.
    set_seed(args.seed)
    env = make_benchmark_env(
        args.maps, num_drones=1, max_episode_steps=args.max_steps,
        realism=trainer.realism if trainer else None,
        hazard_mode=trainer.hazard_mode if trainer else 'off',
        hazard_stage=trainer.hazard_stage if trainer else 0,
        pedestrian_hazards=trainer.envs[0].pedestrian_hazards if trainer else False,
    )
    hazard_controller = trainer.act_hazards if trainer else None
    sources = tuple(env.sources)
    algorithms = planners(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (map_index, mission_range) in enumerate(benchmark_scenario_schedule(len(sources), args.problems)):
        env.sources = [sources[map_index]]
        env.set_mission_range(*mission_range)
        env.reset()
        map_name = Path(env.geojson_path).name
        state = env.get_state()
        start, goal, home = state['pos'][0], state['delivery_goal'][0], state['home'][0]
        d0 = float(np.linalg.norm(start - goal) + np.linalg.norm(goal - home))
        flights = []
        for key in args.methods:
            if key == 'epo':
                fl = fly(env, state, LABELS[key], trainer=trainer, max_steps=args.max_steps,
                         noise_seed=args.seed + i, hazard_controller=hazard_controller)
            else:
                # Restore the shared start state before planning.
                restore_state(env, state)
                # Deterministically vary RRT* seed across problems, but reproduce
                # every result when rerunning this benchmark with the same seed.
                if key == 'rrt_star':
                    algorithms[key].seed = args.seed + i
                plan = plan_full_mission(algorithms[key], env, start, goal, home)
                fl = fly(env, state, LABELS[key], plan=plan, max_steps=args.max_steps,
                         lookahead=args.lookahead, kp=args.kp, kd=args.kd, cruise=args.cruise,
                         noise_seed=args.seed + i, hazard_controller=hazard_controller)
            flights.append(fl)
            rows.append(fl.as_row(i, map_name, d0))
        if i < len(sources) and not args.no_plot:
            restore_state(env, state)
            env._plot_goal = goal.copy()
            plot = benchmark_map_plot_path(output / 'executed_paths.png', map_name, len(sources))
            plot_first(env, flights, plot)
        print(f'{i + 1:>3}/{args.problems}: ' + ', '.join(f'{f.name}={f.outcome}' for f in flights), flush=True)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    report = summarize(rows, args.methods)
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\n=== Dynamics benchmark (success = delivery and low-speed landing) ===')
    for key in args.methods:
        s = report[LABELS[key]]
        print(f'{LABELS[key]:<14} success={s["success_rate"]:.3f} '
              f'collision={s["collision_rate"]:.3f} timeout={s["timeout_rate"]:.3f} '
              f'plan_failed={s["planning_failure_rate"]:.3f}')
    print(f'Paired all-success scenarios: {report["paired_all_success_n"]}')
    print(f'Wrote {output / "results.csv"} and {output / "summary.json"}')
    return report


if __name__ == '__main__':
    main()
