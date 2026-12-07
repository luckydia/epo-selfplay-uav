"""Paired single-UAV benchmark of the learned policy and classical baselines."""


from dataclasses import asdict
from pathlib import Path
from typing import Any
import random
import time

import numpy as np
import torch

from ..baselines.astar import AStarGridPlanner
from ..baselines.common import PlannerResult, euclidean_path_length
from ..baselines.execution import execute_planned_mission, plan_full_mission
from ..baselines.rrt import RRTPlanner
from ..config import (
    BENCHMARK_EPISODE_STEPS,
    BENCHMARK_METHODS,
    BENCHMARK_MISSION_BINS,
    DEVICE,
    IMG_DIR,
    MAX_EPISODE_STEPS,
    Realism,
    TEST_GEOJSON_PATHS,
    WANDB_ENTITY,
    WANDB_MODE,
    WANDB_PROJECT,
    WANDB_TAGS,
    _wandb_active,
    collect_hyperparameters,
    logger,
    normalize_geojson_paths,
    wandb,
)
from ..envs.drone_env import MultiDroneBuildingEnv, make_benchmark_env
from ..training.checkpoints import load_trained_epo_trainer
from ..training.epo_trainer import EPOSelfPlayTrainer
from ..visualization.trajectories import plot_benchmark_paths
from .fleet_safety import evaluate_multidrone_safety
from .metrics import benchmark_scenario_schedule, save_results_csv, summarize_benchmark
from .policy_test import select_eval_latent

def benchmark_map_plot_path(path: Path, map_name: str, map_count: int) -> Path:
    """Keep the single-map filename and identify the map in multi-map plots."""
    if map_count == 1:
        return path
    return path.with_stem(f"{path.stem}_{Path(map_name).stem}")

@torch.no_grad()
def evaluate_epo_on_problem(
    trainer: EPOSelfPlayTrainer, env: MultiDroneBuildingEnv, saved_state: dict[str, np.ndarray], max_steps: int = MAX_EPISODE_STEPS,
    noise_seed: int | None = None,
) -> PlannerResult:
    """Evaluate the complete mission: delivery, return, and low-speed pad landing.

    This is a SINGLE-DRONE navigation comparison. Inter-drone safety is assessed
    separately by evaluate_multidrone_safety(), not inferred from this rollout.
    """
    t0 = time.time()
    t_inf = 0.0
    env.set_state(saved_state)
    env.steps = 0
    if noise_seed is not None:
        env.reseed_noise(noise_seed)
    start, home = env.pos[0].copy(), env.home[0].copy()
    obs = env._get_obs()
    phi = trainer.phi[trainer.eval_phi:trainer.eval_phi + 1]
    path = [start]
    completed = collided = delivered = timed_out = False
    hazard_collisions = hazard_near_misses = 0
    bird_collisions = pedestrian_collisions = 0
    bird_near_misses = pedestrian_near_misses = 0
    min_hazard_separation = float("inf")
    delivery_index = None
    final_pos = start
    for _ in range(max_steps):
        ti = time.time()
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
        a = trainer.policy.mean_action(o, phi.expand(o.shape[0], -1))
        a_np = a.cpu().numpy()
        t_inf += time.time() - ti
        obs, _, term, trunc, info = env.step(a_np, hazard_actions=trainer.act_hazards(env, deterministic=True))
        final_pos = info["final_pos"][0].copy()
        path.append(final_pos)
        if info["delivery_reached"][0]:
            delivered = True
            delivery_index = len(path) - 1
        completed = bool(info["reached"][0])
        collided = bool(info["collided"][0])
        hazard_collisions += int(info["hazard_hit"][0])
        hazard_near_misses += int(info["hazard_near_miss"][0])
        bird_collisions += int(info.get("n_bird_collisions", 0))
        pedestrian_collisions += int(info.get("n_pedestrian_collisions", 0))
        bird_near_misses += int(info.get("n_bird_near_misses", 0))
        pedestrian_near_misses += int(info.get("n_pedestrian_near_misses", 0))
        min_hazard_separation = min(min_hazard_separation, float(info["min_hazard_separation"][0]))
        timed_out = bool(trunc[0])
        if term[0] or trunc[0]:
            break
    return PlannerResult(
        "EPO-self-play", completed and delivered and not collided, path,
        euclidean_path_length(path), t_inf, len(path) - 1, float(np.linalg.norm(final_pos - home)),
        not collided,
        {"evaluated_phi": trainer.eval_phi, "delivery_reached": delivered, "landing_success": completed,
         "timeout": timed_out, "delivery_index": delivery_index,
         "hazard_collisions": hazard_collisions, "hazard_near_misses": hazard_near_misses,
         "bird_collisions": bird_collisions, "pedestrian_collisions": pedestrian_collisions,
         "bird_near_misses": bird_near_misses, "pedestrian_near_misses": pedestrian_near_misses,
          "minimum_hazard_separation_m": (min_hazard_separation if np.isfinite(min_hazard_separation)
                                          else float("nan")),
         "home_x": float(home[0]), "home_y": float(home[1]), "home_z": float(home[2]),
         "wall_time": time.time() - t0, "ms_per_decision": 1000.0 * t_inf / max(1, len(path) - 1)},
    )

def print_benchmark(result: dict[str, Any], algs: list[str], n_problems: int) -> None:
    summ = result["summary"]
    print(f"\n=== Full-mission benchmark: {n_problems} problems ===")
    if result.get("executed_baselines", False):
        print("All methods attempt delivery, return, and low-speed landing in the same simulator.")
        print("Route planners use the full map. APF probes map clearance and APF/ORCA use exact hazard kinematics.")
    else:
        print("EPO executes delivery and landing. Classical planners report static two-leg feasibility.")
    rl = result.get("realism", {})
    hazard_counts = result.get("hazard_encounters", {})
    if result.get("hazard_mode", "off") != "off":
        print(f"Hazard mode: {result['hazard_mode']} | bird collisions/near misses "
              f"{hazard_counts.get('bird_collisions', 0)}/{hazard_counts.get('bird_near_misses', 0)} | "
              f"pedestrian collisions/near misses "
              f"{hazard_counts.get('pedestrian_collisions', 0)}/{hazard_counts.get('pedestrian_near_misses', 0)} | "
              f"minimum separation {hazard_counts.get('minimum_separation_m', float('nan')):.2f} m")
    print(f"Realism: {'ON' if rl.get('enabled') else 'off'}" + (
        f" (pos sigma {rl['pos_sigma_min']:.0f}-{rl['pos_sigma_max']:.0f} m, canyon bias <= {rl['bias_max']:.0f} m, delay "
        f"{1000 * rl['delay_min']:.0f}-{1000 * rl['delay_max']:.0f} ms, wind <= {rl['wind_max']:.0f} m/s, air speed <= "
        f"{rl['max_speed']:.0f} m/s)" if rl.get("enabled") else ""))
    print("Path ratio denominator = direct outbound + direct return distance.")
    print(" algorithm       | success [95% CI]        | delivery | landing | collision-free | path/direct | compute time")
    for a in algs:
        d = summ[a]
        print(f" {a:<15} | {d['success_rate']:.3f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]   |"
              f" {d['delivery_rate']:8.3f} | {d['landing_rate']:7.3f} | {d['collision_free_rate']:14.3f} | "
              f"{d['mean_ratio_success']:11.2f} | {d['mean_time_sec'] * 1000:8.1f} ms")
    pr = result["paired"]
    print(f"\n paired path / straight-line distance on the {pr['n_paired']} problems solved by ALL methods: "
          + " | ".join(f"{a} {pr[a]:.2f}" for a in algs))
    print("\n success by direct round-trip distance (n per bin in brackets):")
    for label, d in result["by_bin"].items():
        n = int(d[algs[0]]["n"])
        print(f"   {label:>10} (n={n:3d}) | " + " | ".join(f"{a} {d[a]['success_rate']:.2f}" for a in algs))
    if len(result["by_map"]) > 1:
        print("\n success by map:")
        for name, d in result["by_map"].items():
            print(f"   {name:<28} | " + " | ".join(f"{a} {d[a]['success_rate']:.2f} (n={int(d[a]['n'])})" for a in algs))
    print(" time = policy inference, or baseline planning plus any flight controller compute.")
    safety = result.get("multidrone_safety")
    if safety:
        print("\n=== Separate multi-drone swept-safety evaluation: EPO only ===")
        for k, v in safety.items():
            print(f" {k}: {v}")
        print(" Pair-steps count exposure; encounters use 6 m entry and 7.5 m re-arm hysteresis.\n")

def compare_epo_with_astar_rrt(
    trainer: EPOSelfPlayTrainer,
    geojson_paths: list[str] | None = None,
    n_problems: int = 100,
    astar_max_cells: int = 40000,
    rrt_iterations: int = 4000,
    planning_altitude: float | None = None,
    plot_path: str | None = str(IMG_DIR / "benchmark_paths.png"),
    csv_path: str | None = str(IMG_DIR / "benchmark_problems.csv"),
    log_to_wandb: bool = False,
    stratified: bool = True,
    safety_scenarios: int = 10,
    safety_steps: int = 2 * BENCHMARK_EPISODE_STEPS,
    execute_baselines: bool = True,
    methods: tuple[str, ...] = ("astar", "rrt"),
    seed: int = 0,
) -> dict[str, Any]:
    """Compare selected baselines and a checkpoint on paired full missions."""
    if n_problems < 1 or not methods or len(set(methods)) != len(methods) or set(methods) - set(BENCHMARK_METHODS):
        raise ValueError("Specify a positive problem count and unique benchmark methods")
    if not execute_baselines and {"apf", "orca"}.intersection(methods):
        raise ValueError("APF and ORCA require executed flights")
    if "astar_smooth" in methods:
        from ..baselines.astar import AStarSmoothPlanner
    if "rrt_star" in methods:
        from ..baselines.rrt import RRTStarPlanner
    if "apf" in methods:
        from ..baselines.apf import APFPlanner
    if "orca" in methods:
        from ..baselines.orca import ORCAPlanner

    labels = dict(zip(BENCHMARK_METHODS, ("A*", "RRT", "A*+smooth", "RRT*", "APF", "ORCA")))
    algs = ["EPO-self-play", *(labels[method] for method in methods)]
    planners = {}
    for method in methods:
        if method == "astar":
            planners[method] = AStarGridPlanner(max_cells=astar_max_cells)
        elif method == "rrt":
            planners[method] = RRTPlanner(max_iterations=rrt_iterations)
        elif method == "astar_smooth":
            planners[method] = AStarSmoothPlanner(max_cells=astar_max_cells)
        elif method == "rrt_star":
            planners[method] = RRTStarPlanner(max_iterations=rrt_iterations)
        elif method == "apf":
            planners[method] = APFPlanner()
        elif method == "orca":
            planners[method] = ORCAPlanner(reciprocal=False, max_cells=astar_max_cells)
    paths = normalize_geojson_paths(TEST_GEOJSON_PATHS if geojson_paths is None else geojson_paths)
    schedule = benchmark_scenario_schedule(len(paths), n_problems)
    if safety_scenarios > 0 and safety_steps > 0:
        benchmark_scenario_schedule(len(paths), safety_scenarios, "safety scenarios")
    random.seed(seed)
    np.random.seed(seed)
    env = make_benchmark_env(paths, num_drones=1, realism=trainer.realism,
                               hazard_mode=trainer.envs[0].hazard_mode, hazard_stage=trainer.hazard_stage,
                               pedestrian_hazards=trainer.envs[0].pedestrian_hazards)
    records: list[dict[str, Any]] = []
    sources = tuple(env.sources)
    plot_files_by_map: dict[str, dict[str, str]] = {}
    for k, (map_index, mission_range) in enumerate(schedule):
        env.sources = [sources[map_index]]
        if stratified:
            env.set_mission_range(*mission_range)
        env.reset()
        map_name = Path(env.geojson_path).name
        state = env.get_state()
        start, goal, home = env.pos[0].copy(), env.delivery_goal[0].copy(), env.home[0].copy()
        d0 = float(np.linalg.norm(goal - start))
        mission_direct = d0 + float(np.linalg.norm(home - goal))
        xmin, xmax, ymin, ymax = env.bounds[:4]
        noise_seed = 1000 + seed + k
        rng_state = random.getstate(), np.random.get_state()
        results = [evaluate_epo_on_problem(trainer, env, state, max_steps=env.max_episode_steps, noise_seed=noise_seed)]
        for method, planner in planners.items():
            env.set_state(state)
            random.setstate(rng_state[0])
            np.random.set_state(rng_state[1])
            if method in ("rrt_star", "apf"):
                planner.seed = seed + k
            route_planner = planner.global_planner if method == "orca" else planner
            plan = None if method == "apf" else plan_full_mission(
                route_planner, env, start, goal, home, planning_altitude,
            )
            if plan is not None:
                plan.algorithm = labels[method]
            if execute_baselines:
                random.setstate(rng_state[0])
                np.random.set_state(rng_state[1])
                plan = execute_planned_mission(
                    env, plan, state, max_steps=env.max_episode_steps,
                    noise_seed=noise_seed, hazard_controller=trainer.act_hazards,
                    apf=planner if method == "apf" else None, orca=planner if method == "orca" else None,
                )
            results.append(plan)
        random.setstate(rng_state[0])
        np.random.set_state(rng_state[1])
        rec: dict[str, Any] = {
            "problem": k, "map": map_name, "d0": d0, "mission_direct": mission_direct,
            "evaluated_phi": trainer.eval_phi, "crop_width_m": xmax - xmin, "crop_height_m": ymax - ymin, "alg": {},
        }
        for r in results:
            rec["alg"][r.algorithm] = {
                "success": bool(r.success), "collision_free": bool(r.collision_free),
                "length": float(r.path_length) if r.success else float("nan"),
                "ratio": float(r.path_length / max(mission_direct, 1e-6)) if r.success else float("nan"),
                "delivery_reached": bool(r.extra.get("delivery_reached", False)),
                "landing_success": (bool(r.extra["landing_success"]) if not r.extra.get("static_geometric_only", False) else None),
                "time": float(r.planning_time), "steps": int(r.steps),
                "executed": bool(r.extra.get("executed", r.algorithm == "EPO-self-play")),
                "hazard_collisions": int(r.extra.get("hazard_collisions", 0)),
                "hazard_near_misses": int(r.extra.get("hazard_near_misses", 0)),
                "bird_collisions": int(r.extra.get("bird_collisions", 0)),
                "pedestrian_collisions": int(r.extra.get("pedestrian_collisions", 0)),
                "bird_near_misses": int(r.extra.get("bird_near_misses", 0)),
                "pedestrian_near_misses": int(r.extra.get("pedestrian_near_misses", 0)),
                "minimum_hazard_separation_m": float(r.extra.get("minimum_hazard_separation_m", float("nan"))),
            }
        records.append(rec)
        if plot_path and k < len(sources):
            map_plot = benchmark_map_plot_path(Path(plot_path), map_name, len(sources))
            env.set_state(state)
            plot_files_by_map[map_name] = plot_benchmark_paths(env, results, str(map_plot))

    result = summarize_benchmark(records, algs, BENCHMARK_MISSION_BINS)
    result["plots_by_map"] = {name: files["3d"] for name, files in plot_files_by_map.items()}
    result["plot_files_by_map"] = plot_files_by_map
    result["records"] = records
    result["executed_baselines"] = bool(execute_baselines)
    result["realism"] = asdict(trainer.realism)
    result["hazard_mode"] = trainer.envs[0].hazard_mode
    result["evaluated_phi"] = trainer.eval_phi
    result["hazard_encounters"] = {
        "collisions": int(sum(rec["alg"]["EPO-self-play"]["hazard_collisions"] for rec in records)),
        "near_misses": int(sum(rec["alg"]["EPO-self-play"]["hazard_near_misses"] for rec in records)),
        "bird_collisions": int(sum(rec["alg"]["EPO-self-play"]["bird_collisions"] for rec in records)),
        "pedestrian_collisions": int(sum(rec["alg"]["EPO-self-play"]["pedestrian_collisions"] for rec in records)),
        "bird_near_misses": int(sum(rec["alg"]["EPO-self-play"]["bird_near_misses"] for rec in records)),
        "pedestrian_near_misses": int(sum(rec["alg"]["EPO-self-play"]["pedestrian_near_misses"] for rec in records)),
        "minimum_separation_m": float(np.min([
            rec["alg"]["EPO-self-play"]["minimum_hazard_separation_m"] for rec in records
            if np.isfinite(rec["alg"]["EPO-self-play"]["minimum_hazard_separation_m"])
        ])) if any(np.isfinite(rec["alg"]["EPO-self-play"]["minimum_hazard_separation_m"])
                   for rec in records) else float("nan"),
    }
    if safety_scenarios > 0:
        result["multidrone_safety"] = evaluate_multidrone_safety(
            trainer, paths,
            n_scenarios=safety_scenarios, steps=safety_steps)
    print_benchmark(result, algs, n_problems)
    if csv_path:
        rows = []
        for r in records:
            row = {key: value for key, value in r.items() if key != "alg"}
            for a in algs:
                for key, v in r["alg"][a].items():
                    row[f"{a}/{key}"] = v
            rows.append(row)
        save_results_csv(rows, csv_path)
    if log_to_wandb and _wandb_active():
        def clean(x):                                   # NaN becomes None so tables and charts do not break
            return None if isinstance(x, float) and np.isnan(x) else x
        summ = result["summary"]
        data: dict[str, Any] = {f"benchmark/{a}/{k}": clean(v) for a, d in summ.items() for k, v in d.items()}
        data["benchmark/summary_table"] = wandb.Table(
            columns=["algorithm", "n", "success_rate", "ci_low", "ci_high", "delivery_rate", "landing_rate",
                     "collision_free_rate", "mean_ratio_success", "mean_time_sec"],
            data=[[a] + [clean(d[c]) for c in ("n", "success_rate", "ci_low", "ci_high", "delivery_rate", "landing_rate",
                                               "collision_free_rate", "mean_ratio_success", "mean_time_sec")] for a, d in summ.items()])
        data["benchmark/by_distance_table"] = wandb.Table(
            columns=["distance_bin", "algorithm", "n", "success_rate"],
            data=[[label, a, d[a]["n"], clean(d[a]["success_rate"])] for label, d in result["by_bin"].items() for a in algs])
        for k, v in result.get("multidrone_safety", {}).items():
            data[f"benchmark/multidrone_safety/{k}"] = clean(v)
        data["benchmark/paired_path_ratio"] = {a: clean(result["paired"][a]) for a in algs}
        data.update({f"benchmark/hazards/{k}": clean(v) for k, v in result.get("hazard_encounters", {}).items()})
        for map_name, files in plot_files_by_map.items():
            media_key = "benchmark/paths" if len(sources) == 1 else f"benchmark/paths/{Path(map_name).stem}"
            data[media_key] = wandb.Image(files["3d"])
            for view in ("topdown", "altitude"):
                data[f"{media_key}/{view}"] = wandb.Image(files[view])
        wandb.log(data)
        for a, d in summ.items():
            for k, v in d.items():
                wandb.run.summary[f"benchmark/{a}/{k}"] = clean(v)
    return result

def benchmark_checkpoint(
    checkpoint_path: str,
    geojson_paths: list[str] | None = None,
    n_problems: int = 100,
    safety_scenarios: int = 10,
    safety_steps: int = 2 * BENCHMARK_EPISODE_STEPS,
    use_wandb: bool = False,
    wandb_project: str = WANDB_PROJECT,
    wandb_run_name: str | None = None,
    wandb_entity: str | None = WANDB_ENTITY,
    wandb_mode: str | None = WANDB_MODE,
    wandb_tags: list[str] | None = None,
    realism: Realism | None = None,
    execute_baselines: bool = True,
    phi: str = "master",
    pedestrian_hazards: bool | None = None,
    methods: tuple[str, ...] = ("astar", "rrt"),
    rrt_iterations: int = 4000,
    out_dir: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """geojson_paths = the maps the benchmark runs on (pass maps the policy was not trained on for generalisation)."""
    geojson_paths = normalize_geojson_paths(TEST_GEOJSON_PATHS if geojson_paths is None else geojson_paths)
    benchmark_scenario_schedule(len(geojson_paths), n_problems)
    if safety_scenarios > 0 and safety_steps > 0:
        benchmark_scenario_schedule(len(geojson_paths), safety_scenarios, "safety scenarios")
    trainer = load_trained_epo_trainer(checkpoint_path, geojson_paths, realism=realism,
                                       pedestrian_hazards=pedestrian_hazards)
    select_eval_latent(trainer, phi)      # no training run is created here
    run = None
    if use_wandb and wandb is not None:
        try:
            run = wandb.init(
                project=wandb_project, name=wandb_run_name, entity=wandb_entity, mode=wandb_mode,
                job_type="benchmark", tags=list(wandb_tags if wandb_tags is not None else WANDB_TAGS) + ["benchmark"],
                config={"checkpoint": str(checkpoint_path), "n_problems": n_problems,
                        "checkpoint_iteration": trainer.iteration, "hyper": collect_hyperparameters()},
            )
        except Exception as exc:
            logger.warning(f"[wandb] init failed ({exc}); benchmark runs without logging")
    try:
        output = Path(out_dir) if out_dir is not None else IMG_DIR
        return compare_epo_with_astar_rrt(trainer, geojson_paths, n_problems=n_problems, safety_scenarios=safety_scenarios,
                                          safety_steps=safety_steps, log_to_wandb=run is not None,
                                          execute_baselines=execute_baselines, methods=methods, seed=seed,
                                          rrt_iterations=rrt_iterations, plot_path=str(output / "benchmark_paths.png"),
                                          csv_path=str(output / "benchmark_problems.csv"))
    finally:
        if run is not None:
            wandb.finish()
