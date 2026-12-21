"""Synthetic regression checks for benchmark."""


import random

import numpy as np

from .test_environment import _free_env
from src.uav_epo.baselines.astar import AStarGridPlanner
from src.uav_epo.baselines.common import path_is_collision_free
from src.uav_epo.baselines.execution import PathFollower
from src.uav_epo.baselines.rrt import RRTPlanner
from src.uav_epo.config import (
    DRONE_COLLISION_DISTANCE,
    ENCOUNTER_RELEASE_DISTANCE,
    FOLLOW_LAND_SPEED,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
    Realism,
    STEERING_RECOVERY_STEPS,
    STEERING_REPLAY_STEPS,
    WELL_CLEAR_DISTANCE,
    make_realism,
)
from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
from src.uav_epo.evaluation.fleet_safety import (
    SteeringReplayFrame,
    _counterfactual_steering,
    _steering_harm_shares,
    _steering_replay,
    update_safety_encounters,
)
from src.uav_epo.evaluation.metrics import summarize_benchmark, wilson_interval
from src.uav_epo.maps.sources import make_synthetic_source

def _st_planners() -> None:
    np.random.seed(1)
    random.seed(1)
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1)
    env.set_ceiling_blend(1.0)
    env.set_goal_range(30.0, 200.0)
    astar, rrt = AStarGridPlanner(), RRTPlanner(max_iterations=2000)
    ok = {"A*": 0, "RRT": 0}
    for _ in range(6):
        env.reset()
        start, goal = env.pos[0].copy(), env.goal[0].copy()
        for res in (astar.plan(env, start, goal), rrt.plan(env, start, goal)):
            if res.success:
                assert path_is_collision_free(env.map, res.path), f"{res.algorithm} returned a colliding path"
                assert max(float(q[2]) for q in res.path) <= env.ceiling + 1e-3, f"{res.algorithm} path above the ceiling"
                ok[res.algorithm] += 1
    assert ok["A*"] >= 1 and ok["RRT"] >= 1, f"planners solved too few problems: {ok}"

def _st_counterfactual_steering() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2, realism=make_realism("off"))
    env.reset(seed=42)
    xmin, xmax, ymin, ymax, _, _ = env.bounds
    center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, env.ceiling - 5], dtype=np.float32)
    env.pos[:] = center + [[-8, 0, 0], [8, 0, 0]]
    env.vel[:] = [[MAX_SPEED, 0, 0], [-MAX_SPEED, 0, 0]]
    env.goal[:] = center + [[50, 0, 0], [-50, 0, 0]]
    env.station_id[:] = 0
    env.pad_approach_owner[0] = 1
    world_commands = np.array([[1, 0, 0], [-1, 0, 0]], dtype=np.float32)

    def straight(sim, _):
        return sim.world_to_local(world_commands), None

    obs = env._get_obs()
    frames = []
    for _ in range(STEERING_REPLAY_STEPS):
        commands, _ = straight(env, obs)
        frame = SteeringReplayFrame.capture(env, commands, None)
        obs, _, term, trunc, info = env.step(commands)
        frame.final_pos = info["final_pos"]
        frame.ended = term | trunc
        frames.append(frame)
        if info["n_drone_collision_pairs"]:
            break
    assert info["drone_hit"].all(), "fixture must produce a head-on collision"
    state, py_rng, np_rng = env.pos.copy(), random.getstate(), np.random.get_state()
    frames[-1].env.pad_approach_owner[0] = -1
    result, reasons = _counterfactual_steering(frames, (0, 1), straight)
    assert not reasons and set(result) == {0, 1}, (result, reasons)
    assert all(separation >= DRONE_COLLISION_DISTANCE for _, separation, _, _ in result.values())
    assert all(owners == (1, 1) for _, _, owners, _ in result.values()), "use ownership at intervention, not impact"
    assert np.array_equal(env.pos, state) and random.getstate() == py_rng
    current_rng = np.random.get_state()
    assert np.array_equal(np_rng[1], current_rng[1]) and np_rng[2:] == current_rng[2:]
    frames[-1].final_pos = frames[-1].final_pos + 1
    assert _counterfactual_steering(frames, (0, 1), straight) == ({}, {"baseline_mismatch"})
    assert _counterfactual_steering(frames[-1:], (0, 1), straight) == ({}, {"short_history"})

    from unittest.mock import patch

    env.pos[:] = center + [[-2, 0, 0], [2, 0, 0]]
    logged = np.full((2, 3), 0.25, dtype=np.float32)
    fresh = SteeringReplayFrame.capture(env, logged, None)
    fresh.ended = np.zeros(2, dtype=bool)
    commands_seen = []
    recovery_outcome = "safe"

    def recovery_policy(sim, obs):
        return np.full_like(logged, -0.5), None

    def landing_step(sim, actions, hazard_actions=None):
        commands_seen.append(actions.copy())
        tick = len(commands_seen)
        reached = np.array([tick == 1, False])
        collided = np.array([False, tick == 3 and recovery_outcome == "collision"])
        trunc = np.array([tick == 2, tick == 3 and recovery_outcome == "timeout"])
        return None, None, reached | collided, trunc, {
            "final_pos": sim.pos.copy(), "reached": reached,
            "collided": collided, "crop_switched": False,
        }

    with patch.object(MultiDroneBuildingEnv, "step", landing_step):
        landing_replay = [fresh, fresh]
        assert _steering_replay(landing_replay, (0, 1), recovery_policy, drone=0) == (4.0, 1)
        assert len(commands_seen) == len(landing_replay) + STEERING_RECOVERY_STEPS
        np.testing.assert_array_equal(commands_seen[1][0], [-0.5] * 3)
        np.testing.assert_array_equal(commands_seen[1][1], logged[1])
        for recovery_outcome, expected in (("timeout", "pair_mission_timeout"), ("collision", False)):
            commands_seen.clear()
            assert _steering_replay(landing_replay, (0, 1), recovery_policy, drone=0) == expected

def _st_steering_harm_shares() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2, realism=make_realism("off"))
    env.pos[:] = [[-8, -2, 30], [8, 2, 30]]
    env.vel[:] = [[4, 0, 0], [-4, 0, 0]]
    env.yaw[:] = 0.0

    def frame(a, b, prev_a=0.0, prev_b=0.0):
        env.prev_cmd[:] = [[0, prev_a, 0], [0, prev_b, 0]]
        commands = np.array([[0, a, 0], [0, b, 0]], dtype=np.float32)
        sample = SteeringReplayFrame.capture(env, commands, None)
        sample.ended = np.zeros(2, dtype=bool)
        return sample

    samples = [frame(0.5, 0.25)]
    harm, avoidance, shares, fallback, sensitive = _steering_harm_shares(samples, (0, 1))
    assert (harm[:, 0] > 0).all() and (harm[:, 1] == 0).all() and (avoidance[:, 1] > 0).all()
    np.testing.assert_array_equal(shares, [[1, 0], [1, 0]])
    assert not fallback.any() and not sensitive
    reversed_shares = _steering_harm_shares(samples, (1, 0))[2]
    np.testing.assert_allclose(reversed_shares, shares[:, ::-1])

    harm, _, shares, fallback, sensitive = _steering_harm_shares([frame(0.5, -0.25)], (0, 1))
    assert (harm[:, 0] > harm[:, 1]).all() and (harm[:, 1] > 0).all()
    np.testing.assert_allclose(shares, harm / harm.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert not fallback.any() and not sensitive

    _, _, shares, fallback, sensitive = _steering_harm_shares([frame(0, 0)], (0, 1))
    np.testing.assert_array_equal(shares, np.full((2, 2), 0.5))
    assert fallback.all() and not sensitive

    late_brake = frame(-0.5, 0, prev_a=0.5)
    summed, avoidance, shares, _, _ = _steering_harm_shares(samples + [late_brake], (0, 1))
    assert (summed[:, 0] > 0).all() and (avoidance[:, 0] > 0).all()
    np.testing.assert_array_equal(shares, [[1, 0], [1, 0]])
    samples[0].ended[0] = True
    assert _steering_harm_shares(samples + [late_brake], (0, 1))[3].all(), "prior missions must not be charged"

    _, _, shares, fallback, sensitive = _steering_harm_shares([frame(0.5, -0.25, prev_a=0.75)], (0, 1))
    assert sensitive and not fallback.any() and shares[0, 1] > 0.5 and shares[1, 0] > 0.5

def _st_benchmark_stats() -> None:
    lo, hi = wilson_interval(50, 100)
    assert 0.39 < lo < 0.42 and 0.58 < hi < 0.61, (lo, hi)
    assert np.isnan(wilson_interval(0, 0)[0])
    nan = float("nan")
    recs = []
    for i, (d0, b_ok) in enumerate([(30, True), (80, False), (150, True), (250, False)]):
        alg = {"A": dict(success=True, collision_free=True, length=d0 * 1.2, ratio=1.2, time=0.02, steps=10),
               "B": dict(success=b_ok, collision_free=b_ok, length=d0 * 1.5 if b_ok else nan,
                         ratio=1.5 if b_ok else nan, time=0.5, steps=20)}
        recs.append({"problem": i, "map": "m", "d0": d0, "alg": alg})
    out = summarize_benchmark(recs, ["A", "B"])
    assert out["summary"]["A"]["success_rate"] == 1.0 and out["summary"]["B"]["success_rate"] == 0.5
    assert out["paired"]["n_paired"] == 2 and abs(out["paired"]["B"] - 1.5) < 1e-9, "paired ratio must use common successes"
    assert set(out["by_bin"]) == {"0-50 m", "50-100 m", "100-200 m", ">200 m"}
    assert out["by_bin"]["50-100 m"]["B"]["success_rate"] == 0.0 and list(out["by_map"]) == ["m"]

def _st_experiment_metrics() -> None:
    """Safety encounter entry/exit hysteresis, respawn reset, mission reference."""
    active = np.zeros((2, 2), dtype=bool)
    ended = np.array([False, False])
    for distance, expected in [(9., 0), (5., 1), (4., 0), (6.5, 0),
                               (8., 0), (5., 1)]:
        D = np.array([[np.inf, distance], [distance, np.inf]])
        active, count = update_safety_encounters(active, D, WELL_CLEAR_DISTANCE,
                                                 ENCOUNTER_RELEASE_DISTANCE, ended)
        assert count == expected, (distance, count, expected)
    D = np.array([[np.inf, 5.], [5., np.inf]])
    active, count = update_safety_encounters(active, D, WELL_CLEAR_DISTANCE,
                                             ENCOUNTER_RELEASE_DISTANCE,
                                             np.array([True, False]))
    assert count == 0 and not active.any(), "respawn must clear pair encounter state"
    active, count = update_safety_encounters(active, D, WELL_CLEAR_DISTANCE,
                                             ENCOUNTER_RELEASE_DISTANCE, ended)
    assert count == 1
    start = np.array([0., 0., 20.])
    delivery = np.array([10., 0., 20.])
    station = np.array([0., 0., 20.])
    direct = np.linalg.norm(delivery - start) + np.linalg.norm(station - delivery)
    assert direct == 20., "full-mission direct reference includes return leg"
    assert MAX_EPISODE_STEPS == 1200

def _st_path_follower() -> None:
    for rl in (Realism(enabled=False), make_realism("on")):
        env = _free_env(rl, n=1)
        start = env.pos[0].copy()
        goal = start + np.array([80.0, 0.0, 0.0], dtype=np.float32)
        env.goal[0], env.delivery_goal[0], env.mission_phase[0] = goal, goal, 0
        env.prev_dist[0] = 80.0
        env._get_obs()
        fol = PathFollower([start, goal])
        reached = False
        for _ in range(500):
            _, _, _, _, info = env.step(fol.act(env))
            assert not info["collided"][0], "free-flight follower collided"
            if info["delivery_reached"][0]:
                reached = True
                break
        assert reached, f"follower did not reach a waypoint 80 m away (realism={rl.enabled})"

def _st_apf_landing() -> None:
    from src.uav_epo.baselines.apf import APFPlanner
    from src.uav_epo.baselines.common import safe_segment

    py_state, np_state = random.getstate(), np.random.get_state()
    env = None
    try:
        random.seed(91)
        np.random.seed(91)
        env = MultiDroneBuildingEnv(sources=[make_synthetic_source(seed=91)], num_drones=1,
                                    realism=make_realism("off"))
        env.reset()
        pad = env.home[0].copy()
        approach = pad + np.array([0.0, 0.0, 8.0], dtype=np.float32)
        assert safe_segment(env.map, approach, pad)
        planner = APFPlanner(seed=91)
        env.mission_phase[0] = 1
        empty = np.empty((0, 3))
        controller = planner.velocity_controller(env, approach, pad)
        distant = (approach + [25.0, 0.0, 0.0])[None, :]
        np.testing.assert_allclose(controller(approach, pad, (distant, empty)), [0.0, 0.0, -FOLLOW_LAND_SPEED])
        blocker = (pad + [0.0, 0.0, 3.0])[None, :]
        assert controller(approach, pad, (blocker, empty))[2] >= 0.0

        lateral_starts = [approach + np.array([x, y, 0.0], dtype=np.float32)
                          for x, y in ((5, 0), (-5, 0), (0, 5), (0, -5))]
        start = next(pos for pos in lateral_starts if safe_segment(env.map, pos, approach))
        velocity = planner.velocity_controller(env, start, pad)
        assert abs(velocity(start, pad, (empty, empty))[2]) < 1e-6, "align above the pad before descending"
        env.pos[0], env.goal[0], env.vel[0] = start, pad, 0.0
        env.prev_dist[0] = np.linalg.norm(start - pad)
        env._get_obs()
        follower = PathFollower([start, pad], reactive=False)
        for _ in range(120):
            _, _, _, truncated, info = env.step(follower.act(env, apf_velocity=velocity))
            assert not info["collided"][0] and not truncated[0]
            if info["reached"][0]:
                break
        else:
            raise AssertionError("the APF rooftop approach did not complete a safe landing")
    finally:
        if env is not None:
            env.close()
        random.setstate(py_state)
        np.random.set_state(np_state)

def _st_matched_ablation() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from src.uav_epo.evaluation.ablation_missions import (
        build_mission_manifest, evaluate_mission_manifest, paired_ablation_results,
        summarize_missions,
    )
    from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
    from src.uav_epo.maps.sources import make_synthetic_source

    class TestPolicy:
        def inference_action(self, obs, phi, *, deterministic):
            return torch.zeros((len(obs), 3), device=obs.device)

    trainer = SimpleNamespace(phi=torch.zeros((1, 8)), policy=TestPolicy())
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2,
                                max_episode_steps=2, fixed_missions=True)
    try:
        scenarios, manifest = build_mission_manifest(env, ["synthetic"], 3)
        assert len(manifest) == 4
        step = env.step

        def finish_one(actions):
            if env.steps == 0:
                env.pos[0] = env.home[0]
                env.vel[0] = 0
                env.mission_phase[0] = 1
                env.pad_approach_owner[env.station_id[0]] = 0
                env.goal[0] = env.home[0]
            return step(actions)

        slow = evaluate_mission_manifest(trainer, env, scenarios)
        with patch.object(env, "step", side_effect=finish_one):
            fast = evaluate_mission_manifest(trainer, env, scenarios)
        assert [row["mission_id"] for row in fast] == [row["mission_id"] for row in manifest]
        assert [row["mission_id"] for row in slow] == [row["mission_id"] for row in manifest]
        assert any(row["outcome"] == "success" and row["steps"] == 1 for row in fast)
        assert not any(row["outcome"] == "success" for row in slow)
        summaries = [
            {"seed": seed, "variant": variant, **summarize_missions(rows)}
            for seed, cohorts in ((14, (fast, slow, slow)), (23, (slow, fast, slow)))
            for variant, rows in zip(("epo", "latent", "ppo"), cohorts, strict=True)
        ]
        paired = paired_ablation_results(summaries)
        epo_latent = [row for row in paired if row["method"] == "epo" and row["reference"] == "latent"]
        assert [row["seed"] for row in epo_latent] == [14, 23]
        assert epo_latent[0]["success_rate_delta_pp"] > 0
        assert epo_latent[0]["success_rate_delta_pp"] == -epo_latent[1]["success_rate_delta_pp"]
    finally:
        env.close()
