"""Synthetic regression checks for environment."""


import math
import random

import numpy as np

from src.uav_epo.config import (
    ACTION_DIM,
    BASE_OBS_DIM,
    CEILING_FIXED,
    COLLISION_PENALTY,
    CURR_END_DIST,
    CURR_START_DIST,
    DT,
    EGO_FRAME,
    EVAL_STEPS,
    LOCAL_DRONE_FEATURES,
    LOCAL_OBS_RADIUS,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
    MIN_GOAL_DIST,
    NUM_STATIONS,
    N_RAYS,
    OBS_CLEARANCE_INDEX,
    OBS_DIM,
    PAD_RADIUS,
    RESPAWN_RETRIES,
    Realism,
    SPAWN_CEILING_MARGIN,
    TAIL_OBS_DIM,
    TALL_HEIGHT,
    make_realism,
)
from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
from src.uav_epo.maps.sources import make_synthetic_source

def _st_env_api() -> None:
    N = 3
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=N)
    obs, _ = env.reset()
    assert obs.shape == (N, OBS_DIM) and np.isfinite(obs).all()
    for _ in range(120):
        obs, r, te, tr, info = env.step(env.action_space.sample())
        assert obs.shape == (N, OBS_DIM) and r.shape == (N,) and te.shape == (N,) and tr.shape == (N,)
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        assert np.abs(obs).max() < 5.0, "observation not normalised"
        assert info["final_obs"].shape == obs.shape
        assert abs(sum(info["reward_terms"].values()) - float(r.mean())) < 1e-4, "reward terms do not sum to reward"

def _st_termination_and_respawn() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1)
    env.reset()
    m = env.map
    b = m.buildings[0]
    c = b["polygon"].centroid
    zero = np.zeros((1, ACTION_DIM), dtype=np.float32)
    # collision with a building
    env.pos[0] = [c.x, c.y, b["height"] - 1.0]
    env.vel[0] = 0.0
    env.prev_dist[0] = float(np.linalg.norm(env.goal[0] - env.pos[0]))      # no progress reward after the teleport
    _, r, te, tr, info = env.step(zero)
    assert te[0] and info["collided"][0] and info["building_hit"][0] and not info["reached"][0]
    assert r[0] < -COLLISION_PENALTY + 1.0
    assert not m.collides_many(env.pos)[0], "respawned inside a building"
    # intermediate delivery earns a bonus and switches to return without termination
    env.goal[0] = env.pos[0] + np.array([1.0, 0.0, 0.0], dtype=np.float32)
    env.prev_dist[0] = 1.0
    _, r, te, tr, info = env.step(zero)
    assert not te[0] and info["delivery_reached"][0] and env.mission_phase[0] == 1
    assert r[0] > 3.0 and np.allclose(env.goal[0], env.home[0])
    # slow arrival at the assigned station completes the mission and respawns
    env.pos[0] = env.home[0].copy()
    env.vel[0] = 0.0
    env.prev_dist[0] = 0.0
    _, r, te, tr, info = env.step(zero)
    assert te[0] and info["reached"][0] and r[0] > 5.0, f"landing not rewarded (r={r[0]})"
    # a time limit truncates the episode, it does not terminate it
    env.goal[0] = env.pos[0] + np.array([200.0, 0.0, 0.0], dtype=np.float32)
    env.prev_dist[0] = 200.0
    env.agent_steps[0] = env.max_episode_steps - 1
    _, r, te, tr, info = env.step(zero)
    assert tr[0] and not te[0], "time limit must truncate, not terminate"
    # flying above the ceiling terminates and is counted as a ceiling hit
    env.set_ceiling_blend(1.0)
    env.pos[0, 2] = env.ceiling + 2.0
    env.vel[0] = 0.0
    _, r, te, tr, info = env.step(zero)
    assert te[0] and info["ceiling_hit"][0] and info["n_ceiling_hits"] == 1, "ceiling violation must terminate"

def _st_swept_step_metrics() -> None:
    """Environment records and penalizes a non-collision near miss."""
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=2)
    xmin, xmax, ymin, ymax, _, _ = env.bounds
    p = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 110.0], dtype=np.float32)
    env.pos[:] = np.stack([p, p + [3.0, 0.0, 0.0]])
    env.vel[:] = 0.0
    env.goal[:] = env.pos + [60.0, 0.0, 0.0]
    env.prev_dist[:] = 60.0
    _, _, _, _, info = env.step(np.zeros((2, ACTION_DIM), dtype=np.float32))
    assert info["n_drone_near_miss_pairs"] == 1
    assert info["n_well_clear_pairs"] == 1
    assert info["n_drone_collision_pairs"] == 0
    assert info["n_drone_collision_pairs_near_pad"] == 0
    assert info["drone_near_miss"].all() and not info["drone_hit"].any()
    assert info["reward_terms"]["well_clear"] < 0
    env.pos[:] = np.stack([p, p + [1.0, 0.0, 0.0]])
    env.home[0] = p
    env.home[1] = p + [100.0, 0.0, 0.0]
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        _, _, _, _, info = env.step(np.zeros((2, ACTION_DIM), dtype=np.float32))
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    assert info["n_drone_collision_pairs_near_pad"] == info["n_drone_collision_pairs"] == 1

def _st_station_sampling_and_cpa() -> None:
    """Station placement retries and predictive collision features."""
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=2)
    assert len(env.stations) == NUM_STATIONS
    for pad in env.stations:
        assert env._valid_station(pad)
    assert all(np.linalg.norm(env.pos[i] - env.home[i]) <= 50.0 for i in range(2))
    assert all(np.linalg.norm(env.pos[i] - env.home[i]) >= 8.0 for i in range(2))
    saved = env.stations.copy()
    env._respawn(0)
    assert np.array_equal(env.stations, saved)
    # A deliberately impossible ceiling must fail cleanly, not produce invalid pads.
    z_old = env.map.z_limit
    env.map.z_limit = 5.0
    assert not env._sample_stations()
    env.map.z_limit = z_old
    assert np.array_equal(env.stations, saved), "failed station search must preserve old layout"
    # Relative motion: drone 1 starts 20 m ahead, approaches at 4 m/s;
    # predicted CPA in 5 s is 0 m, and its mission phase is exposed.
    p = np.array([env.map.xmin + 50.0, env.map.ymin + 50.0, 110.0], dtype=np.float32)
    env.pos[:] = [p, p + [20.0, 0.0, 0.0]]
    env.vel[:] = [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]
    env.goal[:] = env.pos + [50.0, 0.0, 0.0]
    env.mission_phase[:] = [0, 1]
    obs = env._get_obs()
    features = obs[0, BASE_OBS_DIM:BASE_OBS_DIM + LOCAL_DRONE_FEATURES]
    assert abs(features[6] - 1.0) < 1e-5, features
    assert features[7] < 1e-5, features
    assert features[8] == 1.0, features
    # Parallel flight has zero closing velocity; CPA distance stays 20 m.
    env.vel[1] = env.vel[0]
    obs = env._get_obs()
    features = obs[0, BASE_OBS_DIM:BASE_OBS_DIM + LOCAL_DRONE_FEATURES]
    assert features[6] == 0.0 and abs(features[7] - 20.0 / LOCAL_OBS_RADIUS) < 1e-5, features

def _st_stations_and_pad_exclusivity() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=2)
    pads = env.stations.copy()
    zero = np.zeros((2, ACTION_DIM), dtype=np.float32)
    # Individual respawns must not move stations; a new crop will regenerate them.
    env._respawn(0)
    assert np.array_equal(pads, env.stations), "stations changed on agent respawn"
    sid = 0
    env.station_id[:] = sid
    env.home[:] = pads[sid]
    env.goal[:] = pads[sid]
    env.mission_phase[:] = 1
    assert np.array_equal(env.home[0], env.home[1]), "shared home station remains intentional"
    # Both drones are in the pad radius but not so close as to collide.
    env.pos[0] = pads[sid] + [2.0, 0.0, 0.0]
    env.pos[1] = pads[sid] + [-2.0, 0.0, 0.0]
    env.vel[:] = 0.0
    env.prev_dist[:] = 2.0
    _, _, term, _, info = env.step(zero)
    assert int(info["reached"].sum()) == 1, "one pad accepted multiple drones"
    assert int(term.sum()) == 1, "single pad must accept exactly one drone"
    assert env.pad_busy_until[sid] > env.steps, "occupied pad was not locked"
    j = int(np.flatnonzero(~term)[0])
    assert env.pad_queued[j], "blocked returner should enter the holding queue"
    assert np.linalg.norm(env.goal[j] - pads[sid]) > PAD_RADIUS, "queued drone should target a staging slot"
    env.pos[j] = env.pad_hold_pos[j]
    env.prev_dist[j] = float(np.linalg.norm(env.goal[j] - env.pos[j]))
    env.steps = int(env.pad_busy_until[sid] - 1)
    env.step(zero)
    assert env.pad_approach_owner[sid] == j, "oldest waiter should receive the next approach slot"
    assert not env.pad_queued[j] and np.array_equal(env.goal[j], pads[sid])
    # High-speed landing attempt must not succeed.
    env.pos[j] = pads[sid] + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env.goal[j] = pads[sid]
    env.home[j] = pads[sid]
    env.station_id[j] = sid
    env.mission_phase[j] = 1
    env.vel[j] = np.array([3.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(zero)
    assert not info["reached"][j], "fast or occupied landing was accepted"

def _st_style_scales_penalty() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1)
    env.reset()
    b = env.map.buildings[0]
    c = b["polygon"].centroid
    zero = np.zeros((1, ACTION_DIM), dtype=np.float32)
    rewards = {}
    for risk in (1.0, 2.0):
        env.pos[0] = [c.x, c.y, b["height"] - 1.0]
        env.vel[0] = 0.0
        env.prev_dist[0] = float(np.linalg.norm(env.goal[0] - env.pos[0]))
        _, r, te, _, _ = env.step(zero, style=np.array([[1.0, risk, 1.0]], dtype=np.float32))
        assert te[0]
        rewards[risk] = float(r[0])
    assert rewards[2.0] < rewards[1.0] - 0.8 * COLLISION_PENALTY, f"risk style must scale the collision penalty: {rewards}"

def _st_ceiling_and_spawn() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=6)
    env.set_ceiling_blend(1.0)
    for _ in range(10):
        env.reset()
        assert abs(env.ceiling - env.map.ceiling_target) < 1e-6
        assert (env.pos[:, 2] <= env.ceiling - SPAWN_CEILING_MARGIN + 1e-4).all(), "spawn too close to the ceiling"
        assert np.all((env.pos[:, 2] - env.home[:, 2] >= 6.0 - 1e-3) &
                      (env.pos[:, 2] - env.home[:, 2] <= 20.0 + 1e-3)), "spawn outside station launch envelope"
        assert (env.goal[:, 2] <= env.ceiling - 2.5).all(), "goal above the ceiling"
        assert (env.goal[:, 2] >= 5.0).all(), "goals must be roof pads or hover points, not street level"
    assert abs(env.ceiling - CEILING_FIXED) < 1e-6, "the default ceiling is the legal 120 m"
    env.set_ceiling_blend(0.0)
    assert abs(env.ceiling - env.map.bounds[5]) < 1e-6, "blend 0 must remove the artificial ceiling"

def _st_departure_crossing_sampler() -> None:
    from unittest.mock import patch

    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=4, departure_crossing_prob=1.0)
    env.pos[:] = [[0, 0, 20], [20, -20, 20], [0, 100, 20], [20, 80, 20]]
    env.goal[:] = env.pos + [70, 0, 0]
    env.delivery_goal[:] = env.goal
    env.station_id[:] = [0, 0, 1, 1]
    env.home[:] = env.pos + [0, 0, -6]
    original = env.goal.copy()
    draws = []

    def goal_draw(start, *args, **kwargs):
        draws.append(start.copy())
        return start + ([70, 0, 0] if len(draws) == 1 else [0, 70, 0])

    def clear(points):
        return np.zeros(len(points), dtype=bool)

    with patch.object(env.map, "collides_many", side_effect=clear), \
         patch.object(env.map, "out_of_bounds_many", side_effect=clear), \
         patch.object(env.map, "sample_goal", side_effect=goal_draw):
        assert env._sample_departure_crossing()
    assert len(draws) == 2 and not np.array_equal(draws[0], draws[1])
    varied = np.flatnonzero(np.any(env.goal != original, axis=1))
    assert varied.size == 1
    slot = varied[0]
    np.testing.assert_array_equal(env.goal, env.delivery_goal)
    assert env.prev_dist[slot] == env.leg_out[slot] == 70
    assert np.isclose(env.leg_back[slot], np.linalg.norm(env.home[slot] - env.goal[slot]))
    if EGO_FRAME:
        assert np.isclose(env.yaw[slot], np.pi / 2)
    assert env.make_copy().departure_crossing_prob == 0.0

def _st_crop_switch() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=3)
    env.crop_steps = env.crop_life_cur - 1
    _, _, te, tr, info = env.step(np.zeros((3, ACTION_DIM), dtype=np.float32))
    assert info["crop_switched"] and bool((te | tr).all()), "a map change must end every running episode"
    assert env.crop_steps == 0

def _st_greedy_solvable() -> None:
    np.random.seed(0)
    random.seed(0)
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=5)
    env.set_ceiling_blend(0.0)
    env.set_goal_range(15.0, 60.0)
    env.reset()
    succ = 0
    for _ in range(800):
        rel = env.goal - env.pos
        a = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6) - 0.3 * env.vel / MAX_SPEED
        _, _, _, _, info = env.step(env.world_to_local(a))          # actions are expressed in the goal-aligned frame
        succ += int(info["delivery_reached"].sum())
    assert succ >= 5, f"a simple goal-seeking controller reached only {succ} delivery points: task / reward not solvable"

def _st_ego_frame() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=3)
    for _ in range(5):
        env.reset()
        far = np.linalg.norm((env.goal - env.pos)[:, :2], axis=1) > 3.5
        obs = env._get_obs()
        assert np.allclose(obs[far, 1], 0.0, atol=1e-4) and (obs[far, 0] >= -1e-6).all(), "goal must be straight ahead (+x)"
        env.vel[:] = 0.0
        p0, g = env.pos.copy(), env.goal.copy()
        _, _, _, _, info = env.step(np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (3, 1)))
        mv = (info["final_pos"] - p0)[:, :2]
        rel = (g - p0)[:, :2]
        cos = (mv * rel).sum(1) / (np.linalg.norm(mv, axis=1) * np.linalg.norm(rel, axis=1) + 1e-9)
        assert (cos[far] > 0.99).all(), "a +x action should accelerate toward the goal"

def _st_tall_crops() -> None:
    src = make_synthetic_source()
    assert len(src.tall_idx) > 0
    for _ in range(10):
        _, center, _ = src.sample_crop(20, 1e9, 5, prefer_tall=True)
        j = int(np.argmin(np.linalg.norm(src.centroids - center, axis=1)))
        assert src.heights[j] >= TALL_HEIGHT, "a prefer_tall crop must be centred on a tall building"
    env = MultiDroneBuildingEnv(sources=[src], num_drones=1)
    assert env.map.crop_info()["n_tall"] >= 0 and env.map.bounds[5] == CEILING_FIXED

def _st_full_mission_curriculum_and_horizon() -> None:
    """No mission may exceed the distance budget, and evaluation must cover a full initial mission."""
    np.random.seed(71)
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=3)
    for limit in (CURR_START_DIST, 0.5 * (CURR_START_DIST + CURR_END_DIST), CURR_END_DIST):
        env.set_goal_range(MIN_GOAL_DIST, limit)
        env.set_mission_limit(limit)
        for _ in range(3):
            env.reset()
            outbound = np.linalg.norm(env.delivery_goal - env.pos, axis=1)
            returning = np.linalg.norm(env.delivery_goal - env.home, axis=1)
            assert np.all(outbound + returning <= limit + 1e-3), (outbound, returning, limit)
            assert np.all(outbound >= MIN_GOAL_DIST - 1e-3)
    assert EVAL_STEPS >= MAX_EPISODE_STEPS, "master evaluation must cover an initial full mission"
    assert 2 * MAX_EPISODE_STEPS >= MAX_EPISODE_STEPS

def _st_respawn_robustness() -> None:
    """A failing respawn must resample the crop (time-limit cut for everybody), not crash; spawn checks ignore unplaced drones."""
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=3)
    env.reset()
    assert env.active.all()
    env.active[:] = False
    env._respawn(0)
    assert env.active[0] and not env.active[1:].any(), "only the placed drone may be active"
    env.reset()
    calls = {"n": 0}
    orig = env._respawn

    def flaky(i):
        calls["n"] += 1
        if calls["n"] <= RESPAWN_RETRIES:
            raise RuntimeError("synthetic placement failure")
        return orig(i)

    env._respawn = flaky
    env.agent_steps[0] = env.max_episode_steps - 1
    _, _, te, tr, info = env.step(np.zeros((3, ACTION_DIM), dtype=np.float32))
    del env._respawn
    assert info["crop_switched"] and bool((te | tr).all()), "a failed respawn must end every episode with a crop change"
    assert env.active.all() and np.isfinite(env.pos).all()

def _st_time_feature() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2)
    obs, _ = env.reset()
    time_idx = OBS_DIM - TAIL_OBS_DIM + 2      # time left is the third entry of the tail block
    assert np.allclose(obs[:, time_idx], 1.0), "time left must be 1 right after a respawn"
    obs, *_ = env.step(np.zeros((2, ACTION_DIM), dtype=np.float32))
    assert (obs[:, time_idx] < 1.0).all() and (obs[:, time_idx] > 0.9).all()

def _free_env(realism: Realism, n: int = 2) -> "MultiDroneBuildingEnv":
    """Synthetic city without poles / wires and drones high above the buildings (free flight)."""
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=n, realism=realism)
    env.set_ceiling_blend(1.0)
    env.reset()
    xmin, xmax, ymin, ymax, _, _ = env.bounds
    for i in range(n):
        env.pos[i] = [0.5 * (xmin + xmax) + 60.0 * i, 0.5 * (ymin + ymax), 105.0]
    env.vel[:] = 0.0
    env.acc[:] = 0.0
    env.prev_cmd[:] = 0.0
    env.gust[:] = 0.0
    env.wind_mean[:] = 0.0
    env.delay_s[:] = 0.0
    env.tau[:] = 0.25
    return env

def _st_realism_dynamics() -> None:
    rl = Realism(enabled=True, turb_base=0.0, turb_frac=0.0)
    env = _free_env(rl)
    ah = env._ah_max()
    # command mapping: tilt limit on the horizontal vector, separate vertical limits, exact inverse inside the limits
    a = env._cmd_to_acc(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float32))
    assert abs(float(np.linalg.norm(a[0, :2])) - ah) < 1e-4 and abs(a[0, 2] - rl.acc_up) < 1e-5 and abs(a[1, 2] + rl.acc_down) < 1e-5
    u = np.array([[0.3, -0.4, 0.5]], dtype=np.float32)
    assert np.allclose(env.acc_to_action(env._cmd_to_acc(u)), u, atol=1e-5), "acc_to_action must invert the command mapping"
    # first-order lag: acceleration builds up with 1 - exp(-DT / tau)
    cmd = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    pos, vel = env._realistic_step(cmd)
    alpha = 1.0 - math.exp(-DT / 0.25)
    assert abs(float(env.acc[0, 0]) - alpha * ah) < 1e-3 and 0.5 < float(vel[0, 0]) < 1.0, (env.acc[0], vel[0])
    # saturation: tilt limit and air-speed limit hold, vertical limits hold
    env.pos[:], env.vel[:] = pos, vel
    for _ in range(80):
        env.prev_cmd = cmd.copy()
        env.pos, env.vel = env._realistic_step(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32))
        env.pos = env.pos.astype(np.float32)
        env.vel = env.vel.astype(np.float32)
        assert float(np.linalg.norm(env.acc[0, :2])) <= ah + 1e-3 and float(env.acc[1, 2]) <= rl.acc_up + 1e-3
        assert float(np.linalg.norm(env.vel[0])) <= rl.max_speed + 1e-3, "air-speed limit violated"
    # delay: with a full-step delay the new command has no effect on the first step
    env.vel[:], env.acc[:], env.prev_cmd[:] = 0.0, 0.0, 0.0
    env.delay_s[:] = DT
    env._realistic_step(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    assert float(np.abs(env.acc).max()) < 1e-6, "a delay of one step must hide the new command for one step"
    # wind: a drifting drone is pushed toward the wind speed (quadratic drag), never beyond it
    env.delay_s[:] = 0.0
    env.vel[:], env.acc[:], env.prev_cmd[:] = 0.0, 0.0, 0.0
    env.wind_mean[:] = [8.0, 0.0, 0.0]
    for _ in range(60):
        env.pos, env.vel = env._realistic_step(np.zeros((2, 3), dtype=np.float32))
        env.pos, env.vel = env.pos.astype(np.float32), env.vel.astype(np.float32)
        env.pos[:, 2] = 105.0
    assert 4.0 < float(env.vel[0, 0]) <= 8.0 + 1e-3, env.vel[0]

def _st_realism_sensing() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=4, realism=make_realism("on"))
    obs, _ = env.reset()
    assert obs.shape == (4, OBS_DIM) and np.isfinite(obs).all()
    assert (env.delay_s >= 0.1 - 1e-6).all() and (env.delay_s <= 0.2 + 1e-6).all() and (env.tau >= 0.2 - 1e-6).all()
    behind = obs[:, OBS_DIM - TAIL_OBS_DIM - N_RAYS + 12]     # ring-0 ray at 180 deg: outside the 200 deg field of view
    assert np.allclose(behind, 1.0), "rays outside the field of view must read 'nothing seen'"
    errs = []
    for _ in range(80):
        obs, r, _, _, info = env.step(env.action_space.sample() * 0.3)
        assert np.isfinite(obs).all() and np.abs(obs).max() < 5.0 and np.isfinite(r).all()
        errs.append(info["mean_pos_err"])
    assert 0.1 < float(np.mean(errs)) < 15.0, f"position error out of range: {np.mean(errs):.2f}"
    assert env.rx_valid.any(), "neighbour broadcasts never arrived"
    assert (env.canyon >= 0.0).all() and (env.canyon <= 1.0).all()
    # the canyon bias is bounded by bias_max (plus the 3-sigma noise)
    assert float(np.linalg.norm(env.err_bias, axis=1).max()) <= env.realism.bias_max + 1e-3
    # state round trip keeps the estimation state (paired benchmark runs depend on it)
    st = env.get_state()
    env.step(np.zeros((4, ACTION_DIM), dtype=np.float32))
    env.set_state(st)
    assert np.allclose(env.pos_err, st["pos_err"]) and np.allclose(env.rx_pos, st["rx_pos"]) and np.allclose(env.acc, st["acc"])
    # real_scale = 0 switches the noise off (dynamics stay)
    env.set_realism_scale(0.0)
    assert float(np.abs(env.est_pos() - env.pos).max()) == 0.0
    # the sensors, not the map, provide clearance / altitude: a drone high above everything reads free space
    env2 = _free_env(make_realism("on"), n=1)
    obs2 = env2._get_obs()
    assert obs2[0, OBS_CLEARANCE_INDEX] >= 0.99, "clearance in free air must read 'far'"

def _st_fixed_missions_retire() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2,
                                fixed_missions=True)
    env.reset()
    try:
        # Interrupt the pad owner at the same location where the second UAV will fly.
        env.pos[0] = env.home[0]
        env.pos[1] = env.pos[0] + np.array([0, 0, 6], dtype=np.float32)
        env.vel.fill(0)
        env.mission_phase[:] = 0
        env.goal = env.pos + np.array([30, 0, 0], dtype=np.float32)
        env.agent_steps[0] = env.max_episode_steps - 1
        station = env.station_id[0]
        env.pad_approach_owner[station] = 0
        env.pad_queued[0] = True
        env.crop_life_cur = 1
        zero = np.zeros((2, ACTION_DIM), dtype=np.float32)
        from unittest.mock import patch

        with patch.object(env, "_get_obs", wraps=env._get_obs) as observe:
            obs, _, term, trunc, info = env.step(zero)
        observe.assert_called_once()
        assert not info["crop_switched"] and not term[0] and trunc[0]
        assert not env.active[0] and env.active[1]
        assert not env.pad_queued[0] and env.pad_approach_owner[station] == -1
        neighbors = obs[1, BASE_OBS_DIM:BASE_OBS_DIM + LOCAL_DRONE_FEATURES]
        assert not neighbors.any()
        env.pos[1] = env.pos[0].copy()
        _, _, term, trunc, info = env.step(zero)
        assert not term[0] and not trunc[0] and not info["drone_hit"].any()
    finally:
        env.close()
