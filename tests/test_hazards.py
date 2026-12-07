"""Synthetic regression checks for hazards."""


import math
import random

import numpy as np
import torch
import torch.nn as nn

from .test_training import _make_test_trainer
from src.uav_epo.agents.hazard_policy import HazardActorCritic
from src.uav_epo.config import (
    ACTION_DIM,
    BIRD_BURST_SPEED,
    BIRD_CRUISE_SPEED,
    BIRD_MIN_ALTITUDE,
    BIRD_TURN_RATE,
    DEVICE,
    DT,
    HAZARD_FEATURES,
    HAZARD_OBS_DIM,
    HAZARD_STAGE1_BIRDS,
    HAZARD_STAGE1_PEDESTRIANS,
    HAZARD_STAGE1_PER_UAV,
    HAZARD_STAGE_ITERATIONS,
    HAZARD_STAGE_MULTIPLIERS,
    LOCAL_OBS_RADIUS,
    MAX_LOCAL_HAZARDS,
    OBS_DIM,
    hazard_counts_for_fleet,
)
from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
from src.uav_epo.maps.sources import make_synthetic_source
from src.uav_epo.training import epo_trainer as trainer_module
from src.uav_epo.training.rollout import _HazardStep
from src.uav_epo.training.epo_trainer import EPOSelfPlayTrainer

def _st_bird_flight() -> None:
    """Check that scripted and policy commands share turn limits, bursts and delayed avoidance."""
    source = make_synthetic_source(static_obstacles=False)
    for mode in ("scripted", "ppo"):
        env = MultiDroneBuildingEnv(sources=[source], num_drones=1, hazard_mode=mode, pedestrian_hazards=False)
        h = int(env.bird_indices[0])
        xmin, xmax, ymin, ymax = env.bounds[:4]
        origin = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 110.0], dtype=np.float32)
        env.hazard_active[h] = True
        env.hazard_pos[h], env.hazard_vel[h] = origin, [4, 0, 0]
        env.hazard_goal[h] = origin + [0, 30, 0]
        env.bird_heading[h] = env.bird_turn_left[h] = env.bird_burst_left[h] = 0
        env.bird_turn_timer[h] = env.bird_burst_timer[h] = 100
        far = (origin + [-100, 0, 0])[None]
        uav_vel = np.array([[-3.0, 0.0, 0.0]])
        actions = None if mode == "scripted" else np.tile([0.0, 1.0, 0.0], (env.max_hazards, 1))
        env._step_hazards(actions, far, uav_vel)
        assert 0 < env.bird_heading[h] <= BIRD_TURN_RATE * DT + 1e-6
        assert np.linalg.norm(env.hazard_vel[h] - [4, 0, 0]) <= 4 * DT + 1e-5

        env.hazard_pos[h], env.hazard_vel[h] = origin, [6, 0, 0]
        env.hazard_goal[h] = origin + [30, 0, 0]
        env.bird_heading[h] = 0
        env.bird_burst_left[h] = DT * 2
        env._step_hazards(None if actions is None else np.zeros_like(actions), far, uav_vel)
        assert BIRD_CRUISE_SPEED < np.linalg.norm(env.hazard_vel[h]) <= BIRD_BURST_SPEED

        env.hazard_pos[h], env.hazard_vel[h] = origin, [4, 0, 0]
        threat = (origin + [10, 0, 0])[None]
        env.bird_threat[h], env.bird_reaction_left[h] = 0, 3 * DT
        assert not env._bird_avoidance(h, threat, uav_vel).any()
        assert not env._bird_avoidance(h, threat, uav_vel).any()
        assert abs(env._bird_avoidance(h, threat, uav_vel)[1]) > 0
        env.bird_reaction_left[h] = np.inf  # a missed detection stays missed until the approach ends
        assert not env._bird_avoidance(h, threat, uav_vel).any()
        state = env.get_state()
        env._bird_avoidance(h, far, uav_vel)
        assert env.bird_threat[h] == -1
        env.set_state(state)
        assert env.bird_threat[h] == 0 and np.isinf(env.bird_reaction_left[h])

def _st_hazard_environment() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2,
                                hazard_mode="scripted")
    obs, _ = env.reset(seed=11)
    assert obs.shape == (2, OBS_DIM + HAZARD_OBS_DIM)
    assert env.hazard_active.any()
    prior = env.hazard_pos.copy()
    _, _, _, _, info = env.step(np.zeros((2, ACTION_DIM), dtype=np.float32))
    assert np.isfinite(env.hazard_pos).all() and not np.array_equal(prior, env.hazard_pos)
    assert "n_hazard_collisions" in info and "n_hazard_near_misses" in info
    assert "n_bird_collisions" in info and "n_pedestrian_collisions" in info
    for _ in range(12):
        env._step_hazards()
        for h in np.flatnonzero(env.hazard_active & (env.hazard_kind == 1)):
            seg = env.map.road_seg[env.hazard_road_idx[h]]
            direction = seg[2:4] - seg[0:2]
            t = np.clip(np.dot(env.hazard_pos[h, :2] - seg[:2], direction) /
                        max(float(np.dot(direction, direction)), 1e-8), 0.0, 1.0)
            nearest = seg[:2] + t * direction
            assert np.linalg.norm(nearest - env.hazard_pos[h, :2]) < 0.1, "pedestrian left its _lines road segment"
    hazard_pos_before_respawn = env.hazard_pos.copy()
    hazard_active_before_respawn = env.hazard_active.copy()
    env._respawn(1)
    assert np.array_equal(env.hazard_active, hazard_active_before_respawn)
    assert np.array_equal(env.hazard_pos, hazard_pos_before_respawn), "unrelated UAV respawn moved hazards"
    env._reset_crop_and_respawn()
    for h in np.flatnonzero(env.hazard_active):
        assert np.min(np.linalg.norm(env.pos - env.hazard_pos[h], axis=1)) >= 10.0
        if env.hazard_kind[h] == 1:
            assert env.hazard_road_idx[h] >= 0
            assert not env.map.collides_many(env.hazard_pos[h:h + 1])[0]
    h = int(np.flatnonzero(env.hazard_active)[0])
    env.pos[0] = env.hazard_pos[h]
    env.vel[0] = 0.0
    env.goal[0] = env.pos[0] + np.array([40.0, 0.0, 0.0], dtype=np.float32)
    env.prev_dist[0] = 40.0
    _, _, terminated, _, hit_info = env.step(np.zeros((2, ACTION_DIM), dtype=np.float32))
    assert hit_info["hazard_hit"][0] and terminated[0]
    assert not env.hazard_active[h], "collided hazard route must end"
    env.hazard_active[:] = False
    empty = env._get_obs()[:, OBS_DIM:]
    assert np.count_nonzero(empty) == 0, "empty hazard detection slots must be zero-filled"
    off = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1)
    assert off.reset(seed=11)[0].shape == (1, OBS_DIM) and not off.hazard_active.any()

def _st_hazard_ppo_update() -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    trainer = EPOSelfPlayTrainer.__new__(EPOSelfPlayTrainer)
    trainer.hazard_policies = nn.ModuleDict({"bird": HazardActorCritic().to(DEVICE),
                                              "pedestrian": HazardActorCritic().to(DEVICE)})
    trainer.hazard_optimizers = {k: torch.optim.Adam(v.parameters(), lr=1e-3)
                                 for k, v in trainer.hazard_policies.items()}
    data = {"bird": [], "pedestrian": []}
    for kind in data:
        for actor in range(2):
            for t in range(4):
                obs = np.random.randn(8).astype(np.float32)
                tensor = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)[None]
                act, logp, value = trainer.hazard_policies[kind].act(tensor)
                next_obs = np.random.randn(8).astype(np.float32)
                data[kind].append(_HazardStep(0, actor, obs, act[0].detach().cpu().numpy(), float(logp.item()),
                                   float(value.item()), 0.1, t == 3, next_obs))
    trainer.hazard_batches = trainer._make_hazard_batches(data)
    metrics = trainer.update_hazards()
    assert metrics["hazard/bird_samples"] == 8 and metrics["hazard/pedestrian_samples"] == 8
    assert all(np.isfinite(value) for value in metrics.values())
    torch.set_num_threads(previous_threads)

def _st_hazard_joint_rollout() -> None:
    from unittest.mock import patch

    previous_threads = torch.get_num_threads()
    py_state, np_state = random.getstate(), np.random.get_state()
    one_epoch = patch.object(trainer_module, "PPO_EPOCHS", 1)
    one_epoch.start()
    torch.set_num_threads(1)
    try:
        trainer = _make_test_trainer(population=1, envs=1, drones=1, hazard_mode="ppo", pedestrian_hazards=True)
        trainer.iteration = 0
        trainer.hazard_stage = 1
        env = trainer.envs[0]
        env.hazard_stage = 1
        # Bounded spawn retries may leave a slot empty on any one crop.
        for seed in range(12, 20):
            random.seed(seed)
            np.random.seed(seed)
            obs, _ = env.reset(seed=seed)
            if env.hazard_active[env.bird_indices].any() and env.hazard_active[env.pedestrian_indices].any():
                break
        else:
            raise AssertionError("No seeded crop placed both hazard types")
        trainer.cur_obs = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
        trainer.rollout_steps = 8
        batch, _ = trainer.collect_rollout()
        assert batch.obs.shape[0] == 8
        for h in np.flatnonzero(env.hazard_active & (env.hazard_kind == 0)):
            assert env.bounds[0] <= env.hazard_pos[h, 0] <= env.bounds[1]
            assert env.bounds[2] <= env.hazard_pos[h, 1] <= env.bounds[3]
            assert BIRD_MIN_ALTITUDE <= env.hazard_pos[h, 2] < env.ceiling
            assert not env.map.collides_many(env.hazard_pos[h:h + 1])[0]
        for kind in ("bird", "pedestrian"):
            hazard_batch = trainer.hazard_batches[kind]
            assert hazard_batch is not None and len(hazard_batch["obs"]) > 0, f"{kind} received no PPO data"
            assert torch.isfinite(hazard_batch["advantages"]).all()
        metrics = trainer.update_hazards()
        assert metrics["hazard/bird_samples"] > 0 and metrics["hazard/pedestrian_samples"] > 0
        assert all(np.isfinite(value) for value in metrics.values())
    finally:
        one_epoch.stop()
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_num_threads(previous_threads)

def _st_hazard_stage_curriculum() -> None:
    fleet_size = 12
    fallback = math.ceil(fleet_size * HAZARD_STAGE1_PER_UAV)
    birds = fallback if HAZARD_STAGE1_BIRDS is None else HAZARD_STAGE1_BIRDS
    pedestrians = fallback if HAZARD_STAGE1_PEDESTRIANS is None else HAZARD_STAGE1_PEDESTRIANS
    for stage, multiplier in enumerate((0, *HAZARD_STAGE_MULTIPLIERS)):
        assert hazard_counts_for_fleet(fleet_size, stage) == (birds * multiplier, 0)
        assert hazard_counts_for_fleet(fleet_size, stage, pedestrian_hazards=True) == (
            birds * multiplier, pedestrians * multiplier,
        )
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(12)
        np.random.seed(12)
        fleet = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=fleet_size, hazard_mode="ppo")
        assert fleet.hazard_counts_for_stage() == (birds, 0)
        assert len(fleet.pedestrian_indices) == 0
        assert 0 < int(fleet.hazard_active.sum()) <= birds
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    for mode in ("scripted", "ppo"):
        trainer = _make_test_trainer(population=1, envs=1, drones=2, hazard_mode=mode)
        env = trainer.envs[0]
        trainer.curr_level = 0.0  # the UAV distance curriculum is independent
        assert trainer.hazard_stage == 1 and env.hazard_counts_for_stage() == hazard_counts_for_fleet(2, 1)
        for stage in (2, 3):
            promotion = (stage - 1) * HAZARD_STAGE_ITERATIONS
            assert not trainer.advance_hazard_curriculum(promotion - 1)
            assert trainer.advance_hazard_curriculum(promotion)
            assert env.hazard_stage == trainer.hazard_stage == stage
            assert env.hazard_counts_for_stage() == hazard_counts_for_fleet(2, stage)
        assert not trainer.advance_hazard_curriculum(3 * HAZARD_STAGE_ITERATIONS)

def _st_hazard_occlusion_and_vertical_clearance() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1,
                                hazard_mode="scripted")
    env.reset(seed=41)
    m = env.map
    blocked = None
    lo_x, hi_x, lo_y, hi_y = m.bounds[:4]
    for building in m.buildings:
        height = float(building["height"])
        if height < 8.0:
            continue
        bx0, by0, bx1, by1 = building["polygon"].bounds
        z = min(20.0, height - 2.0)
        cy = 0.5 * (by0 + by1)
        cx = 0.5 * (bx0 + bx1)
        for start, end in ((np.array([bx0 - 5.0, cy, z]), np.array([bx1 + 5.0, cy, z])),
                           (np.array([cx, by0 - 5.0, z]), np.array([cx, by1 + 5.0, z]))):
            distance = float(np.linalg.norm(end - start))
            if distance > LOCAL_OBS_RADIUS or start[0] <= lo_x or start[0] >= hi_x or end[0] <= lo_x or end[0] >= hi_x:
                continue
            if start[1] <= lo_y or start[1] >= hi_y or end[1] <= lo_y or end[1] >= hi_y:
                continue
            if m.collides_many(np.stack([start, end])).any():
                continue
            direction = (end - start)[None, None, :] / distance
            hit = float(m.cast_rays(start[None], direction, max_range=LOCAL_OBS_RADIUS)[0, 0])
            if hit + 1.0 < distance:
                blocked = start, end
                break
        if blocked is not None:
            break
    assert blocked is not None, "the synthetic crop has no building-occluded segment to test"
    start, end = blocked
    env.hazard_active[:] = False
    env.hazard_active[0] = True
    env.hazard_pos[0] = end
    env.hazard_vel[0] = 0.0
    env.pos[0] = start
    env.vel[0] = 0.0
    env.goal[0] = start + [0.0, 0.0, 10.0]
    env.prev_dist[0] = 10.0
    obs = env._get_obs()
    assert obs[0, OBS_DIM:].reshape(MAX_LOCAL_HAZARDS, HAZARD_FEATURES)[0, 7] == 0.0

    # A person 10 m below the UAV is visible as a near-field object but not a collision or near miss.
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=1,
                                hazard_mode="scripted", pedestrian_hazards=True)
    route = env._sample_pedestrian_route()
    assert route is not None
    person = int(env.pedestrian_indices[0])
    env.hazard_pos[person], env.hazard_road_idx[person], env.hazard_road_dir[person], env.hazard_goal[person] = route
    env.hazard_vel[person] = 0.0
    env.hazard_active[:] = False
    env.hazard_active[person] = True
    env.pos[0] = env.hazard_pos[person] + np.array([0.0, 0.0, 10.0], dtype=np.float32)
    env.vel[0] = 0.0
    env.goal[0] = env.pos[0] + [40.0, 0.0, 0.0]
    env.prev_dist[0] = 40.0
    _, _, _, _, info = env.step(np.zeros((1, ACTION_DIM), dtype=np.float32))
    assert not info["hazard_hit"][0] and not info["hazard_near_miss"][0]
    assert np.isclose(info["min_hazard_separation"][0], 10.0, atol=0.1)
