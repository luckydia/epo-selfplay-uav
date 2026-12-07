"""Spawning and motion for bird and pedestrian hazards."""


import math

import numpy as np

from ..config import (
    BIRD_BURST_SPEED,
    BIRD_CEILING_MARGIN,
    BIRD_CRUISE_SPEED,
    BIRD_MIN_ALTITUDE,
    BIRD_QUICK_TURN_RATE,
    BIRD_TURN_RATE,
    BIRD_VERTICAL_SPEED,
    DT,
)
from .geometry import segment_is_free

def reset_hazards(env) -> None:
    """Clear hazard state and place this stage's actors on valid routes."""
    env.hazard_active[:] = False
    env.hazard_pos[:] = 0.0
    env.hazard_vel[:] = 0.0
    env.hazard_road_idx[:] = -1
    env.hazard_road_dir[:] = 1
    if env.hazard_mode == "off":
        return
    n_birds, n_pedestrians = env.hazard_counts_for_stage()
    active_slots = list(env.bird_indices[:n_birds]) + list(env.pedestrian_indices[:n_pedestrians])
    for h in active_slots:
        is_bird = env.hazard_kind[h] == 0
        for _ in range(30):
            if is_bird:  # birds travel above rooftops
                bird_lo = BIRD_MIN_ALTITUDE
                bird_hi = env.ceiling - BIRD_CEILING_MARGIN
                if bird_hi - bird_lo < 1.0:
                    continue
                p = env.map.sample_start(bird_lo, bird_hi)
                if env.map.collides_many(p[None])[0]:
                    continue
            else:
                route = env._sample_pedestrian_route()
                if route is None:
                    continue
                p, road_idx, road_dir, goal = route
            distances = np.linalg.norm(env.pos - p, axis=1)
            proximity = distances if is_bird else np.linalg.norm(env.pos[:, :2] - p[None, :2], axis=1)
            if distances.min() >= 10.0 and proximity.min() <= 80.0:
                break
        else:
            continue
        env.hazard_pos[h] = p
        if is_bird:
            # Assign bird routes after all actors are placed so route draws
            # do not affect spawn locations within the fleet.
            goal = p
        else:
            env.hazard_road_idx[h] = road_idx
            env.hazard_road_dir[h] = road_dir
        env.hazard_goal[h] = goal
        env.hazard_active[h] = True
    birds = env.bird_indices[env.hazard_active[env.bird_indices]]
    if birds.size:
        env.bird_flock_waypoint[:] = env.map.sample_start(BIRD_MIN_ALTITUDE, env.ceiling - BIRD_CEILING_MARGIN)
    for h in birds:
        env.bird_waypoint_kind[h] = np.random.randint(3)
        env.hazard_goal[h] = env._bird_waypoint(h)
        direction = env.hazard_goal[h] - env.hazard_pos[h]
        env.bird_heading[h] = math.atan2(direction[1], direction[0])
        env.bird_turn_timer[h] = np.random.uniform(5.0, 15.0)
        env.bird_burst_timer[h] = np.random.uniform(6.0, 18.0)
        env.bird_turn_left[h] = env.bird_burst_left[h] = 0.0
        env.bird_turn_side[h] = np.random.choice((-1.0, 1.0))
        env.bird_threat[h] = -1
        env.bird_reaction_left[h] = 0.0

def step_hazards(env, actions: np.ndarray | None = None, uav_positions: np.ndarray | None = None,
                  uav_velocities: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance hazards against the same pre-step UAV state and return their rewards."""
    old = env.hazard_pos.copy()
    rewards = np.zeros(env.max_hazards, dtype=np.float32)
    if env.hazard_mode == "off":
        return old, old.copy(), rewards
    uav_positions = env.pos if uav_positions is None else uav_positions
    uav_velocities = env.vel if uav_velocities is None else uav_velocities
    scripted = actions is None or env.hazard_mode != "ppo"
    if actions is not None:
        actions = np.clip(np.asarray(actions, dtype=np.float32).reshape(env.max_hazards, 3), -1.0, 1.0)
    for h in np.flatnonzero(env.hazard_active):
        if env.hazard_kind[h] == 0:
            rewards[h] = env._step_bird(h, None if scripted else actions[h], uav_positions, uav_velocities)
            continue
        delta = env.hazard_goal[h] - env.hazard_pos[h]
        old_distance = float(np.linalg.norm(delta))
        delta[2] = 0.0
        distance = float(np.linalg.norm(delta))
        if distance < 0.75:
            env._advance_pedestrian_route(h)
            if not env.hazard_active[h]:
                continue
            delta = env.hazard_goal[h] - env.hazard_pos[h]
            delta[2] = 0.0
            distance = float(np.linalg.norm(delta))
        speed = 1.5
        tangent = delta / max(distance, 1e-6)
        if scripted:
            vel = tangent * min(speed, distance / DT)
        else:
            current_speed = float(np.dot(env.hazard_vel[h], tangent))
            commanded_speed = np.clip(current_speed + float(np.dot(actions[h], tangent)) * DT,
                                      0.0, speed)
            vel = tangent * commanded_speed
        candidate = env.hazard_pos[h] + vel * DT
        candidate[2] = 1.5
        if env.map.collides_many(candidate[None])[0]:
            vel[:] = 0.0
            candidate = env.hazard_pos[h].copy()
        env.hazard_vel[h] = vel
        env.hazard_pos[h] = candidate
        new_distance = float(np.linalg.norm(env.hazard_goal[h] - candidate))
        rewards[h] = (old_distance - new_distance) * 0.05 - 0.005
    return old, env.hazard_pos.copy(), rewards

def step_bird(env, h: int, action: np.ndarray | None, uav_positions: np.ndarray,
               uav_velocities: np.ndarray) -> float:
    """Apply shared bird flight dynamics to either waypoint or policy commands."""
    pos, vel = env.hazard_pos[h], env.hazard_vel[h]
    delta = env.hazard_goal[h] - pos
    distance = float(np.linalg.norm(delta))
    if distance < 3.0:
        env.bird_waypoint_kind[h] = (env.bird_waypoint_kind[h] + 1) % 3
        env.hazard_goal[h] = env._bird_waypoint(h)
        delta = env.hazard_goal[h] - pos
        distance = float(np.linalg.norm(delta))
    env.bird_turn_timer[h] -= DT
    env.bird_burst_timer[h] -= DT
    if env.bird_turn_timer[h] <= 0.0:
        env.bird_turn_timer[h] = np.random.uniform(5.0, 15.0)
        env.bird_turn_left[h] = np.random.uniform(0.4, 0.8)
        env.bird_turn_side[h] = np.random.choice((-1.0, 1.0))
    if env.bird_burst_timer[h] <= 0.0:
        env.bird_burst_timer[h] = np.random.uniform(6.0, 18.0)
        env.bird_burst_left[h] = np.random.uniform(0.6, 1.4)
    quick_turn = env.bird_turn_left[h] > 0.0
    burst = env.bird_burst_left[h] > 0.0
    env.bird_turn_left[h] = max(0.0, float(env.bird_turn_left[h]) - DT)
    env.bird_burst_left[h] = max(0.0, float(env.bird_burst_left[h]) - DT)
    yaw = float(env.bird_heading[h])
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    acceleration_limit = 5.5 if burst else 4.0
    speed_limit = BIRD_BURST_SPEED if burst else BIRD_CRUISE_SPEED
    if action is None:
        desired = delta / max(distance, 1e-6) * min(BIRD_CRUISE_SPEED, 1.5 * distance)
        acc = (desired - vel) / 0.75
    else:
        acc = 4.0 * action.astype(np.float64)
    if burst:
        acc = acc + 3.0 * forward
    if quick_turn:
        acc = acc + 3.0 * env.bird_turn_side[h] * np.array([-forward[1], forward[0], 0.0])
    acc = acc + env._bird_avoidance(h, uav_positions, uav_velocities)
    acc *= min(1.0, acceleration_limit / max(float(np.linalg.norm(acc)), 1e-6))
    v_next = vel + acc * DT
    horizontal_speed = float(np.linalg.norm(v_next[:2]))
    if horizontal_speed > 1e-6:
        heading = math.atan2(v_next[1], v_next[0])
        change = (heading - yaw + math.pi) % (2 * math.pi) - math.pi
        limit = (BIRD_QUICK_TURN_RATE if quick_turn else BIRD_TURN_RATE) * DT
        yaw = (yaw + float(np.clip(change, -limit, limit)) + math.pi) % (2 * math.pi) - math.pi
        v_next[:2] = horizontal_speed * np.array([math.cos(yaw), math.sin(yaw)])
    v_next[2] = np.clip(v_next[2], -BIRD_VERTICAL_SPEED, BIRD_VERTICAL_SPEED)
    # Ease back to cruise speed after a burst without an instantaneous drop.
    cap = max(speed_limit, float(np.linalg.norm(vel)) - acceleration_limit * DT)
    v_next *= min(1.0, cap / max(float(np.linalg.norm(v_next)), 1e-6))
    candidate = pos + v_next * DT
    if not BIRD_MIN_ALTITUDE <= candidate[2] <= env.ceiling - BIRD_CEILING_MARGIN or not segment_is_free(env.map, pos, candidate):
        env.hazard_vel[h] = 0.0
        env.hazard_goal[h] = env._bird_waypoint(h, detour=True)
        return -0.205
    progress = distance - float(np.linalg.norm(env.hazard_goal[h] - candidate))
    env.bird_heading[h] = yaw
    env.hazard_pos[h], env.hazard_vel[h] = candidate, v_next
    return 0.05 * progress - 0.005

def advance_pedestrian_route(env, h: int) -> None:
    roads = env.map.road_seg
    current_idx = int(env.hazard_road_idx[h])
    if current_idx < 0 or current_idx >= len(roads):
        env.hazard_active[h] = False
        return
    interval = env._road_interval(current_idx)
    if interval is None:
        env.hazard_active[h] = False
        return
    low, high = interval
    endpoint_t = high if env.hazard_road_dir[h] > 0 else low
    endpoint = env._road_point(current_idx, endpoint_t)
    neighbors = []
    for idx in range(len(roads)):
        if idx == current_idx:
            continue
        candidate_interval = env._road_interval(idx)
        if candidate_interval is None:
            continue
        a, b = candidate_interval
        if np.linalg.norm(env._road_point(idx, a)[:2] - endpoint[:2]) <= 2.0:
            neighbors.append((idx, 1, env._road_point(idx, b)))
        elif np.linalg.norm(env._road_point(idx, b)[:2] - endpoint[:2]) <= 2.0:
            neighbors.append((idx, -1, env._road_point(idx, a)))
    neighbors = [item for item in neighbors if not env.map.collides_many(item[2][None])[0]]
    if neighbors:
        idx, direction, goal = neighbors[int(np.random.randint(len(neighbors)))]
        env.hazard_road_idx[h] = idx
        env.hazard_road_dir[h] = direction
        env.hazard_goal[h] = goal
    else:
        env.hazard_road_dir[h] *= -1
        env.hazard_goal[h] = env._road_point(current_idx, low if env.hazard_road_dir[h] < 0 else high)
