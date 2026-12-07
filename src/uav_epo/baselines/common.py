"""Shared path geometry and result records for classical baselines."""


from dataclasses import dataclass
from typing import Any
import time

import numpy as np

from ..config import (
    DRAG,
    DRONE_COLLISION_DISTANCE,
    DT,
    GOAL_RADIUS,
    MAX_ACC,
    MAX_EPISODE_STEPS,
    MAX_SPEED,
)
from ..envs.dynamics import point_mass_step
from ..envs.geometry import segment_is_free, swept_distances_to_actors
from ..maps.building_map import BuildingMap

@dataclass
class PlannerResult:
    algorithm: str
    success: bool
    path: list[np.ndarray]
    path_length: float
    planning_time: float
    steps: int
    final_distance: float
    collision_free: bool
    extra: dict[str, Any]

def euclidean_path_length(path: list[np.ndarray]) -> float:
    if path is None or len(path) < 2:
        return float("inf")
    return float(sum(np.linalg.norm(np.asarray(path[i + 1]) - np.asarray(path[i])) for i in range(len(path) - 1)))

def path_is_collision_free(bmap: BuildingMap, path: list[np.ndarray]) -> bool:
    if path is None or len(path) == 0:
        return False
    return all(segment_is_free(bmap, path[i], path[i + 1]) for i in range(len(path) - 1)) and not (
        bmap.out_of_bounds_many(np.array(path)).any() or bmap.collides_many(np.array(path)).any()
    )

def choose_planning_altitude(
    bmap: BuildingMap, start: np.ndarray, goal: np.ndarray, requested: float | None = None, clearance: float = 3.0
) -> float:
    zmax = bmap.z_limit - 1.0                 # planners must respect the same ceiling as the learned policy
    if requested is not None:
        return float(np.clip(requested, clearance, zmax - 1e-6))
    ref = float(np.median([b["height"] for b in bmap.buildings]))
    # start/goal may sit above tall buildings: fly clearly above both so their cells are not blocked
    alt = max(float(start[2]) + clearance + 0.5, float(goal[2]) + clearance + 0.5, ref + clearance)
    return float(np.clip(alt, clearance, zmax - 1e-6))

def make_level_path(start, horizontal_path, goal, altitude) -> list[np.ndarray]:
    start, goal = np.asarray(start, dtype=np.float32), np.asarray(goal, dtype=np.float32)
    path = [start, np.array([start[0], start[1], altitude], dtype=np.float32)]
    for p in horizontal_path:
        pp = np.asarray(p, dtype=np.float32)
        if np.linalg.norm(path[-1] - pp) > 1e-6:
            path.append(pp)
    for p in (np.array([goal[0], goal[1], altitude], dtype=np.float32), goal):
        if np.linalg.norm(path[-1] - p) > 1e-6:
            path.append(p)
    return path

def valid_point(m, p, margin=0.0):
    p = np.asarray(p, dtype=float)
    if m.out_of_bounds_many(p[None])[0] or m.collides_many(p[None])[0]:
        return False
    if margin > 0 and m.clearance_many(p[None])[0] < margin:
        return False
    return True

def safe_segment(m, a, b, margin=0.0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / max(m.res * 0.4, 0.25))) + 1)
    pts = a[None, :] + np.linspace(0, 1, n)[:, None] * (b - a)[None, :]
    if m.out_of_bounds_many(pts).any() or m.collides_many(pts).any():
        return False
    if margin > 0 and np.any(m.clearance_many(pts) < margin):
        return False
    return True

def smooth_shortcuts(m, path, margin=0.0, passes=2):
    """Line-of-sight string pulling; every replacement is validated in full 3D."""
    p = [np.asarray(x, dtype=np.float32) for x in path]
    for _ in range(passes):
        if len(p) < 3:
            break
        out = [p[0]]
        i = 0
        while i < len(p) - 1:
            j = len(p) - 1
            while j > i + 1 and (not safe_segment(m, p[i], p[j], margin)):
                j -= 1
            out.append(p[j])
            i = j
        if len(out) == len(p):
            break
        p = out
    return p

def result(name, m, path, t0, extra=None, success=None, final=None, steps=None):
    path = [np.asarray(p, dtype=np.float32) for p in path or []]
    free = bool(path) and path_is_collision_free(m, path)
    if success is None:
        success = free
    if final is None:
        final = path[-1] if path else None
    dst = float(np.linalg.norm(final - path[-1])) if final is not None and path else float('inf')
    if extra is None:
        extra = {}
    return PlannerResult(name, bool(success and free), path, euclidean_path_length(path), time.perf_counter() - t0, len(path) if steps is None else steps, dst, free, extra)

def failed(name, t0, why, extra=None):
    return PlannerResult(name, False, [], float('inf'), time.perf_counter() - t0, 0, float('inf'), False, {'reason': why, **(extra or {})})

def follow_velocity(pos, vel, desired, dt=DT):
    """Convert desired world velocity to an ideal point-mass action."""
    desired = np.asarray(desired, dtype=float)
    speed = np.linalg.norm(desired)
    if speed > MAX_SPEED:
        desired = desired * (MAX_SPEED / speed)
    acc = (desired - np.asarray(vel)) / dt + DRAG * np.asarray(vel)
    return np.clip(acc / MAX_ACC, -1.0, 1.0).astype(np.float32)

def track_waypoints(pos, goal, waypoints, lookahead=4.0):
    """Choose the next waypoint not yet reached; no mutation of the waypoint list."""
    for p in waypoints[1:]:
        if np.linalg.norm(pos - p) > lookahead:
            return np.asarray(p)
    return np.asarray(goal)

def simulate(env, start, goal, controller, max_steps=MAX_EPISODE_STEPS, others_fn=None):
    """One UAV, point-mass dynamics and swept static collisions. Controller returns world accelerations.

    others_fn(t) may return (positions, velocities) of external moving actors.
    These actors are not simulated by this function; their motions must be supplied.
    """
    m = env.map
    pos = np.asarray(start, dtype=np.float32).copy()
    vel = np.zeros(3, dtype=np.float32)
    path = [pos.copy()]
    reached = False
    collided = False
    dynamic_collided = False
    times = []
    for k in range(max_steps):
        others = (np.empty((0, 3)), np.empty((0, 3))) if others_fn is None else others_fn(k * DT)
        t = time.perf_counter()
        action = np.asarray(controller(pos.copy(), vel.copy(), np.asarray(goal), others, k), dtype=np.float32)
        times.append(time.perf_counter() - t)
        new, vnew = point_mass_step(pos[None], vel[None], action[None])
        new = new[0]
        vnew = vnew[0]
        if not safe_segment(m, pos, new):
            collided = True
        other_pos = np.asarray(others[0]).reshape(-1, 3)
        if len(other_pos):
            other_vel = np.asarray(others[1]).reshape(-1, 3)
            distances = swept_distances_to_actors(other_pos, other_pos + other_vel * DT, pos, new)[:, 0]
            dynamic_collided = bool(np.any(distances < DRONE_COLLISION_DISTANCE))
        path.append(new.copy())
        pos = new
        vel = vnew
        if collided or dynamic_collided:
            break
        if np.linalg.norm(pos - goal) < GOAL_RADIUS:
            reached = True
            break
    return (path, reached, collided or dynamic_collided, sum(times), {'dynamic_collision': dynamic_collided, 'control_steps': len(path) - 1, 'decision_ms': 1000 * sum(times) / max(1, len(times))})
