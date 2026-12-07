"""Three-dimensional artificial potential field controller."""


import time

import numpy as np

from ..config import DRAG, DT, FOLLOW_LAND_SPEED, MAX_ACC, MAX_EPISODE_STEPS, PAD_RADIUS
from .common import (
    PlannerResult,
    euclidean_path_length,
    failed,
    path_is_collision_free,
    safe_segment,
    simulate,
)

class APFPlanner:

    def __init__(self, attraction=1.0, repulsion=2.6, influence_radius=14.0, safety_distance=3.0, escape_after=18, seed=0, max_steps=MAX_EPISODE_STEPS):
        self.attraction = float(attraction)
        self.repulsion = float(repulsion)
        self.influence_radius = float(influence_radius)
        self.safety_distance = float(safety_distance)
        self.escape_after = int(escape_after)
        self.seed = seed
        self.max_steps = int(max_steps)

    def plan(self, env, start, goal, planning_altitude=None, others_fn=None):
        t0 = time.perf_counter()
        m = env.map
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)
        if not safe_segment(m, start, start) or not safe_segment(m, goal, goal):
            return failed('APF', t0, 'invalid start/goal')
        velocity = self.velocity_controller(env, start, goal)

        def controller(pos, vel, target, others, step):
            desired = velocity(pos, target, others)
            return np.clip(((desired - vel) / DT + DRAG * vel) / MAX_ACC, -1.0, 1.0)
        path, reached, collided, compute, extra = simulate(env, start, goal, controller, self.max_steps, others_fn)
        free = path_is_collision_free(m, path) and (not collided)
        return PlannerResult('APF', bool(reached and free), path, euclidean_path_length(path), compute, len(path) - 1, float(np.linalg.norm(path[-1] - goal)), free, {**extra, 'wall_time': time.perf_counter() - t0, 'safety_distance': self.safety_distance})

    def velocity_controller(self, env, start, goal):
        """Create a fresh controller for one leg and return desired world velocity."""
        m = env.map
        pad = env.home[0].copy() if int(env.mission_phase[0]) == 1 else None
        approach = None
        if pad is not None:
            for height in (8.0, 5.0, 2.0):
                candidate = pad + np.array([0.0, 0.0, height])
                if safe_segment(m, candidate, pad):
                    approach = candidate
                    break
        rng = np.random.default_rng(self.seed)
        target = approach if approach is not None and np.array_equal(goal, pad) else goal
        best = float(np.linalg.norm(start - target))
        previous_target = target.copy()
        stagnant = 0
        escape = np.zeros(3)
        dirs = np.vstack([np.eye(3), -np.eye(3), np.asarray([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) / np.sqrt(3)])
        step_probe = max(2.0, m.res)

        def corridor_clear(pos, target, other_pos):
            if not safe_segment(m, pos, target):
                return False
            if not len(other_pos):
                return True
            delta = target - pos
            fraction = np.clip((other_pos - pos) @ delta / max(float(delta @ delta), 1e-09), 0.0, 1.0)
            closest = pos + fraction[:, None] * delta
            return bool((np.linalg.norm(other_pos - closest, axis=1) >= self.safety_distance).all())

        def desired_velocity(pos, g, others):
            nonlocal best, stagnant, escape, previous_target
            other_pos = np.asarray(others[0]).reshape(-1, 3)
            returning = pad is not None and np.array_equal(g, pad)
            if returning and approach is not None:
                aligned = np.linalg.norm(pos[:2] - pad[:2]) <= 1.0 and pad[2] <= pos[2] <= approach[2] + 1.0
                if aligned and corridor_clear(pos, pad, other_pos):
                    delta = pad - pos
                    return delta * min(1.0 / DT, FOLLOW_LAND_SPEED / max(np.linalg.norm(delta), 1e-06))
                g = approach
                delta = g - pos
                distance = np.linalg.norm(delta)
                if distance <= self.influence_radius and corridor_clear(pos, g, other_pos):
                    return delta * min(1.0 / DT, min(2.0, distance) / max(distance, 1e-06))
            elif np.linalg.norm(g - pos) < PAD_RADIUS and (returning or not len(other_pos)) and corridor_clear(pos, g, other_pos):
                return (g - pos) / DT
            dist = np.linalg.norm(g - pos)
            if not np.array_equal(g, previous_target):
                best, stagnant = (dist, 0)
                previous_target = g.copy()
            if dist < best - 0.4:
                best = dist
                stagnant = 0
            else:
                stagnant += 1
            attractive = self.attraction * (g - pos) / max(dist, 1e-06)
            sample = pos[None, :] + dirs * step_probe
            occupied = m.out_of_bounds_many(sample) | m.collides_many(sample)
            clear = m.clearance_many(sample)
            risk = np.where(occupied, 1.0, np.clip((self.influence_radius - clear) / self.influence_radius, 0, 1) ** 2)
            force = (-dirs * risk[:, None]).sum(axis=0)
            force *= self.repulsion / max(1.0, len(dirs) / 6.0)
            for op in other_pos:
                diff = pos - op
                d = np.linalg.norm(diff)
                if 1e-06 < d < self.influence_radius:
                    force += self.repulsion * min(5.0, (1.0 / max(d, self.safety_distance) - 1.0 / self.influence_radius) * 20.0) * diff / d
            xmin, xmax, ymin, ymax, _, _ = m.bounds
            walls = np.array([pos[0] - xmin, xmax - pos[0], pos[1] - ymin, ymax - pos[1], pos[2] - m.bounds[4], m.z_limit - pos[2]])
            normal = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
            force += (normal * np.clip((self.influence_radius - walls) / self.influence_radius, 0.0, 1.0)[:, None]).sum(axis=0) * self.repulsion
            if stagnant >= self.escape_after:
                if stagnant % self.escape_after == 0:
                    escape = rng.normal(size=3)
                    escape /= max(np.linalg.norm(escape), 1e-06)
                force += 2.0 * escape
            v = attractive + force
            if np.linalg.norm(v) < 1e-07:
                v = attractive
            return v / max(np.linalg.norm(v), 1e-06) * min(env.vmax, dist / DT)
        return desired_velocity
