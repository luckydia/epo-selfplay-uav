"""Rapidly exploring random trees and the rewiring RRT* variant."""


import random
import time

import numpy as np

from ..envs.drone_env import MultiDroneBuildingEnv
from ..envs.geometry import segment_is_free
from .common import (
    PlannerResult,
    choose_planning_altitude,
    euclidean_path_length,
    failed,
    make_level_path,
    path_is_collision_free,
    safe_segment,
    smooth_shortcuts,
)

class RRTPlanner:
    """2.5D RRT at a fixed altitude; nearest neighbour by brute-force numpy (fast for <= 4000 nodes)."""

    def __init__(self, max_iterations: int = 4000, step_size: float | None = None, goal_sample_rate: float = 0.15) -> None:
        self.max_iterations = int(max_iterations)
        self.step_size = step_size
        self.goal_sample_rate = float(goal_sample_rate)

    def plan(self, env: MultiDroneBuildingEnv, start, goal, planning_altitude: float | None = None) -> PlannerResult:
        t0 = time.time()
        m = env.map
        alt = choose_planning_altitude(m, start, goal, planning_altitude)
        xmin, xmax, ymin, ymax, _, _ = m.bounds
        step = self.step_size if self.step_size is not None else max(xmax - xmin, ymax - ymin) / 35.0
        start_level = np.array([start[0], start[1], alt], dtype=np.float32)
        goal_level = np.array([goal[0], goal[1], alt], dtype=np.float32)
        if not segment_is_free(m, start, start_level):
            return PlannerResult("RRT", False, [], float("inf"), time.time() - t0, 0, float("inf"), False,
                                 {"reason": "start climb blocked"})

        nodes = np.zeros((self.max_iterations + 2, 3), dtype=np.float32)
        parents = np.full(self.max_iterations + 2, -1, dtype=np.int64)
        nodes[0] = start_level
        n = 1
        found = None
        for _ in range(self.max_iterations):
            if random.random() < self.goal_sample_rate:
                sample = goal_level
            else:
                sample = np.array([np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax), alt], dtype=np.float32)
            near = int(np.argmin(np.sum((nodes[:n, :2] - sample[:2]) ** 2, axis=1)))
            direction = sample - nodes[near]
            norm = float(np.linalg.norm(direction))
            if norm < 1e-8:
                continue
            new = (nodes[near] + direction / norm * min(step, norm)).astype(np.float32)
            if not segment_is_free(m, nodes[near], new):
                continue
            nodes[n], parents[n] = new, near
            n += 1
            if np.linalg.norm(new - goal_level) <= step and segment_is_free(m, new, goal_level):
                nodes[n], parents[n] = goal_level, n - 1
                found = n
                n += 1
                break

        if found is None:
            nearest = float(np.min(np.linalg.norm(nodes[:n] - goal_level, axis=1)))
            return PlannerResult("RRT", False, [], float("inf"), time.time() - t0, n, nearest, False, {"altitude": alt, "tree_nodes": n})
        rev, i = [], found
        while i != -1:
            rev.append(nodes[i].copy())
            i = int(parents[i])
        path = make_level_path(start, rev[::-1], goal, alt)
        free = path_is_collision_free(m, path)
        return PlannerResult(
            "RRT", bool(free), path, euclidean_path_length(path), time.time() - t0, len(path),
            float(np.linalg.norm(path[-1] - goal)), bool(free), {"altitude": alt, "tree_nodes": n, "step_size": step},
        )

class RRTStarPlanner:

    def __init__(self, max_iterations=2200, step_size=12.0, rewire_radius=28.0, goal_sample_rate=0.12, safety_margin=0.0, seed=0, informed=True):
        self.max_iterations = int(max_iterations)
        self.step_size = float(step_size)
        self.rewire_radius = float(rewire_radius)
        self.goal_sample_rate = float(goal_sample_rate)
        self.safety_margin = float(safety_margin)
        self.seed = seed
        self.informed = informed

    def plan(self, env, start, goal, planning_altitude=None):
        t0 = time.perf_counter()
        m = env.map
        rng = np.random.default_rng(self.seed)
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        if not safe_segment(m, start, start) or not safe_segment(m, goal, goal):
            return failed('RRT*', t0, 'invalid start or goal')
        if safe_segment(m, start, goal, self.safety_margin):
            p = [start.astype(np.float32), goal.astype(np.float32)]
            return PlannerResult('RRT*', True, p, euclidean_path_length(p), time.perf_counter() - t0, 2, 0.0, True, {'tree_nodes': 2, 'direct': True})
        xyz = [start]
        parent = [-1]
        cost = [0.0]
        children = [set()]
        best_idx = None
        best_cost = float('inf')
        goal_edges = {}
        bounds = np.asarray([[m.bounds[0], m.bounds[2], max(m.bounds[4] + 1.0, 0.5)], [m.bounds[1], m.bounds[3], m.z_limit - 0.5]])
        if planning_altitude is not None:
            bounds[0, 2] = max(bounds[0, 2], min(start[2], goal[2], planning_altitude) - 15)
            bounds[1, 2] = min(bounds[1, 2], max(start[2], goal[2], planning_altitude) + 15)
        for it in range(self.max_iterations):
            if rng.random() < self.goal_sample_rate:
                sample = goal
            elif self.informed and np.isfinite(best_cost) and (rng.random() < 0.8):
                for _ in range(40):
                    trial = rng.uniform(bounds[0], bounds[1])
                    if np.linalg.norm(trial - start) + np.linalg.norm(trial - goal) < best_cost:
                        break
                sample = trial
            else:
                sample = rng.uniform(bounds[0], bounds[1])
            arr = np.asarray(xyz)
            d = np.linalg.norm(arr - sample, axis=1)
            ni = int(np.argmin(d))
            if d[ni] < 1e-09:
                continue
            new = xyz[ni] + (sample - xyz[ni]) * min(1.0, self.step_size / d[ni])
            if not safe_segment(m, xyz[ni], new, self.safety_margin):
                continue
            distances = np.linalg.norm(arr - new, axis=1)
            near = np.flatnonzero(distances <= self.rewire_radius)
            best_parent = ni
            new_cost = cost[ni] + float(distances[ni])
            for j in near:
                j = int(j)
                c = cost[j] + float(distances[j])
                if c < new_cost and safe_segment(m, xyz[j], new, self.safety_margin):
                    best_parent = j
                    new_cost = c
            idx = len(xyz)
            xyz.append(new)
            parent.append(best_parent)
            cost.append(new_cost)
            children.append(set())
            children[best_parent].add(idx)
            for j in near:
                j = int(j)
                if j == best_parent:
                    continue
                candidate = new_cost + float(distances[j])
                if candidate + 1e-08 >= cost[j]:
                    continue
                a = best_parent
                ancestral = False
                while a != -1:
                    if a == j:
                        ancestral = True
                        break
                    a = parent[a]
                if ancestral or not safe_segment(m, new, xyz[j], self.safety_margin):
                    continue
                children[parent[j]].discard(j)
                parent[j] = idx
                children[idx].add(j)
                delta = candidate - cost[j]
                stack = [j]
                while stack:
                    node = stack.pop()
                    cost[node] += delta
                    stack.extend(children[node])
            dg = float(np.linalg.norm(new - goal))
            if dg <= self.step_size * 1.5 and safe_segment(m, new, goal, self.safety_margin):
                goal_edges[idx] = dg
            if goal_edges:
                best_idx = min(goal_edges, key=lambda node: cost[node] + goal_edges[node])
                best_cost = cost[best_idx] + goal_edges[best_idx]
        if best_idx is None:
            return failed('RRT*', t0, 'no route', {'tree_nodes': len(xyz)})
        route = []
        i = best_idx
        while i != -1:
            route.append(np.asarray(xyz[i], dtype=np.float32))
            i = parent[i]
        path = smooth_shortcuts(m, list(reversed(route)) + [goal.astype(np.float32)], self.safety_margin)
        free = path_is_collision_free(m, path)
        return PlannerResult('RRT*', free, path, euclidean_path_length(path), time.perf_counter() - t0, len(path), float(np.linalg.norm(path[-1] - goal)), free, {'tree_nodes': len(xyz), 'iterations': self.max_iterations, 'safety_margin': self.safety_margin})
