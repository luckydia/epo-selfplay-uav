"""Grid A* and its collision-checked smoothed variant."""


import heapq
import math
import time

import numpy as np

from ..envs.drone_env import MultiDroneBuildingEnv
from ..maps.building_map import binary_dilation
from .common import (
    PlannerResult,
    choose_planning_altitude,
    euclidean_path_length,
    failed,
    make_level_path,
    path_is_collision_free,
    smooth_shortcuts,
)

class AStarGridPlanner:
    """2.5D A* on the (possibly coarsened) height map at a fixed flight altitude."""

    def __init__(self, max_cells: int = 40000, safety_margin: float = 3.0) -> None:
        self.max_cells = int(max_cells)
        self.safety_margin = float(safety_margin)

    def plan(self, env: MultiDroneBuildingEnv, start, goal, planning_altitude: float | None = None) -> PlannerResult:
        t0 = time.time()
        m = env.map
        alt = choose_planning_altitude(m, start, goal, planning_altitude)
        s = max(1, int(math.ceil(math.sqrt(m.nx * m.ny / self.max_cells))))
        ncx, ncy = m.nx // s, m.ny // s
        Hc = m.H[:ncx * s, :ncy * s].reshape(ncx, s, ncy, s).max(axis=(1, 3))
        blocked = Hc >= (alt - self.safety_margin)
        cell = m.res * s
        iters = int(math.ceil(self.safety_margin / cell))
        if binary_dilation is not None and iters > 0:
            blocked = binary_dilation(blocked, iterations=iters)
        blocked = blocked | m.small_block_mask(alt, self.safety_margin, ncx, ncy, cell)    # poles, towers, wires

        def to_node(p):
            return (int(np.clip((p[0] - m.xmin) // cell, 0, ncx - 1)), int(np.clip((p[1] - m.ymin) // cell, 0, ncy - 1)))

        sn, gn = to_node(start), to_node(goal)
        for (ci, cj) in (sn, gn):
            blocked[max(ci - 1, 0):ci + 2, max(cj - 1, 0):cj + 2] = False
        nodes = self._astar(blocked, sn, gn)
        if nodes is None:
            return PlannerResult("A*", False, [], float("inf"), time.time() - t0, 0, float("inf"), False, {"altitude": alt})
        horiz = [np.array([m.xmin + (i + 0.5) * cell, m.ymin + (j + 0.5) * cell, alt], dtype=np.float32) for i, j in nodes]
        path = make_level_path(start, horiz, goal, alt)
        free = path_is_collision_free(m, path)
        return PlannerResult(
            "A*", bool(free), path, euclidean_path_length(path), time.time() - t0, len(path),
            float(np.linalg.norm(path[-1] - goal)), bool(free), {"altitude": alt, "cell": cell, "nodes": len(nodes)},
        )

    @staticmethod
    def _astar(blocked: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        nx_, ny_ = blocked.shape
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

        def h(a):
            dx, dy = abs(a[0] - goal[0]), abs(a[1] - goal[1])
            return (dx + dy) + (1.414 - 2.0) * min(dx, dy)

        g = {start: 0.0}
        parent = {start: None}
        heap = [(h(start), start)]
        closed = set()
        while heap:
            _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == goal:
                out = []
                while cur is not None:
                    out.append(cur)
                    cur = parent[cur]
                return out[::-1]
            closed.add(cur)
            for dx, dy, c in moves:
                nx2, ny2 = cur[0] + dx, cur[1] + dy
                if not (0 <= nx2 < nx_ and 0 <= ny2 < ny_) or blocked[nx2, ny2]:
                    continue
                if dx != 0 and dy != 0 and (blocked[cur[0] + dx, cur[1]] or blocked[cur[0], cur[1] + dy]):
                    continue                                        # no corner cutting
                nb = (nx2, ny2)
                ng = g[cur] + c
                if ng < g.get(nb, float("inf")):
                    g[nb] = ng
                    parent[nb] = cur
                    heapq.heappush(heap, (ng + h(nb), nb))
        return None

class AStarSmoothPlanner:

    def __init__(self, max_cells=40000, safety_margin=2.0, altitude_trials=5):
        self.astar = AStarGridPlanner(max_cells=max_cells, safety_margin=safety_margin)
        self.safety_margin = float(safety_margin)
        self.altitude_trials = int(altitude_trials)

    def plan(self, env, start, goal, planning_altitude=None):
        t0 = time.perf_counter()
        m = env.map
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)
        if planning_altitude is None:
            base = choose_planning_altitude(m, start, goal, clearance=self.safety_margin)
            highest = min(m.z_limit - 2.0, max(float(start[2]), float(goal[2]), m.max_height) + self.safety_margin + 1.0)
            alts = np.unique(np.clip(np.linspace(base, max(base, highest), max(1, self.altitude_trials)), max(start[2], goal[2]) + 0.1, m.z_limit - 1.0))
        else:
            alts = [planning_altitude]
        candidates = []
        for altitude in alts:
            raw = self.astar.plan(env, start, goal, planning_altitude=float(altitude))
            if not raw.success:
                continue
            path = smooth_shortcuts(m, raw.path, self.safety_margin)
            if path_is_collision_free(m, path):
                candidates.append((euclidean_path_length(path), path, altitude, len(raw.path)))
        if not candidates:
            return failed('A*+smooth', t0, 'no collision-free route at tested altitudes', {'altitudes': list(map(float, alts))})
        length, path, alt, n_raw = min(candidates, key=lambda x: x[0])
        return PlannerResult('A*+smooth', True, path, length, time.perf_counter() - t0, len(path), float(np.linalg.norm(path[-1] - goal)), True, {'altitude': float(alt), 'raw_waypoints': n_raw, 'smoothed_waypoints': len(path), 'altitude_trials': len(alts)})
