"""Three-dimensional reciprocal velocity obstacle controller."""


import time

from scipy.optimize import minimize
import numpy as np

from ..config import DRAG, DT, MAX_ACC, MAX_EPISODE_STEPS, MAX_SPEED, SAFE_DISTANCE
from .astar import AStarSmoothPlanner
from .common import (
    PlannerResult,
    euclidean_path_length,
    failed,
    path_is_collision_free,
    safe_segment,
    simulate,
)

def orca_planes(position, velocity, other_positions, other_velocities, radius, tau, dt, reciprocal=True):
    """3D sphere VO half-spaces (normal, point on permissible boundary)."""
    planes = []
    for q, vj in zip(np.asarray(other_positions).reshape(-1, 3), np.asarray(other_velocities).reshape(-1, 3)):
        p = np.asarray(q) - position
        vrel = np.asarray(velocity) - vj
        dist2 = float(p @ p)
        R = float(radius)
        R2 = R * R
        if dist2 > R2:
            w = vrel - p / tau
            wd = float(w @ p)
            if wd < 0 and wd * wd > R2 * float(w @ w):
                wn = np.linalg.norm(w)
                n = w / max(wn, 1e-09)
                u = (R / tau - wn) * n
            else:
                d = np.sqrt(dist2)
                axis = p / d
                par = float(vrel @ axis)
                perp = vrel - par * axis
                perpn = np.linalg.norm(perp)
                if perpn < 1e-09:
                    vref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                    tangent = np.cross(axis, vref)
                    tangent /= np.linalg.norm(tangent)
                else:
                    tangent = perp / perpn
                leg = np.sqrt(max(dist2 - R2, 0.0))
                ray = leg / d * axis + R / d * tangent
                candidate = ray * max(0.0, float(vrel @ ray))
                u = candidate - vrel
                n = leg / d * tangent - R / d * axis
        else:
            w = vrel - p / dt
            wn = np.linalg.norm(w)
            if wn < 1e-09:
                n = -p / max(np.linalg.norm(p), 1e-09)
                if np.linalg.norm(n) < 1e-09:
                    n = np.array([1.0, 0.0, 0.0])
            else:
                n = w / wn
            u = (R / dt - wn) * n
        plane_point = np.asarray(velocity) + (0.5 if reciprocal else 1.0) * u
        planes.append((n, plane_point))
    return planes

def project_velocity(preferred, planes, max_speed=MAX_SPEED):
    """Small convex QP (SLSQP) for closest feasible velocity satisfying ORCA planes."""
    pref = np.asarray(preferred, dtype=float)
    if not planes:
        return pref * min(1.0, max_speed / max(np.linalg.norm(pref), 1e-09))
    constraints = [{'type': 'ineq', 'fun': lambda x, n=n, p=p: float(n @ (x - p)), 'jac': lambda x, n=n, p=p: n} for n, p in planes]
    constraints.append({'type': 'ineq', 'fun': lambda x: max_speed ** 2 - float(x @ x), 'jac': lambda x: -2.0 * x})
    x0 = pref * min(1.0, max_speed / max(np.linalg.norm(pref), 1e-09))
    out = minimize(lambda x: 0.5 * float(np.sum((x - pref) ** 2)), x0, jac=lambda x: x - pref, method='SLSQP', constraints=constraints, options={'maxiter': 70, 'ftol': 1e-07, 'disp': False})
    if out.success and np.linalg.norm(out.x) <= max_speed + 0.0001 and (min((float(n @ (out.x - p)) for n, p in planes)) >= -0.0001):
        return out.x
    out = minimize(lambda x: 0.5 * float(np.sum((x - pref) ** 2)) + 100.0 * sum((max(0.0, -float(n @ (x - p))) ** 2 for n, p in planes)), x0, method='SLSQP', constraints=[constraints[-1]], options={'maxiter': 70})
    return np.asarray(out.x if out.success else x0)

class ORCAPlanner:

    def __init__(self, time_horizon=5.0, safety_radius=SAFE_DISTANCE, reciprocal=True, max_steps=MAX_EPISODE_STEPS, max_cells=40000):
        self.time_horizon = float(time_horizon)
        self.safety_radius = float(safety_radius)
        self.reciprocal = bool(reciprocal)
        self.max_steps = int(max_steps)
        self.global_planner = AStarSmoothPlanner(max_cells=max_cells)

    def avoid(self, position, velocity, preferred, others, max_speed):
        """Project a preferred velocity using the supplied actors' kinematics."""
        planes = orca_planes(position, velocity, *others, self.safety_radius, self.time_horizon, DT, self.reciprocal)
        return project_velocity(preferred, planes, max_speed)

    def plan(self, env, start, goal, planning_altitude=None, others_fn=None):
        t0 = time.perf_counter()
        m = env.map
        start = np.asarray(start, dtype=np.float32)
        goal = np.asarray(goal, dtype=np.float32)
        if not safe_segment(m, start, start) or not safe_segment(m, goal, goal):
            return failed('ORCA', t0, 'invalid start/goal')
        route = self.global_planner.plan(env, start, goal, planning_altitude)
        if not route.success:
            return failed('ORCA', t0, 'global A* path not found', {'global_reason': route.extra})
        waypoint_index = 1

        def controller(pos, vel, g, others, k):
            nonlocal waypoint_index
            while waypoint_index < len(route.path) - 1 and np.linalg.norm(pos - route.path[waypoint_index]) < 5.0:
                waypoint_index += 1
            target = route.path[waypoint_index]
            direction = target - pos
            dist = float(np.linalg.norm(direction))
            pref = direction / max(dist, 1e-08) * min(MAX_SPEED, max(0.4, dist / DT))
            desired = self.avoid(pos, vel, pref, others, env.vmax)
            return np.clip(((desired - vel) / DT + DRAG * vel) / MAX_ACC, -1.0, 1.0)
        path, reached, collided, compute, extra = simulate(env, start, goal, controller, self.max_steps, others_fn)
        free = path_is_collision_free(m, path) and (not collided)
        return PlannerResult('ORCA', bool(reached and (not collided)), path, euclidean_path_length(path), route.planning_time + compute, len(path) - 1, float(np.linalg.norm(path[-1] - goal)), free, {**extra, 'global_planning_sec': route.planning_time, 'controller_sec': compute, 'wall_time': time.perf_counter() - t0, 'reciprocal': self.reciprocal})
