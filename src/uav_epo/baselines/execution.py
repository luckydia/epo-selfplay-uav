"""Waypoint following and full-mission simulator execution."""


from typing import Any
import math
import time

import numpy as np

from ..config import (
    DT,
    FOLLOW_BRAKE,
    FOLLOW_CRUISE_FRACTION,
    FOLLOW_KV,
    FOLLOW_LAND_SPEED,
    FOLLOW_LOOKAHEAD,
    MAX_EPISODE_STEPS,
    REACT_GAIN,
    REACT_OFF_DIST,
    REACT_RANGE,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from .common import PlannerResult, euclidean_path_length

def plan_full_mission(planner: Any, env: MultiDroneBuildingEnv, start: np.ndarray,
                      delivery: np.ndarray, home: np.ndarray,
                      planning_altitude: float | None = None) -> PlannerResult:
    """Plan both legs with an identical static-map A*/RRT configuration.

    Classical baseline success means static-geometric feasibility of both legs
    within the optimistic MAX_SPEED travel-time bound, not executed dynamic flight
    or demonstrated low-speed landing. This distinction is shown in output.
    """
    outbound = planner.plan(env, start, delivery, planning_altitude)
    if not outbound.success or not outbound.path:
        return PlannerResult(outbound.algorithm, False, outbound.path, float("inf"),
                             outbound.planning_time, outbound.steps,
                             float(np.linalg.norm(start - home)), False,
                             {"delivery_reached": False, "landing_success": False,
                              "return_planned": False, "static_geometric_only": True,
                              "reason": "outbound path unavailable"})
    inbound = planner.plan(env, delivery, home, planning_altitude)
    path = outbound.path + inbound.path[1:] if inbound.path else outbound.path
    length = euclidean_path_length(path)
    duration_lower_bound = length / env.vmax
    feasible = (outbound.success and inbound.success and inbound.collision_free and
                duration_lower_bound <= env.max_episode_steps * DT)
    return PlannerResult(
        outbound.algorithm, bool(feasible), path, length,
        outbound.planning_time + inbound.planning_time,
        outbound.steps + inbound.steps, float(np.linalg.norm(path[-1] - home)),
        bool(outbound.collision_free and inbound.collision_free),
        {"delivery_reached": True, "landing_success": False,
         "return_planned": bool(inbound.success), "optimistic_flight_time_s": duration_lower_bound,
         "static_geometric_only": True, "delivery_index": len(outbound.path) - 1},
    )

class PathFollower:
    """
    Flies a waypoint path (from A* / RRT) with the same information a real drone has: estimated position / velocity /
    wind and the range sensor. Pure pursuit on the estimate, speed profile (curves, landing), drag feed-forward and a
    reactive repulsion from nearby range returns. Works with realism on or off (it only uses the env's estimate API).
    """

    def __init__(self, path, lookahead: float = FOLLOW_LOOKAHEAD, cruise_fraction: float = FOLLOW_CRUISE_FRACTION,
                 reactive: bool = True, kv: float = FOLLOW_KV, brake: float = FOLLOW_BRAKE) -> None:
        P = np.asarray(path, dtype=np.float64).reshape(-1, 3)
        keep = [0] + [k for k in range(1, len(P)) if np.linalg.norm(P[k] - P[k - 1]) > 1e-6]
        self.P = P[keep]
        self.seglen = np.linalg.norm(np.diff(self.P, axis=0), axis=1) if len(self.P) > 1 else np.zeros(0)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.total = float(self.cum[-1])
        self.lookahead, self.cruise_fraction, self.reactive, self.kv, self.brake = lookahead, cruise_fraction, reactive, kv, brake
        self.i = 0

    def _progress(self, p: np.ndarray) -> float:
        """Arc length of the closest path point (searched in a short window ahead: progress never goes backwards)."""
        if len(self.P) < 2:
            return 0.0
        best = (float("inf"), self.i, 0.0)
        for k in range(self.i, min(self.i + 8, len(self.P) - 1)):
            a, b = self.P[k], self.P[k + 1]
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + t * ab)))
            if d < best[0]:
                best = (d, k, t)
        self.i = best[1]
        return float(self.cum[best[1]] + best[2] * self.seglen[best[1]])

    def _point_at(self, s: float) -> np.ndarray:
        if self.total <= 0.0:
            return self.P[0].copy()
        s = float(np.clip(s, 0.0, self.total))
        return np.array([np.interp(s, self.cum, self.P[:, k]) for k in range(3)])

    def act(self, env: "MultiDroneBuildingEnv", apf_velocity=None, orca=None) -> np.ndarray:
        """Action (1, 3) in the env's goal-aligned frame for the current estimated state."""
        p = env.est_pos(terminal=True)[0].astype(np.float64)
        v = env.est_vel()[0].astype(np.float64)
        wind = env.est_wind()[0].astype(np.float64)
        s = self._progress(p)
        tgt = self._point_at(s + self.lookahead)
        to = tgt - p
        d = float(np.linalg.norm(to))
        dirv = to / d if d > 1e-6 else np.zeros(3)
        v_des = self.cruise_fraction * env.vmax
        far = self._point_at(s + 2.5 * self.lookahead) - tgt                    # slow down for sharp turns
        if d > 1e-6 and np.linalg.norm(far) > 1e-6:
            v_des *= float(np.clip(0.5 + 0.5 * np.dot(dirv, far / np.linalg.norm(far)), 0.35, 1.0))
        d_goal = float(np.linalg.norm(env.goal[0] - p))
        if apf_velocity is not None or orca is not None:
            active = env.hazard_active
            others = env.hazard_pos[active], env.hazard_vel[active]
        if apf_velocity is not None:
            preferred = apf_velocity(p, env.goal[0], others)
            speed = float(np.linalg.norm(preferred))
            dirv = preferred / max(speed, 1e-6)
            v_des = min(v_des, speed)
        if int(env.mission_phase[0]) == 1:                                       # landing approach: brake to a crawl
            v_des = min(v_des, FOLLOW_LAND_SPEED + math.sqrt(2.0 * self.brake * max(d_goal - 2.0, 0.0)))
        preferred = v_des * dirv
        if orca is not None:
            preferred = orca.avoid(p, v, preferred, others, v_des)
        a_cmd = self.kv * (preferred - v) - env.drag_accel((v - wind)[None, :])[0]
        if self.reactive and env.last_rays is not None and d_goal > REACT_OFF_DIST:
            ray_dirs, ray_dist, _ = env.last_rays
            w = np.clip(1.0 - ray_dist[0] / REACT_RANGE, 0.0, 1.0) ** 2
            w[-1] = 0.0                                                         # the ground below is not an obstacle to avoid
            a_cmd = a_cmd - (REACT_GAIN / 6.0) * (w[:, None] * ray_dirs[0]).sum(axis=0)
        act_world = env.acc_to_action(a_cmd[None, :])
        return env.world_to_local(act_world).astype(np.float32)

def execute_planned_mission(env: MultiDroneBuildingEnv, planned: PlannerResult | None,
                            saved_state: dict[str, np.ndarray], max_steps: int = MAX_EPISODE_STEPS,
                            noise_seed: int | None = None, hazard_controller=None,
                            apf=None, orca=None) -> PlannerResult:
    """
    Fly a two-leg static plan (plan_full_mission) in the same simulator as the learned policy (dynamics, delay, noisy
    localisation, wind, range sensor). The planners know the true map and the true start (launch from a surveyed pad);
    the follower only knows the estimated state. Success = delivery + low-speed pad landing without collision.
    """
    if planned is None and apf is None:
        raise ValueError("A mission plan or APF controller is required")
    if planned is not None and not (planned.path and planned.extra.get("return_planned", False)):
        start = saved_state["pos"][0].copy()
        return PlannerResult(planned.algorithm, False, [start], float("inf"), planned.planning_time, 0, float("inf"), False,
                             {"delivery_reached": False, "landing_success": False, "executed": False, "reason": "no complete plan",
                              "delivery_index": None, "planning_time": planned.planning_time})
    env.set_state(saved_state)
    env.steps = 0
    if noise_seed is not None:
        env.reseed_noise(noise_seed)
    home = env.home[0].copy()
    env._get_obs()                                   # refresh frame / estimates / rays after the state restore
    name = "APF" if apf is not None else "ORCA" if orca is not None else planned.algorithm
    plan_time = planned.planning_time if planned is not None else 0.0
    split = planned.extra.get("delivery_index") if planned is not None else None
    initial_path = (planned.path[:split + 1] if split is not None else planned.path
                    if planned is not None else [env.pos[0], env.goal[0]])
    follower = PathFollower(initial_path, reactive=apf is None)
    apf_velocity = apf.velocity_controller(env, env.pos[0], env.goal[0]) if apf is not None else None
    path = [env.pos[0].copy()]
    delivered = completed = collided = timed_out = False
    delivery_index = None
    final_pos = path[0]
    t_ctrl = 0.0
    encounter_keys = ("bird_collisions", "pedestrian_collisions", "bird_near_misses", "pedestrian_near_misses")
    encounters = dict.fromkeys(encounter_keys, 0)
    hazard_collisions = hazard_near_misses = 0
    min_hazard_sep = float("inf")
    for _ in range(max_steps):
        ti = time.perf_counter()
        a = follower.act(env, apf_velocity, orca)
        t_ctrl += time.perf_counter() - ti
        hazard_actions = hazard_controller(env) if hazard_controller is not None else None
        _, _, term, trunc, info = env.step(a, hazard_actions=hazard_actions)
        hazard_collisions += int(info["hazard_hit"][0])
        hazard_near_misses += int(info["hazard_near_miss"][0])
        min_hazard_sep = min(min_hazard_sep, float(info["min_hazard_separation"][0]))
        for key in encounter_keys:
            encounters[key] += int(info[f"n_{key}"])
        final_pos = info["final_pos"][0].copy()
        path.append(final_pos)
        if info["delivery_reached"][0]:
            delivered = True
            delivery_index = len(path) - 1
            if apf is not None:
                apf_velocity = apf.velocity_controller(env, env.pos[0], env.goal[0])
            elif split is not None:
                follower = PathFollower([env.pos[0].copy(), *planned.path[split + 1:]])
        completed = bool(info["reached"][0])
        collided = bool(info["collided"][0])
        timed_out = bool(trunc[0])
        if term[0] or trunc[0]:
            break
    return PlannerResult(
        name, completed and delivered and not collided, path, euclidean_path_length(path),
        plan_time + t_ctrl, len(path) - 1, float(np.linalg.norm(final_pos - home)), not collided,
        {"delivery_reached": delivered, "landing_success": completed, "timeout": timed_out, "delivery_index": delivery_index,
         "executed": True, "planned_length": float(planned.path_length) if planned is not None else float("nan"),
         "planning_time": plan_time, "hazard_collisions": hazard_collisions, "hazard_near_misses": hazard_near_misses,
         "minimum_hazard_separation_m": min_hazard_sep if np.isfinite(min_hazard_sep) else float("nan"),
         **encounters,
         "ms_per_decision": 1000.0 * t_ctrl / max(1, len(path) - 1)},
    )
