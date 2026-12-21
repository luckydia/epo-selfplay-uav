"""Multi-UAV delivery environment and episode lifecycle."""


from pathlib import Path
from typing import Any
import copy
import itertools
import math
import random

from gymnasium import spaces
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..config import (
    ACTION_DIM,
    BENCHMARK_CROP_WIDTH,
    BENCHMARK_EPISODE_STEPS,
    BENCHMARK_MISSION_BINS,
    BIRD_CEILING_MARGIN,
    BIRD_MIN_ALTITUDE,
    BIRD_NOTICE_PROBABILITY,
    BIRD_NOTICE_RANGE,
    BIRD_OBS_SPEED_SCALE,
    CEILING_COEF,
    CEILING_SOFT_ZONE,
    CLEARANCE_COEF,
    CLEARANCE_RADIUS,
    CLEARANCE_SAFE,
    CLIMB_COEF,
    COLLISION_PENALTY,
    CROP_LIFETIME_FACTOR,
    CROSSING_DIST,
    CROSSING_PROB,
    CROSSING_TRIES,
    CURR_END_DIST,
    DELIVERY_BONUS,
    DEPARTURE_CROSSING_PAIR_LIMIT,
    DEPARTURE_CROSSING_SECONDS,
    DRAG,
    DRONE_COLLISION_DISTANCE,
    DT,
    EGO_FRAME,
    GOAL_BONUS,
    GOAL_RADIUS,
    GRID_RES,
    G_ACC,
    HAZARD_OBS_DIM,
    HAZARD_STAGE_MULTIPLIERS,
    MAX_ACC,
    MAX_CROP_RADIUS,
    MAX_EPISODE_STEPS,
    MAX_HAZARD_STAGE,
    MAX_SPEED,
    MIN_GOAL_DIST,
    NUM_DRONES,
    NUM_STATIONS,
    OBS_DIM,
    PAD_ZONE_RADIUS,
    PEDESTRIAN_OBS_SPEED_SCALE,
    PROGRESS_COEF,
    PROXIMITY_COEF,
    RESPAWN_RETRIES,
    Realism,
    SAFE_DISTANCE,
    SPAWN_CEILING_MARGIN,
    SPAWN_CLEARANCE,
    SPEED_PEN_COEF,
    STATION_CROP_ATTEMPTS,
    STATION_SPAWN_ATTEMPTS,
    STEP_COST,
    TARGET_CROP_BUILDINGS,
    WELL_CLEAR_COEF,
    WELL_CLEAR_DISTANCE,
    _CAN_AZ,
    _CAN_DIST,
    _RAY_AZ,
    _RAY_VERT,
    hazard_counts_for_fleet,
    normalize_geojson_paths,
)
from ..maps.building_map import BuildingMap
from ..maps.sources import (
    BuildingSource,
    _SOURCE_CACHE,
    get_building_source,
    make_synthetic_source,
)
from ..visualization.plots import _print_color, draw_buildings
from .dynamics import command_to_acceleration, drag_acceleration, point_mass_step, realistic_step
from .geometry import (
    _closest_approach,
    _departure_track,
    route_encounter_distance,
    segment_is_free,
    swept_distances_to_actors,
    swept_pair_distances,
)
from .hazards import advance_pedestrian_route, reset_hazards, step_bird, step_hazards
from .observations import build_observations, update_broadcast, update_sensing
from .stations import pad_queue_position, sample_stations, schedule_landings

_ENV_STATE_FIELDS = (
    "pos", "vel", "goal", "home", "delivery_goal", "station_id", "mission_phase",
    "pad_queued", "pad_hold_slot", "pad_hold_pos", "pad_queue_since", "pad_approach_owner",
    "stations", "pad_busy_until", "agent_steps", "prev_dist", "yaw", "active",
    "acc", "prev_cmd", "sigma", "err_noise", "err_bias", "bias_dir", "bias_scale", "pos_err", "vel_err",
    "wind_err", "canyon", "delay_s", "tau", "gust", "wind_mean", "bc_pos", "bc_vel", "bc_phase", "bc_len",
    "bc_lat", "rx_pos", "rx_vel", "rx_age", "rx_phase", "rx_valid", "leg_out", "leg_back",
    "hazard_pos", "hazard_vel", "hazard_goal", "hazard_active", "hazard_road_idx", "hazard_road_dir",
    "bird_waypoint_kind", "bird_flock_waypoint", "bird_heading", "bird_turn_timer", "bird_turn_left",
    "bird_turn_side", "bird_burst_timer", "bird_burst_left", "bird_threat", "bird_reaction_left",
)

class CropFailure(Exception):
    """A drone could not be placed on the current crop even after several attempts: the crop must be resampled."""

class MultiDroneBuildingEnv(gym.Env):
    """Multi-UAV delivery environment with pads, map crops, and optional hazards.

    Bird and pedestrian actors have separate state and routes. Hazards can be
    disabled, scripted, or controlled by learned policies supplied by the
    trainer. A crop reset initializes UAVs, pads, and the active hazard stage.

    Several drones share one crop and one policy (self-play). Each agent delivers,
    then returns to its assigned rooftop station for low-speed landing.
    step() returns per-agent arrays:
        obs (N, OBS_DIM), reward (N,), terminated (N,) [landing or collision], truncated (N,) [time limit].
    Finished agents are respawned inside step(); info["final_obs"] / info["final_pos"] hold the state
    BEFORE the respawn (needed for critic bootstrapping of truncated episodes and for path logging).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        geojson_paths: list[str] | None = None,
        geojson_path: str | None = None,
        sources: list[BuildingSource] | None = None,
        num_drones: int = NUM_DRONES,
        max_episode_steps: int = MAX_EPISODE_STEPS,
        safe_distance: float = SAFE_DISTANCE,
        target_crop_buildings: int = TARGET_CROP_BUILDINGS,
        max_crop_radius: float = MAX_CROP_RADIUS,
        render_mode: str | None = None,
        realism: Realism | None = None,
        hazard_mode: str = "off",
        hazard_stage: int = 1,
        pedestrian_hazards: bool = False,
        crop_width: float | None = None,
        mission_range: tuple[float, float] | None = None,
        departure_crossing_prob: float = 0.0,
        fixed_missions: bool = False,
    ) -> None:
        super().__init__()
        self.realism = copy.copy(realism if realism is not None else config.ACTIVE_REALISM)
        if hazard_mode not in ("off", "scripted", "ppo"):
            raise ValueError("hazard_mode must be 'off', 'scripted', or 'ppo'")
        self.hazard_mode = hazard_mode
        self.pedestrian_hazards = pedestrian_hazards
        self.hazard_stage = int(np.clip(hazard_stage, 0, MAX_HAZARD_STAGE))
        self.real_scale = 1.0                            # trainer ramps this from 0 to 1 (noise / wind / delay); dynamics stay on
        self.vmax = float(self.realism.max_speed) if self.realism.enabled else MAX_SPEED
        self.noise_rng = np.random.RandomState(int(np.random.randint(0, 2 ** 31 - 1)))   # per-step noise (reseedable for paired evaluation)
        if sources is None:
            sources = [get_building_source(p) for p in normalize_geojson_paths(geojson_paths, geojson_path)]
        self.sources = list(sources)
        self.num_drones = int(num_drones)
        self.fixed_missions = fixed_missions
        if not 0.0 <= departure_crossing_prob <= 1.0:
            raise ValueError("departure_crossing_prob must be between 0 and 1")
        self.departure_crossing_prob = departure_crossing_prob
        self.max_episode_steps = int(max_episode_steps)
        self.crop_lifetime = CROP_LIFETIME_FACTOR * self.max_episode_steps
        self.crop_life_cur = self.crop_lifetime          # randomised per crop (see _new_crop)
        self.ceil_blend = 1.0                            # 0 = no ceiling, 1 = full ceiling (trainer curriculum)
        self.ceiling: float | None = None
        self.safe_distance = float(safe_distance)
        self.render_mode = render_mode
        self._init_kwargs = dict(
            num_drones=num_drones, max_episode_steps=max_episode_steps, safe_distance=safe_distance,
            target_crop_buildings=target_crop_buildings, max_crop_radius=max_crop_radius,
            realism=self.realism,
            hazard_mode=self.hazard_mode,
            hazard_stage=self.hazard_stage,
            pedestrian_hazards=self.pedestrian_hazards,
            crop_width=crop_width, mission_range=mission_range, fixed_missions=fixed_missions,
        )

        self.obs_dim = OBS_DIM + (HAZARD_OBS_DIM if hazard_mode != "off" else 0)
        self.action_dim = ACTION_DIM
        self.observation_space = spaces.Box(-1e3, 1e3, shape=(self.num_drones, self.obs_dim), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.num_drones, ACTION_DIM), dtype=np.float32)

        self.goal_min, self.goal_max = MIN_GOAL_DIST, CURR_END_DIST
        self.mission_min = 0.0
        self.mission_max: float | None = None
        if mission_range is not None:
            self.set_mission_range(*mission_range)
            self.set_goal_range(MIN_GOAL_DIST, mission_range[1])
        N = self.num_drones
        self.hazard_stage1_total = sum(self.hazard_counts_for_stage(1))
        largest_stage = HAZARD_STAGE_MULTIPLIERS.index(max(HAZARD_STAGE_MULTIPLIERS)) + 1
        self.max_birds, self.max_pedestrians = self.hazard_counts_for_stage(largest_stage)
        self.max_hazards = self.max_birds + self.max_pedestrians
        self.bird_indices = np.arange(self.max_birds, dtype=np.int32)
        self.pedestrian_indices = np.arange(self.max_birds, self.max_hazards, dtype=np.int32)
        self.pos = np.zeros((N, 3), dtype=np.float32)
        self.vel = np.zeros((N, 3), dtype=np.float32)
        self.goal = np.zeros((N, 3), dtype=np.float32)
        self.home = np.zeros((N, 3), dtype=np.float32)
        self.delivery_goal = np.zeros((N, 3), dtype=np.float32)
        self.station_id = np.zeros(N, dtype=np.int32)
        self.mission_phase = np.zeros(N, dtype=np.int32)  # 0 delivery, 1 return
        self.pad_queued = np.zeros(N, dtype=bool)
        self.pad_hold_slot = np.full(N, -1, dtype=np.int32)
        self.pad_hold_pos = np.zeros((N, 3), dtype=np.float32)
        self.pad_queue_since = np.full(N, -1, dtype=np.int64)
        self.stations = np.zeros((NUM_STATIONS, 3), dtype=np.float32)
        self.pad_busy_until = np.zeros(NUM_STATIONS, dtype=np.int64)
        self.pad_approach_owner = np.full(NUM_STATIONS, -1, dtype=np.int32)
        self.agent_steps = np.zeros(N, dtype=np.int64)
        self.active = np.zeros(N, dtype=bool)               # UAVs placed in the active crop
        self.hazard_pos = np.zeros((self.max_hazards, 3), dtype=np.float32)
        self.hazard_vel = np.zeros((self.max_hazards, 3), dtype=np.float32)
        self.hazard_goal = np.zeros((self.max_hazards, 3), dtype=np.float32)
        self.hazard_active = np.zeros(self.max_hazards, dtype=bool)
        self.hazard_kind = np.concatenate((np.zeros(self.max_birds), np.ones(self.max_pedestrians))).astype(np.float32)
        self.hazard_road_idx = np.full(self.max_hazards, -1, dtype=np.int32)
        self.hazard_road_dir = np.ones(self.max_hazards, dtype=np.int8)
        self.bird_waypoint_kind = np.zeros(self.max_birds, dtype=np.int8)
        self.bird_flock_waypoint = np.zeros(3, dtype=np.float32)
        self.bird_heading = np.zeros(self.max_birds, dtype=np.float32)
        self.bird_turn_timer = np.zeros(self.max_birds, dtype=np.float32)
        self.bird_turn_left = np.zeros(self.max_birds, dtype=np.float32)
        self.bird_turn_side = np.ones(self.max_birds, dtype=np.float32)
        self.bird_burst_timer = np.zeros(self.max_birds, dtype=np.float32)
        self.bird_burst_left = np.zeros(self.max_birds, dtype=np.float32)
        self.bird_threat = np.full(self.max_birds, -1, dtype=np.int32)
        self.bird_reaction_left = np.zeros(self.max_birds, dtype=np.float32)
        # realism state (all zeros / unused when realism is off)
        self.acc = np.zeros((N, 3), dtype=np.float32)            # actual acceleration (after the first-order lag)
        self.prev_cmd = np.zeros((N, 3), dtype=np.float32)       # last command, world frame, normalised
        self.sigma = np.ones(N, dtype=np.float32)                # per-episode position noise level [m]
        self.err_noise = np.zeros((N, 3), dtype=np.float32)
        self.err_bias = np.zeros((N, 3), dtype=np.float32)
        self.bias_dir = np.zeros((N, 3), dtype=np.float32)
        self.bias_scale = np.ones(N, dtype=np.float32)
        self.pos_err = np.zeros((N, 3), dtype=np.float32)        # estimate - truth
        self.vel_err = np.zeros((N, 3), dtype=np.float32)
        self.wind_err = np.zeros((N, 3), dtype=np.float32)
        self.canyon = np.zeros(N, dtype=np.float32)
        self.delay_s = np.zeros(N, dtype=np.float32)
        self.tau = np.full(N, 0.25, dtype=np.float32)
        self.gust = np.zeros((N, 3), dtype=np.float32)
        self.wind_mean = np.zeros(3, dtype=np.float32)
        bch = int(self.realism.bcast_lat_max) + 2
        self.bc_pos = np.zeros((bch, N, 3))                      # broadcast history of every drone (index 0 = newest)
        self.bc_vel = np.zeros((bch, N, 3))
        self.bc_phase = np.zeros((bch, N))
        self.bc_len = np.zeros(N, dtype=np.int64)
        self.bc_lat = np.ones(N, dtype=np.int64)
        self.rx_pos = np.zeros((N, N, 3))                        # what drone i last received from drone j
        self.rx_vel = np.zeros((N, N, 3))
        self.rx_age = np.zeros((N, N))
        self.rx_phase = np.zeros((N, N))
        self.rx_valid = np.zeros((N, N), dtype=bool)
        self.ray_vis = _RAY_VERT | (np.abs(_RAY_AZ) <= math.radians(0.5 * self.realism.sensor_hfov_deg))
        self.last_rays = None                                    # (world ray dirs, distances, visible mask) of the last observation
        self.leg_out = np.ones(N, dtype=np.float32)               # start to delivery distance of the current mission
        self.leg_back = np.ones(N, dtype=np.float32)              # delivery to home distance
        self.prev_dist = np.zeros(N, dtype=np.float32)
        self.yaw = np.zeros(N, dtype=np.float32)             # bearing of the goal; defines the goal-aligned frame
        self.sensor_rng = np.random.RandomState(12345)       # wire misses of the range sensor (kept separate)
        self.steps = 0
        self.crop_steps = 0
        self.fig = None
        self.ax = None

        src = random.choice(self.sources)
        self.map = BuildingMap(src, target_crop_buildings, max_crop_radius, GRID_RES, crop_width=crop_width)
        self.reset()

    # ---------- helpers ----------
    @property
    def bounds(self) -> tuple[float, ...]:
        return self.map.bounds

    @property
    def geojson_path(self) -> str:
        return self.map.source.name

    def make_copy(self, sources: list[BuildingSource] | None = None) -> "MultiDroneBuildingEnv":
        return MultiDroneBuildingEnv(sources=self.sources if sources is None else sources, **self._init_kwargs)

    def set_goal_range(self, min_dist: float, max_dist: float) -> None:
        self.goal_min, self.goal_max = float(min_dist), float(max_dist)

    def set_mission_limit(self, max_dist: float | None) -> None:
        """Hard cap on direct start to delivery to home distance; None disables it."""
        if max_dist is not None and max_dist <= 0:
            raise ValueError("mission distance limit must be positive")
        self.mission_max = None if max_dist is None else float(max_dist)

    def set_mission_range(self, minimum: float, maximum: float) -> None:
        """Set the direct round-trip distance window in metres."""
        if not 0 <= minimum < maximum:
            raise ValueError("Mission distances require 0 <= minimum < maximum")
        self.mission_min, self.mission_max = float(minimum), float(maximum)

    def get_state(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name).copy() for name in _ENV_STATE_FIELDS}

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        for k, v in state.items():
            setattr(self, k, v.copy())
        self.crop_steps = 0

    def _new_crop(self) -> None:
        """Resample unsuitable crops rather than crashing on a failed pad layout."""
        for _ in range(STATION_CROP_ATTEMPTS):
            self.map.resample_crop(random.choice(self.sources))
            self.crop_life_cur = max(1, int(self.crop_lifetime * np.random.uniform(0.6, 1.4)))
            self.crop_steps = 0
            self._apply_ceiling()
            self._sample_wind()
            if self._sample_stations():
                return
        raise RuntimeError(
            f"Unable to place {NUM_STATIONS} valid rooftop stations after "
            f"{STATION_CROP_ATTEMPTS} crop attempts; provide a larger map or adjust station constraints")

    def _valid_station(self, pad: np.ndarray) -> bool:
        """Check roof point and vertical landing approach against the raster and small obstacles."""
        m = self.map
        if m.out_of_bounds_many(pad[None])[0] or m.collides_many(pad[None])[0]:
            return False
        approach = pad[None, :] + np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 5.0],
                                             [0.0, 0.0, 8.0]], dtype=np.float32)
        return bool(not m.out_of_bounds_many(approach).any() and
                    not m.collides_many(approach).any())

    def _sample_stations(self) -> bool:
        return sample_stations(self)

    def _apply_ceiling(self) -> None:
        m = self.map
        zfree = m.bounds[5]
        m.z_limit = float(zfree + self.ceil_blend * (m.ceiling_target - zfree))
        self.ceiling = m.z_limit

    def set_ceiling_blend(self, blend: float) -> None:
        self.ceil_blend = float(np.clip(blend, 0.0, 1.0))
        self._apply_ceiling()

    def desync(self) -> None:
        """Random phase of the crop timer (used for training envs so they do not switch maps together)."""
        self.crop_steps = int(np.random.uniform(0.0, 0.9) * self.crop_life_cur)

    # ---------- goal-aligned (egocentric) frame ----------
    def _update_yaw(self) -> None:
        """Frame = rotation about z by the horizontal bearing to the goal; kept fixed when the drone is above the goal."""
        if not EGO_FRAME:
            return
        rel = self.goal - self.est_pos(terminal=True)      # Build the frame from the estimated position.
        horiz = np.linalg.norm(rel[:, :2], axis=1)
        self.yaw = np.where(horiz > 3.0, np.arctan2(rel[:, 1], rel[:, 0]), self.yaw).astype(np.float32)

    def world_to_local(self, v: np.ndarray) -> np.ndarray:
        """Rotate world-frame vectors (N, 3) into the goal-aligned frame (identity if EGO_FRAME is off)."""
        v = np.asarray(v, dtype=np.float32)
        if not EGO_FRAME:
            return v
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1).astype(np.float32)

    def local_to_world(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32)
        if not EGO_FRAME:
            return v
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1).astype(np.float32)

    def _route_conflict(self, start: np.ndarray, goal: np.ndarray, others: list[int]) -> float:
        return route_encounter_distance(start, goal, self.pos[others], self.goal[others])

    def _pad_queue_position(self, i: int, sid: int) -> tuple[int, np.ndarray] | None:
        return pad_queue_position(self, i, sid)

    def _respawn(self, i: int) -> None:
        """Spawn in a safe local launch corridor of the assigned rooftop station."""
        N = self.num_drones
        old_sid = int(self.station_id[i])
        if 0 <= old_sid < NUM_STATIONS and self.pad_approach_owner[old_sid] == i:
            self.pad_approach_owner[old_sid] = -1
        others = [j for j in range(N) if j != i and self.active[j]]   # not-yet-placed drones have stale pos / goal
        candidates = np.random.permutation(NUM_STATIONS)
        selected = None
        for sid in candidates:
            home = self.stations[int(sid)].copy()
            for _ in range(STATION_SPAWN_ATTEMPTS):
                a = np.random.uniform(0.0, 2.0 * np.pi)
                radius = np.random.uniform(8.0, 45.0)
                candidate = home + np.array([radius * np.cos(a), radius * np.sin(a),
                                              np.random.uniform(6.0, 20.0)], dtype=np.float32)
                if candidate[2] > self.map.z_limit - SPAWN_CEILING_MARGIN:
                    continue
                if self.map.out_of_bounds_many(candidate[None])[0] or self.map.collides_many(candidate[None])[0]:
                    continue
                if self.map.clearance_many(candidate[None])[0] < SPAWN_CLEARANCE:
                    continue
                if others and np.min(np.linalg.norm(self.pos[others] - candidate, axis=1)) <= 2.0 * self.safe_distance:
                    continue
                # Never spawn through a roof / obstacle along the short launch corridor.
                launch = home[None, :] + np.linspace(0.25, 1.0, 6)[:, None] * (candidate - home)[None, :]
                if self.map.collides_many(launch).any() or self.map.out_of_bounds_many(launch).any():
                    continue
                selected = (int(sid), home, candidate)
                break
            if selected is not None:
                break
        if selected is None:
            raise RuntimeError("No collision-free station-local launch corridor; resample crop or reduce drone density")
        sid, home, start = selected
        goal = self.map.sample_goal(start, self.goal_min, self.goal_max, home=home,
                                    mission_min=self.mission_min, mission_max=self.mission_max)
        if others and np.random.rand() < CROSSING_PROB:
            best_goal, best_gap = goal, self._route_conflict(start, goal, others)
            for _ in range(CROSSING_TRIES):
                if best_gap <= CROSSING_DIST:
                    break
                g = self.map.sample_goal(start, self.goal_min, self.goal_max, home=home,
                                         mission_min=self.mission_min, mission_max=self.mission_max)
                gap = self._route_conflict(start, g, others)
                if gap < best_gap:
                    best_goal, best_gap = g, gap
            goal = best_goal
        self.pos[i] = start
        self.vel[i] = 0.0
        self.goal[i] = goal
        self.home[i] = home
        self.delivery_goal[i] = goal
        self.station_id[i] = sid
        self.mission_phase[i] = 0
        self.pad_queued[i] = False
        self.pad_hold_slot[i] = -1
        self.pad_hold_pos[i] = 0.0
        self.pad_queue_since[i] = -1
        if EGO_FRAME:
            self.yaw[i] = np.arctan2(goal[1] - start[1], goal[0] - start[0])
        self.agent_steps[i] = 0
        self.prev_dist[i] = float(np.linalg.norm(goal - start))
        self.leg_out[i] = float(np.linalg.norm(goal - start))
        self.leg_back[i] = float(np.linalg.norm(home - goal))
        self.active[i] = True
        self._init_episode_realism(i)

    # ---------- realism: estimates, wind, dynamics ----------
    def set_realism_scale(self, scale: float) -> None:
        """0 = ideal sensing / wind / delay, 1 = full realism. Lag, tilt limits, drag and the air-speed limit stay on."""
        self.real_scale = float(np.clip(scale, 0.0, 1.0))

    def reseed_noise(self, seed: int) -> None:
        """The same seed gives the same per-step noise and gust sequence (used for paired benchmark comparisons)."""
        self.noise_rng = np.random.RandomState(int(seed))
        self.sensor_rng = np.random.RandomState(int(seed) + 1)

    def est_pos(self, terminal: bool = False) -> np.ndarray:
        """Position estimate (N, 3). terminal=True: the error shrinks close to the goal (visual marker localisation)."""
        if not self.realism.enabled:
            return self.pos
        err = self.pos_err * self.real_scale
        if terminal and self.realism.terminal_range > 0.0:
            d = np.linalg.norm(self.goal - self.pos, axis=1)
            err = err * np.clip(d / self.realism.terminal_range, 0.1, 1.0)[:, None]
        return (self.pos + err).astype(np.float32)

    def est_vel(self) -> np.ndarray:
        if not self.realism.enabled:
            return self.vel
        return (self.vel + self.vel_err * self.real_scale).astype(np.float32)

    def est_wind(self) -> np.ndarray:
        if not self.realism.enabled:
            return np.zeros((self.num_drones, 3), dtype=np.float32)
        return (self._wind_vector() + self.wind_err * self.real_scale).astype(np.float32)

    def _ah_max(self) -> float:
        return G_ACC * math.tan(math.radians(self.realism.tilt_max_deg))

    def _cmd_to_acc(self, u: np.ndarray) -> np.ndarray:
        return command_to_acceleration(self, u)

    def acc_to_action(self, a: np.ndarray) -> np.ndarray:
        """Inverse of the command mapping: a desired world-frame acceleration (N, 3) becomes a normalised world-frame action."""
        a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
        if not self.realism.enabled:
            return np.clip(a / MAX_ACC, -1.0, 1.0).astype(np.float32)
        R = self.realism
        ah_max = self._ah_max()
        ah = a[:, :2]
        n = np.linalg.norm(ah, axis=1, keepdims=True)
        ah = np.where(n > ah_max, ah * (ah_max / np.maximum(n, 1e-8)), ah) / ah_max
        az = np.where(a[:, 2:3] >= 0.0, a[:, 2:3] / R.acc_up, a[:, 2:3] / R.acc_down)
        return np.clip(np.concatenate([ah, az], axis=1), -1.0, 1.0).astype(np.float32)

    def drag_accel(self, v_rel: np.ndarray) -> np.ndarray:
        return drag_acceleration(self, v_rel)

    def _canyon_factor(self, pos: np.ndarray) -> np.ndarray:
        """0 = open sky (roof, above the skyline) ... 1 = deep canyon: mean elevation angle of the skyline / (45 deg)."""
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        x = pos[:, 0, None, None] + np.cos(_CAN_AZ)[None, :, None] * _CAN_DIST[None, None, :]
        y = pos[:, 1, None, None] + np.sin(_CAN_AZ)[None, :, None] * _CAN_DIST[None, None, :]
        h, _ = self.map.height_at(x, y)
        elev = np.arctan2(h - pos[:, 2, None, None], _CAN_DIST[None, None, :])
        el = np.maximum(elev.max(axis=2), 0.0)
        return np.clip(el.mean(axis=1) / (0.25 * math.pi), 0.0, 1.0).astype(np.float32)

    def _sample_wind(self) -> None:
        """Mean wind of the crop (horizontal); strength uniform in [0, wind_max]. Applied with real_scale."""
        if not self.realism.enabled:
            self.wind_mean = np.zeros(3, dtype=np.float32)
            return
        u = np.random.uniform(0.0, self.realism.wind_max)
        a = np.random.uniform(0.0, 2.0 * math.pi)
        self.wind_mean = np.array([u * math.cos(a), u * math.sin(a), 0.0], dtype=np.float32)

    def _wind_vector(self) -> np.ndarray:
        """Wind at every drone (N, 3): mean + turbulence, weaker close to the ground, times real_scale."""
        N = self.num_drones
        if not self.realism.enabled:
            return np.zeros((N, 3), dtype=np.float32)
        w = self.wind_mean[None, :] + self.gust
        if self.realism.shelter:
            h, _ = self.map.height_at(self.pos[:, 0], self.pos[:, 1])
            agl = self.pos[:, 2] - h
            w = w * (0.5 + 0.5 * np.clip(agl / 40.0, 0.0, 1.0))[:, None]
        return (w * self.real_scale).astype(np.float32)

    def _init_episode_realism(self, i: int) -> None:
        """Per-episode random parameters of drone i (called from _respawn after its position was set)."""
        R = self.realism
        self.acc[i] = 0.0
        self.prev_cmd[i] = 0.0
        self.vel_err[i] = 0.0
        self.wind_err[i] = 0.0
        self.bc_len[i] = 0
        self.rx_valid[i, :] = False
        self.rx_valid[:, i] = False
        if not R.enabled:
            self.pos_err[i] = 0.0
            return
        self.sigma[i] = np.random.uniform(R.pos_sigma_min, R.pos_sigma_max)
        self.err_noise[i] = self.sigma[i] * np.random.randn(3) * np.array([1.0, 1.0, R.vert_sigma_factor])
        u = np.random.randn(3)
        u[2] *= 0.3                                      # multipath bias is mostly horizontal
        self.bias_dir[i] = u / max(float(np.linalg.norm(u)), 1e-6)
        self.bias_scale[i] = np.random.uniform(0.5, 1.0)
        self.canyon[i] = float(self._canyon_factor(self.pos[i:i + 1])[0])
        self.err_bias[i] = self.canyon[i] * R.bias_max * self.bias_scale[i] * self.bias_dir[i]
        self.pos_err[i] = self.err_bias[i] + self.err_noise[i]
        self.delay_s[i] = np.random.uniform(R.delay_min, R.delay_max)
        self.tau[i] = np.random.uniform(R.tau_min, R.tau_max)
        sig = R.turb_base + R.turb_frac * float(np.linalg.norm(self.wind_mean))
        self.gust[i] = sig * np.random.randn(3) * np.array([1.0, 1.0, 0.5])
        self.bc_lat[i] = np.random.randint(R.bcast_lat_min, R.bcast_lat_max + 1)

    def _realistic_step(self, cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return realistic_step(self, cmd)

    def _update_sensing(self) -> None:
        return update_sensing(self)

    def _update_broadcast(self, pos_est: np.ndarray, vel_est: np.ndarray) -> None:
        return update_broadcast(self, pos_est, vel_est)

    def _respawn_retry(self, i: int) -> None:
        """_respawn with a few random re-draws; raises CropFailure when this crop cannot host the drone."""
        last: Exception | None = None
        for _ in range(RESPAWN_RETRIES):
            try:
                self._respawn(i)
                return
            except RuntimeError as exc:
                last = exc
        raise CropFailure(str(last))

    def _reset_crop_and_respawn(self) -> None:
        """New crop + all drones placed; a crop that fails is dropped and another one is sampled."""
        last: Exception | None = None
        for _ in range(STATION_CROP_ATTEMPTS):
            self._new_crop()
            self.active[:] = False
            try:
                for i in range(self.num_drones):
                    self._respawn_retry(i)
                self._reset_hazards()
                if self.num_drones > 1 and self.departure_crossing_prob > 0:
                    if np.random.rand() < self.departure_crossing_prob:
                        self._sample_departure_crossing()
                return
            except CropFailure as exc:
                last = exc
        raise RuntimeError(f"Could not place {self.num_drones} drones on any of {STATION_CROP_ATTEMPTS} crops: {last}")

    def _departure_distances(self) -> np.ndarray:
        """Distance flown after each step by a drone accelerating from rest at the full command."""
        steps = round(DEPARTURE_CROSSING_SECONDS / DT)
        speed = 0.0
        distances = np.zeros(steps + 1)
        for step in range(1, steps + 1):
            speed = min(self.vmax, speed + (MAX_ACC - DRAG * speed) * DT)
            distances[step] = distances[step - 1] + speed * DT
        return distances

    def _route_is_clear(self, route: np.ndarray) -> bool:
        length = np.linalg.norm(route[-1] - route[0])
        points = np.linspace(route[0], route[-1], max(1, math.ceil(length / 0.5)) + 1)
        return not (self.map.out_of_bounds_many(points).any() or self.map.collides_many(points).any())

    def _rank_departure_pairs(self, tracks: list[np.ndarray], clear_tracks: list[bool],
                              distances: np.ndarray) -> list[tuple[float, int, int]]:
        """Same-station pairs that do not conflict yet, as (error, fixed, varied) tuples.

        The error measures how closely the varied drone's start lies on the sphere the fixed drone's
        track reaches at the same flight distance; a small error makes a crossing easy to create by
        redrawing the varied drone's goal.
        """
        horizon = slice(round(1 / DT), -1)
        ranks = []
        for a, b in itertools.combinations(range(self.num_drones), 2):
            if self.station_id[a] != self.station_id[b] or not (clear_tracks[a] or clear_tracks[b]):
                continue
            if clear_tracks[a] and clear_tracks[b] and _closest_approach(tracks[a], tracks[b])[0] < WELL_CLEAR_DISTANCE:
                continue
            candidates = []
            for fixed, varied in ((a, b), (b, a)):
                if clear_tracks[fixed]:
                    radius = np.linalg.norm(tracks[fixed][horizon] - self.pos[varied], axis=1)
                    candidates.append((np.min(np.abs(radius - distances[horizon])), fixed, varied))
            ranks.append(min(candidates))
        return ranks

    def _sample_departure_crossing(self) -> bool:
        """Try one goal change on a crop with simultaneous departures."""
        distances = self._departure_distances()
        tracks = [_departure_track(start, goal, distances) for start, goal in zip(self.pos, self.goal)]
        clear_tracks = [self._route_is_clear(route) for route in tracks]
        selected = sorted(self._rank_departure_pairs(tracks, clear_tracks, distances))[:DEPARTURE_CROSSING_PAIR_LIMIT]
        for _, fixed, varied in itertools.islice(itertools.cycle(selected), CROSSING_TRIES):
            start, home = self.pos[varied], self.home[varied]
            try:
                goal = self.map.sample_goal(start, self.goal_min, self.goal_max, home=home,
                                            mission_min=self.mission_min, mission_max=self.mission_max)
            except RuntimeError:
                continue
            route = _departure_track(start, goal, distances)
            gap, seconds = _closest_approach(tracks[fixed], route)
            if gap < WELL_CLEAR_DISTANCE and 1 <= seconds < DEPARTURE_CROSSING_SECONDS and self._route_is_clear(route):
                self.goal[varied] = self.delivery_goal[varied] = goal
                direction = goal - start
                self.prev_dist[varied] = self.leg_out[varied] = np.linalg.norm(direction)
                self.leg_back[varied] = np.linalg.norm(goal - home)
                if EGO_FRAME:
                    self.yaw[varied] = np.arctan2(direction[1], direction[0])
                return True
        return False

    def _reset_hazards(self) -> None:
        return reset_hazards(self)

    def _bird_waypoint(self, h: int, detour: bool = False) -> np.ndarray:
        """Choose a roof approach, open feeding area, or shared flock waypoint."""
        pos = self.hazard_pos[h]
        m = self.map
        low, high = BIRD_MIN_ALTITUDE, self.ceiling - BIRD_CEILING_MARGIN
        xmin, xmax, ymin, ymax = m.bounds[:4]
        kind = self.bird_waypoint_kind[h]
        # A blocked approach gets a short reachable detour instead.
        for _ in range(20):
            if detour:
                candidate = pos + np.random.uniform([-16.0, -16.0, -4.0], [16.0, 16.0, 10.0])
                candidate[2] = np.clip(candidate[2], low, high)
            elif kind == 0:
                building = np.random.randint(len(m.buildings))
                xy = m.bcent[building]
                height = m.buildings[building]["height"] + np.random.uniform(7.0, 15.0)
                candidate = np.array([*xy, max(low, height)])
            elif kind == 1:
                candidate = np.array([
                    np.clip(pos[0] + np.random.uniform(-80.0, 80.0), xmin, xmax),
                    np.clip(pos[1] + np.random.uniform(-80.0, 80.0), ymin, ymax),
                    np.random.uniform(low, min(high, 24.0)),
                ])
                ground, _ = m.height_at(candidate[:1], candidate[1:2])
                if ground[0] > 0:
                    continue
            else:
                candidate = self.bird_flock_waypoint + np.random.uniform([-9, -9, -3], [9, 9, 3])
                candidate[2] = np.clip(candidate[2], low, high)
            if not low <= candidate[2] <= high or not 5.0 <= np.linalg.norm(candidate - pos) <= 140.0:
                continue
            if not segment_is_free(m, pos, candidate):
                continue
            return candidate.astype(np.float32)
        if not detour:
            return self._bird_waypoint(h, detour=True)
        return pos.copy()

    def hazard_counts_for_stage(self, stage: int | None = None) -> tuple[int, int]:
        """Return configured bird and pedestrian targets for the stage."""
        if self.hazard_mode == "off":
            return 0, 0
        return hazard_counts_for_fleet(self.num_drones, self.hazard_stage if stage is None else stage,
                                       pedestrian_hazards=self.pedestrian_hazards)

    def _road_interval(self, seg_idx: int) -> tuple[float, float] | None:
        seg = self.map.road_seg[seg_idx]
        lo_x, hi_x, lo_y, hi_y = self.map.bounds[:4]
        t_lo, t_hi = 0.0, 1.0
        for start, delta, lower, upper in ((seg[0], seg[2] - seg[0], lo_x, hi_x),
                                           (seg[1], seg[3] - seg[1], lo_y, hi_y)):
            if abs(delta) < 1e-9:
                if not lower <= start <= upper:
                    return None
                continue
            a, b = (lower - start) / delta, (upper - start) / delta
            t_lo, t_hi = max(t_lo, min(a, b)), min(t_hi, max(a, b))
        return (t_lo, t_hi) if t_hi - t_lo > 1e-4 else None

    def _road_point(self, seg_idx: int, t: float) -> np.ndarray:
        seg = self.map.road_seg[seg_idx]
        return np.array([seg[0] + t * (seg[2] - seg[0]),
                         seg[1] + t * (seg[3] - seg[1]), 1.5], dtype=np.float32)

    def _sample_pedestrian_route(self) -> tuple[np.ndarray, int, int, np.ndarray] | None:
        roads = self.map.road_seg
        if not len(roads):
            return None
        for _ in range(80):
            idx = int(np.random.randint(len(roads)))
            interval = self._road_interval(idx)
            if interval is None:
                continue
            low, high = interval
            direction = 1 if np.random.rand() < 0.5 else -1
            start_t = np.random.uniform(low, high)
            p = self._road_point(idx, start_t)
            target_t = high if direction > 0 else low
            goal = self._road_point(idx, target_t)
            if self.map.collides_many(np.stack([p, goal])) .any():
                continue
            if np.linalg.norm(goal[:2] - p[:2]) < 4.0:
                continue
            return p, idx, direction, goal
        return None

    def _advance_pedestrian_route(self, h: int) -> None:
        return advance_pedestrian_route(self, h)

    def _hazard_observations(self) -> np.ndarray:
        """Build per-hazard waypoint, velocity, and local-clearance features."""
        obs = np.zeros((self.max_hazards, 8), dtype=np.float32)
        active = np.flatnonzero(self.hazard_active)
        if active.size == 0:
            return obs
        positions = self.hazard_pos[active]
        directions = self.hazard_goal[active] - positions
        birds = self.hazard_kind[active] == 0
        directions[~birds, 2] = 0.0
        lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        obs[active, :3] = directions / np.maximum(lengths, 1e-6)
        obs[active, 3:6] = self.hazard_vel[active] / np.where(birds, BIRD_OBS_SPEED_SCALE, PEDESTRIAN_OBS_SPEED_SCALE)[:, None]
        obs[active, 6] = np.clip(self.map.clearance_many(positions) / CLEARANCE_RADIUS, 0.0, 1.0)
        obs[active, 7] = 1.0
        return obs

    def _bird_avoidance(self, h: int, uav_positions: np.ndarray, uav_velocities: np.ndarray) -> np.ndarray:
        """React to a visible UAV from relative motion alone, after a per-encounter delay."""
        pos, vel = self.hazard_pos[h], self.hazard_vel[h]
        rel = uav_positions - pos
        rel_vel = uav_velocities - vel
        distances = np.linalg.norm(rel, axis=1)
        closing_time = -(rel * rel_vel).sum(axis=1) / np.maximum((rel_vel ** 2).sum(axis=1), 1e-6)
        closest = rel + np.clip(closing_time, 0.0, 2.0)[:, None] * rel_vel
        predicted = np.linalg.norm(closest, axis=1)
        yaw = float(self.bird_heading[h])
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        in_view = rel[:, :2] @ forward >= -0.5 * np.linalg.norm(rel[:, :2], axis=1)
        candidates = np.flatnonzero(self.active & in_view & (distances <= BIRD_NOTICE_RANGE)
                                    & ((distances < WELL_CLEAR_DISTANCE)
                                       | ((closing_time > 0) & (predicted < WELL_CLEAR_DISTANCE))))
        for j in candidates[np.argsort(predicted[candidates])]:
            d = float(distances[j])
            if d > 1e-6:
                direction = rel[j][None, None] / d
                hit = self.map.cast_rays(pos[None], direction, max_range=BIRD_NOTICE_RANGE)[0, 0]
                if hit + 0.5 < d:
                    continue
            if self.bird_threat[h] != j:
                self.bird_threat[h] = j
                self.bird_reaction_left[h] = (np.random.uniform(0.4, 1.0)
                                              if np.random.rand() < BIRD_NOTICE_PROBABILITY else np.inf)
                return np.zeros(3)
            self.bird_reaction_left[h] = max(0.0, float(self.bird_reaction_left[h]) - DT)
            if self.bird_reaction_left[h] > 1e-6:
                return np.zeros(3)
            away = -closest[j].astype(np.float64)
            if np.linalg.norm(away[:2]) < 0.5:
                away[:2] = self.bird_turn_side[h] * np.array([-forward[1], forward[0]])
            return 3.5 * away / max(float(np.linalg.norm(away)), 1e-6)
        self.bird_threat[h] = -1
        self.bird_reaction_left[h] = 0.0
        return np.zeros(3)

    def _step_bird(self, h: int, action: np.ndarray | None, uav_positions: np.ndarray,
                   uav_velocities: np.ndarray) -> float:
        return step_bird(self, h, action, uav_positions, uav_velocities)

    def _step_hazards(self, actions: np.ndarray | None = None, uav_positions: np.ndarray | None = None,
                      uav_velocities: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return step_hazards(self, actions, uav_positions, uav_velocities)

    # ---------- gym API ----------
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.steps = 0
        self._reset_crop_and_respawn()
        return self._get_obs(), {}

    def _schedule_landings(self, home_dist: np.ndarray,
                           collided: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return schedule_landings(self, home_dist, collided)

    def step(self, actions: np.ndarray, style: np.ndarray | None = None,
             hazard_actions: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """
        actions (N, 3): acceleration commands in the goal-aligned frame (EGO_FRAME) or the world frame.
        style: optional (N, 3) array (urgency, risk aversion, preferred speed fraction); None = neutral (master).
        """
        N = self.num_drones
        actions = np.clip(np.asarray(actions, dtype=np.float32).reshape(N, ACTION_DIM), -1.0, 1.0)
        actions_world = self.local_to_world(actions)         # uses the frame of the observation the policy acted on
        if style is None:
            urg = np.ones(N, dtype=np.float32)
            risk = np.ones(N, dtype=np.float32)
            spd = np.ones(N, dtype=np.float32)
        else:
            sty = np.asarray(style, dtype=np.float32).reshape(N, 3)
            urg, risk, spd = sty[:, 0], sty[:, 1], sty[:, 2]
        self.steps += 1
        self.crop_steps += 1
        self.agent_steps += self.active if self.fixed_missions else 1

        old_pos = self.pos.copy()
        old_vel = self.vel
        if self.realism.enabled:
            pos, vel = self._realistic_step(actions_world)
        else:
            pos, vel = point_mass_step(self.pos, self.vel, actions_world)
        if self.fixed_missions:
            pos[~self.active] = old_pos[~self.active]
            vel[~self.active] = 0.0
        self.pos, self.vel = pos.astype(np.float32), vel.astype(np.float32)
        self.prev_cmd = actions_world.astype(np.float32).copy()
        self._update_sensing()
        old_hazard_pos, new_hazard_pos, hazard_rewards = self._step_hazards(hazard_actions, old_pos, old_vel)

        # building / boundary collisions, checked along the move (no tunnelling at 1.2 m per step)
        m = self.map
        xmin_, xmax_, ymin_, ymax_, zmin_, _ = m.bounds
        lateral = ((self.pos[:, 0] < xmin_) | (self.pos[:, 0] > xmax_)
                   | (self.pos[:, 1] < ymin_) | (self.pos[:, 1] > ymax_))
        ground = self.pos[:, 2] < zmin_
        ceil_hit = self.pos[:, 2] > self.ceiling
        oob = lateral | ground | ceil_hit
        frac = np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32)[:, None, None]
        seg = old_pos[None] + frac * (self.pos - old_pos)[None]
        seg_points = seg.reshape(-1, 3).astype(np.float64)
        small_hit = m.small_collides_many(seg_points).reshape(4, N).any(axis=0)
        seg_hit = m._raster_collides_many(seg_points).reshape(4, N).any(axis=0) | small_hit
        if self.fixed_missions:
            oob &= self.active
            lateral &= self.active
            ground &= self.active
            ceil_hit &= self.active
            seg_hit &= self.active
            small_hit &= self.active
        small_obstacle_collision = small_hit & ~oob
        building_hit = oob | seg_hit
        hazard_dist = np.full((N, len(self.hazard_active)), np.inf, dtype=np.float32)
        live = np.flatnonzero(self.hazard_active)
        if live.size:
            hazard_dist[:, live] = swept_distances_to_actors(old_pos, self.pos,
                                                             old_hazard_pos[live], new_hazard_pos[live])
        if self.fixed_missions:
            hazard_dist[~self.active] = np.inf
        hazard_collision = hazard_dist < DRONE_COLLISION_DISTANCE
        hazard_near = (hazard_dist >= DRONE_COLLISION_DISTANCE) & (hazard_dist < WELL_CLEAR_DISTANCE)
        hazard_near_pen = (np.clip((WELL_CLEAR_DISTANCE - hazard_dist) / WELL_CLEAR_DISTANCE, 0.0, 1.0)
                           * hazard_near).sum(axis=1)
        hazard_hit = hazard_collision.any(axis=1)
        min_hazard_sep = hazard_dist.min(axis=1, initial=np.inf)
        hazard_done = np.any(hazard_collision, axis=0)
        bird_slots = self.hazard_kind == 0
        pedestrian_slots = ~bird_slots
        hazard_rewards[hazard_done] -= 1.0
        self.hazard_active[hazard_done] = False

        # Time-synchronized closest approach along both motions, not just endpoint distance.
        # A collision (<2 m) terminates both agents. Non-collision well-clear
        # violations (2..6 m) incur a separate graded penalty and are logged.
        D = swept_pair_distances(old_pos, self.pos)
        if self.fixed_missions:
            D[~self.active, :] = np.inf
            D[:, ~self.active] = np.inf
        pair_collision = D < DRONE_COLLISION_DISTANCE
        pair_near_miss = (D >= DRONE_COLLISION_DISTANCE) & (D < WELL_CLEAR_DISTANCE)
        pair_well_clear = D < WELL_CLEAR_DISTANCE
        drone_hit = pair_collision.any(axis=1)
        near_miss = pair_near_miss.any(axis=1)
        well_clear_violation = pair_well_clear.any(axis=1)
        proximity = np.clip((self.safe_distance - D) / self.safe_distance, 0.0, 1.0).sum(axis=1)
        # A distinct penalty encourages agents to maintain well-clear separation
        # even when they remain outside the existing 4 m soft safety zone.
        well_clear_pen = (np.clip((WELL_CLEAR_DISTANCE - D) / WELL_CLEAR_DISTANCE, 0.0, 1.0)
                          * pair_near_miss).sum(axis=1)
        min_pair = float(np.mean(np.minimum(D.min(axis=1), 100.0))) if N > 1 else 100.0
        n_collision_pairs = int(np.count_nonzero(np.triu(pair_collision, 1)))
        n_near_miss_pairs = int(np.count_nonzero(np.triu(pair_near_miss, 1)))
        n_well_clear_pairs = int(np.count_nonzero(np.triu(pair_well_clear, 1)))

        clearance = m.clearance_many(self.pos)
        clearance_pen = np.clip((CLEARANCE_SAFE - clearance) / CLEARANCE_SAFE, 0.0, 1.0)

        home_dist = np.linalg.norm(self.home - self.pos, axis=1)
        near_home = home_dist < PAD_ZONE_RADIUS
        near_pad_pairs = (int(np.count_nonzero(np.triu(pair_collision & (near_home[:, None] | near_home[None, :]), 1)))
                          if n_collision_pairs else 0)
        # Assign the next landing appointment once the service cooldown expires.
        # Only one queued drone owns the approach at a time.
        for sid in range(NUM_STATIONS):
            if self.pad_approach_owner[sid] >= 0 or self.steps < self.pad_busy_until[sid]:
                continue
            queued = np.flatnonzero(self.pad_queued & (self.station_id == sid))
            if queued.size:
                winner = int(queued[np.argmin(self.pad_queue_since[queued])])
                self.pad_approach_owner[sid] = winner
                self.pad_queued[winner] = False
                self.pad_queue_since[winner] = -1
                self.pad_hold_slot[winner] = -1
                self.goal[winner] = self.home[winner]
                self.prev_dist[winner] = home_dist[winner]

        dist = np.linalg.norm(self.goal - self.pos, axis=1)
        collided = building_hit | drone_hit | hazard_hit
        # Record position and mission phase before respawn for collision metrics.
        col_near_pad = int((drone_hit & near_home).sum())
        col_return = int((drone_hit & (self.mission_phase == 1)).sum())
        delivery_reached = (self.mission_phase == 0) & (dist < GOAL_RADIUS) & ~collided
        if self.fixed_missions:
            delivery_reached &= self.active
        reached, newly_queued = self._schedule_landings(home_dist, collided)

        dist = np.linalg.norm(self.goal - self.pos, axis=1)
        self.prev_dist[newly_queued] = dist[newly_queued]

        # fraction of the full mission completed (outbound = first half, return = second half); 1 for a landing
        prog = np.where(self.mission_phase == 0,
                        0.5 * np.clip(1.0 - dist / np.maximum(self.leg_out, 1.0), 0.0, 1.0),
                        0.5 + 0.5 * np.clip(1.0 - dist / np.maximum(self.leg_back, 1.0), 0.0, 1.0))
        prog = np.where(reached, 1.0, prog).astype(np.float32)
        ceil_pen = np.clip((self.pos[:, 2] - (self.ceiling - CEILING_SOFT_ZONE)) / CEILING_SOFT_ZONE, 0.0, 1.0)
        climb = np.maximum(self.pos[:, 2] - old_pos[:, 2], 0.0)
        speed = np.linalg.norm(self.vel, axis=1)
        if self.realism.enabled:
            wind_now = self._wind_vector()
            air = np.linalg.norm(self.vel - wind_now, axis=1)               # Limit airspeed relative to the wind.
            stat_pos_err = float(np.mean(np.linalg.norm(self.pos_err * self.real_scale, axis=1)))
            stat_canyon = float(np.mean(self.canyon))
            stat_wind = float(np.mean(np.linalg.norm(wind_now, axis=1)))
        else:
            air, stat_pos_err, stat_canyon, stat_wind = speed, 0.0, 0.0, 0.0
        speed_pen = np.maximum(air - spd * self.vmax, 0.0) / self.vmax

        terms = {                                   # kept separately so they can be logged
            "progress": PROGRESS_COEF * (self.prev_dist - dist),
            "step_cost": -STEP_COST * urg,
            "proximity": -PROXIMITY_COEF * risk * proximity,
            "well_clear": -WELL_CLEAR_COEF * risk * well_clear_pen,
            "clearance": -CLEARANCE_COEF * risk * clearance_pen,
            "ceiling": -CEILING_COEF * ceil_pen,
            "climb": -CLIMB_COEF * climb,
            "speed_limit": -SPEED_PEN_COEF * speed_pen,
            "collision": -COLLISION_PENALTY * risk * collided,
            "hazard_near_miss": -WELL_CLEAR_COEF * risk * hazard_near_pen,
            "delivery": DELIVERY_BONUS * delivery_reached,
            "goal": GOAL_BONUS * reached,
        }
        reward = np.sum(list(terms.values()), axis=0).astype(np.float32)

        terminated = collided | reached
        truncated = (self.agent_steps >= self.max_episode_steps) & ~terminated
        if self.fixed_missions:
            truncated &= self.active
        new_crop = not self.fixed_missions and self.crop_steps >= self.crop_life_cur
        if new_crop:
            truncated = ~terminated          # A crop switch truncates every active mission.

        final_pos = self.pos.copy()
        done = terminated | truncated
        self.prev_dist = dist.astype(np.float32)
        switched = delivery_reached & ~done
        if switched.any():
            # Preserve the outbound bearing if the new goal is directly below the UAV.
            self._update_yaw()
            self.mission_phase[switched] = 1
            self.goal[switched] = self.home[switched]
            self.prev_dist[switched] = np.linalg.norm(self.goal[switched] - self.pos[switched], axis=1)
        if self.fixed_missions and done.any():
            self.active[done] = False
            self.pad_queued[done] = False
            self.pad_queue_since[done] = -1
            self.pad_hold_slot[done] = -1
            self.pad_approach_owner[np.isin(self.pad_approach_owner, np.flatnonzero(done))] = -1
        # Finished missions still need their observations from before respawn.
        obs_final = self._get_obs(clearance)

        if self.fixed_missions:
            obs = obs_final
        elif new_crop:
            self._reset_crop_and_respawn()
            obs = self._get_obs()
        elif done.any():
            self.active[done] = False               # finished drones are invisible to the spawn checks until re-placed
            try:
                for i in np.flatnonzero(done):
                    self._respawn_retry(int(i))
            except CropFailure:                     # If a respawn fails, switch crops and truncate active missions.
                new_crop = True
                truncated = ~terminated
                self._reset_crop_and_respawn()
            obs = self._get_obs()
        else:
            obs = obs_final

        info = {
            "final_obs": obs_final,
            "final_pos": final_pos,
            "reached": reached,
            "progress_frac": prog,
            "delivery_reached": delivery_reached,
            "mission_phase": self.mission_phase.copy(),
            "pad_busy": (self.pad_busy_until > self.steps).copy(),
            "pad_service_cooldown": np.maximum(self.pad_busy_until - self.steps, 0).copy(),
            "n_pad_queued_drones": int(self.pad_queued.sum()),
            "n_pad_approach_owners": int(np.count_nonzero(self.pad_approach_owner >= 0)),
            "collided": collided,
            "building_hit": building_hit,       # building or boundary
            "building_collision": seg_hit & ~oob,  # any static obstacle hit, including small obstacles and wires
            "small_obstacle_collision": small_obstacle_collision,
            "boundary_hit": oob,
            "drone_hit": drone_hit,
            "hazard_hit": hazard_hit,
            "swept_hazard_distances": hazard_dist,
            "min_hazard_separation": min_hazard_sep,
            "bird_hit": hazard_collision[:, bird_slots].any(axis=1),
            "pedestrian_hit": hazard_collision[:, pedestrian_slots].any(axis=1),
            "hazard_rewards": hazard_rewards,
            "hazard_done": hazard_done | np.full(len(hazard_done), bool(new_crop)),
            "hazard_near_miss": hazard_near.any(axis=1),
            "bird_near_miss": hazard_near[:, bird_slots].any(axis=1),
            "pedestrian_near_miss": hazard_near[:, pedestrian_slots].any(axis=1),
            "n_hazard_collisions": int(hazard_hit.sum()),
            "n_hazard_near_misses": int(hazard_near.sum()),
            "n_bird_collisions": int(hazard_collision[:, bird_slots].any(axis=1).sum()),
            "n_pedestrian_collisions": int(hazard_collision[:, pedestrian_slots].any(axis=1).sum()),
            "n_bird_near_misses": int(hazard_near[:, bird_slots].sum()),
            "n_pedestrian_near_misses": int(hazard_near[:, pedestrian_slots].sum()),
            "n_active_birds": int(np.count_nonzero(self.hazard_active & (self.hazard_kind == 0))),
            "n_active_pedestrians": int(np.count_nonzero(self.hazard_active & (self.hazard_kind == 1))),
            "drone_near_miss": near_miss,
            "well_clear_violation": well_clear_violation,
            "swept_min_pair_distance": min_pair,
            "n_drone_collision_pairs": n_collision_pairs,
            "n_drone_collision_pairs_near_pad": near_pad_pairs,
            "n_drone_near_miss_pairs": n_near_miss_pairs,
            "n_well_clear_pairs": n_well_clear_pairs,
            "mean_distance_to_goal": float(np.mean(dist)),
            "mean_speed": float(np.mean(np.linalg.norm(self.vel, axis=1))),
            "mean_pos_err": stat_pos_err,
            "mean_canyon": stat_canyon,
            "mean_wind": stat_wind,
            "mean_clearance": float(np.mean(clearance)),
            "mean_action_abs": float(np.mean(np.abs(actions))),
            "reward_terms": {k: float(np.mean(v)) for k, v in terms.items()},
            "n_building_collisions": int((seg_hit & ~oob).sum()),
            "n_small_obstacle_collisions": int(small_obstacle_collision.sum()),
            "n_boundary_exits": int(oob.sum()),
            "n_lateral_exits": int(lateral.sum()),
            "n_ground_hits": int(ground.sum()),
            "n_ceiling_hits": int(ceil_hit.sum()),
            "n_drone_collisions": int(drone_hit.sum()),
            "n_drone_collisions_near_pad": col_near_pad,
            "n_drone_collisions_return": col_return,
            "ceiling_hit": ceil_hit,
            "crop_switched": bool(new_crop),        # all running episodes were cut by a map change
            "mean_altitude": float(np.mean(self.pos[:, 2])),
            "frac_above_roofs": float(np.mean(self.pos[:, 2] > m.max_height)),
            "mean_agl": float(np.mean(self.pos[:, 2] - m.height_at(self.pos[:, 0], self.pos[:, 1])[0])),
            "mean_ceiling": float(self.ceiling),
            "frac_in_proximity": float(np.mean(proximity > 0.0)),
            "frac_in_well_clear": float(np.mean(well_clear_violation)),
            "frac_in_near_miss": float(np.mean(near_miss)),
            "mean_min_drone_dist": min_pair,
            "crop": m.crop_info(),
            "geojson_path": self.geojson_path,
        }
        return obs, reward, terminated, truncated, info

    # ---------- observation ----------
    def _get_obs(self, clearance: np.ndarray | None = None) -> np.ndarray:
        return build_observations(self, clearance)

    # ---------- rendering ----------
    def render(self) -> None:
        if self.fig is None:
            plt.ion()
            self.fig = plt.figure(figsize=(10, 8))
            self.ax = self.fig.add_subplot(111, projection="3d")
        ax = self.ax
        ax.clear()
        xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, min(zmax, self.map.max_height + 60))
        ax.set_box_aspect([1, 1, 0.4])
        ax.set_title(f"EPO self-play | {Path(self.geojson_path).name} | buildings={len(self.map.buildings)}")
        draw_buildings(ax, self.map)
        ax.scatter(self.pos[:, 0], self.pos[:, 1], self.pos[:, 2], s=40, facecolors="white",
                   edgecolors=_print_color(0), marker="^", label="drones")
        ax.scatter(self.goal[:, 0], self.goal[:, 1], self.goal[:, 2], s=40, color=_print_color(1), marker="x", label="goals")
        active_hazards = np.flatnonzero(self.hazard_active)
        if active_hazards.size:
            birds = self.hazard_kind[active_hazards] == 0
            bird_pos = self.hazard_pos[active_hazards[birds]]
            people_pos = self.hazard_pos[active_hazards[~birds]]
            if len(bird_pos):
                ax.scatter(bird_pos[:, 0], bird_pos[:, 1], bird_pos[:, 2], s=65, color="#d62728",
                           marker="*", label="birds")
            if len(people_pos):
                ax.scatter(people_pos[:, 0], people_pos[:, 1], people_pos[:, 2], s=38, color="#ff7f0e",
                           marker="o", label="pedestrians")
        ax.legend()
        plt.pause(0.001)

    def close(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None

def make_benchmark_env(geojson_paths: list[str], max_episode_steps: int = BENCHMARK_EPISODE_STEPS,
                       **env_kwargs: Any) -> MultiDroneBuildingEnv:
    """Build a fixed-width evaluation crop with a long delivery and return mission."""
    sources = []
    for path in geojson_paths:
        if path == "synthetic":
            if "benchmark:synthetic" not in _SOURCE_CACHE:
                _SOURCE_CACHE["benchmark:synthetic"] = make_synthetic_source(blocks=45)
            sources.append(_SOURCE_CACHE["benchmark:synthetic"])
        else:
            sources.append(get_building_source(path))
    mission_range = BENCHMARK_MISSION_BINS[0][0], BENCHMARK_MISSION_BINS[-1][1]
    return MultiDroneBuildingEnv(
        sources=sources, crop_width=BENCHMARK_CROP_WIDTH, mission_range=mission_range,
        max_episode_steps=max_episode_steps, **env_kwargs,
    )
