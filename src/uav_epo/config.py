"""Simulation defaults, realism settings, and experiment configuration."""


from dataclasses import dataclass
from pathlib import Path
from typing import Any
import logging
import math
import os
import random

import numpy as np
import torch

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None

# ---- environment ----
NUM_DRONES = 12                    # UAVs per crop

# ---- hazard counts (per environment, shared by scripted and PPO) ----
HAZARD_STAGE1_PER_UAV = 0.5         # per type, rounded up when no fixed count is set
HAZARD_STAGE1_BIRDS = 8         # None uses the fleet ratio; set an integer to override
HAZARD_STAGE1_PEDESTRIANS = None    # count when enabled; None uses the fleet ratio
HAZARD_STAGE_MULTIPLIERS = (1, 2, 4)
HAZARD_STAGE_ITERATIONS = 100        # training iterations between stages
MAX_HAZARD_STAGE = len(HAZARD_STAGE_MULTIPLIERS)

# ---- flight dynamics ----
MAX_EPISODE_STEPS = 1200           # per mission; 1200 * DT = 240 s (delivery + return)
DT = 0.2
MAX_SPEED = 6.0                    # m/s
MAX_ACC = 5.0                      # m/s^2 at |action| = 1
DRAG = 0.1
ACTION_DIM = 3                     # 3D acceleration command

GOAL_RADIUS = 5.0
NUM_STATIONS = max(5, 6)                # rooftop pads per crop
PAD_RADIUS = 3.0
PAD_QUEUE_TRIGGER_RADIUS = 32.0     # stage returners before they reach a busy rooftop pad
LANDING_MAX_SPEED = 1.0             # m/s, required for landing at station
PAD_OCCUPANCY_STEPS = 15            # 3-second service cooldown after landing; landed drone despawns
BIRD_CRUISE_SPEED = 6.0
BIRD_BURST_SPEED = 8.0
BIRD_VERTICAL_SPEED = 2.0
BIRD_TURN_RATE = math.radians(55.0)
BIRD_QUICK_TURN_RATE = math.radians(110.0)
BIRD_NOTICE_RANGE = 24.0
BIRD_NOTICE_PROBABILITY = 0.8
BIRD_MIN_ALTITUDE = 12.0            # birds fly above rooftops
BIRD_CEILING_MARGIN = 2.0           # birds stay this far below the altitude ceiling
BIRD_OBS_SPEED_SCALE = 12.0         # normalisation of a bird's velocity in the UAV observation
PEDESTRIAN_OBS_SPEED_SCALE = 2.0
STATION_CROP_ATTEMPTS = 8            # crop attempts to place all rooftop pads
STATION_POINT_ATTEMPTS = 20          # candidate rooftop points per building
STATION_SPAWN_ATTEMPTS = 180         # per station; never fall back to unrelated city position
CPA_HORIZON = 5.0                   # seconds of constant-relative-velocity lookahead
STATION_MIN_SEPARATION = 25.0       # metres between sampled stations
SAFE_DISTANCE = 4.0                # soft penalty zone between drones
DRONE_COLLISION_DISTANCE = 2.0     # hard collision between drones
WELL_CLEAR_DISTANCE = 6.0          # swept separation below this is a well-clear violation
ENCOUNTER_RELEASE_DISTANCE = 1.25 * WELL_CLEAR_DISTANCE   # an encounter re-arms only after the pair separates this far
WELL_CLEAR_COEF = 0.15             # penalty for non-collision well-clear violations
CLEARANCE_SAFE = 5.0               # soft penalty zone around buildings (3D distance)
SPAWN_CLEARANCE = 5.0
SPAWN_CEILING_MARGIN = 3.0

# ---- simulated altitude ceiling ----
CEILING_FIXED = 120.0              # hard ceiling above ground level; also the top of the simulated airspace
CEILING_SOFT_ZONE = 10.0           # soft penalty in the last metres below the ceiling

# ---- map / crop ----
TARGET_CROP_BUILDINGS = 500         # target number of building footprints per crop
MAX_CROP_RADIUS = 800.0            # metres; crops with a larger radius are re-sampled
MAX_CROP_ATTEMPTS = 20
CROP_MARGIN = 20.0                 # metres of free space around the crop
GRID_RES = 2.0                     # height-map resolution, metres
MIN_BUILDING_HEIGHT = 3.0
CROP_LIFETIME_FACTOR = 3           # a crop lives ~3 * MAX_EPISODE_STEPS env steps (randomised +-40 % per crop)
TALL_HEIGHT = 40.0                 # buildings at least this tall count as "tall"
TALL_CROP_PROB = 0.5               # probability that a crop is centred on a tall building (mixes in high-rise areas)
GOAL_ROOF_PROB = 0.5               # goal = roof pad (roof + ROOF_CLEARANCE); otherwise an air hover point
ROOF_CLEARANCE = 1.0
HOVER_ALT_MIN = 10.0               # hover goals (package lowered on a tether): metres above ground
HOVER_ALT_MAX = 30.0
GOAL_SAMPLE_ATTEMPTS = 300

# ---- small static obstacles (map_load.py: poles, lamps, towers; power / communication lines) ----
SMALL_OBS_MAX_RADIUS = 3.0         # footprints with a larger equivalent radius are treated as buildings (height-map prisms)
SMALL_OBS_MARGIN = 0.8             # collision radius = obstacle radius + this (map_load already inflates points to >= 1 m)
SMALL_OBS_TOP_MARGIN = 0.5         # collision up to this far above the top
MAX_SMALL_OBSTACLES = 800          # per crop (random subset if there are more)
MAX_RAY_OBSTACLES = 12             # nearest obstacles / wires considered per drone and ray cast
WIRE_RADIUS = 1.5                  # horizontal collision half-width of a wire
WIRE_BAND = 2.0                    # vertical collision half-thickness around the wire's hanging height
MAX_WIRE_SEGMENTS = 600
WIRE_SENSE_RANGE = 15.0            # wires are thin: the range sensor sees them only from close by ...
WIRE_MISS_PROB = 0.3               # ... and misses a wire on a given ray with this probability (sensor realism)
WIRE_KINDS = ("power_line", "minor_line", "communication_line")
ROAD_KINDS = ("road",)

# ---- self-play: make routes cross ----
CROSSING_PROB = 0.7                # probability that a new goal is chosen so that its route meets another drone's route
CROSSING_TRIES = 20
EPO_DEPARTURE_CROSSING_PROB = 0.20
DEPARTURE_CROSSING_SECONDS = 8.0
DEPARTURE_CROSSING_PAIR_LIMIT = 4
CROSSING_DIST = 12.0               # an encounter counts if the drones come closer than this at the same moment
RESPAWN_RETRIES = 3                # attempts to place one drone before the whole crop is resampled
PAD_ZONE_RADIUS = 30.0             # drone-drone collisions closer than this to the own pad are logged as 'near pad'

# If a map stores heights in feet put its file name here with 0.3048.
MAP_HEIGHT_SCALE: dict[str, float] = {}

# map_load.py writes <slug>_urban.geojson (buildings + small obstacles) and <slug>_lines.geojson (wires, roads) here;
# the lines file is found automatically next to the urban / buildings file.
DEFAULT_GEOJSON_PATHS = [
    "geojson_maps/nyc_urban.geojson",
    "geojson_maps/amsterdam_urban.geojson",
    "geojson_maps/boston_urban.geojson",
    "geojson_maps/chicago_urban.geojson",
    "geojson_maps/las_vegas_urban.geojson",
    "geojson_maps/seattle_urban.geojson"
]

EVAL_GEOJSON_PATHS = [
    "geojson_maps/philadelphia_urban.geojson",
    "geojson_maps/sf_urban.geojson",
    "geojson_maps/berlin_urban.geojson",
]

TEST_GEOJSON_PATHS = [
    "geojson_maps/vancouver_urban.geojson",
    "geojson_maps/helsinki_urban.geojson",
    "geojson_maps/barcelona_urban.geojson",
]

# ---- observation ----
OBS_SCALE = 100.0                  # metres: far goal vector
NEAR_SCALE = 20.0                  # metres: near goal vector (precision close to the goal)
Z_SCALE = CEILING_FIXED            # altitude normalisation
AGL_SCALE = 30.0                   # altitude above the roof / ground below, and gap to the ceiling
LOCAL_OBS_RADIUS = 80.0                # neighbour broadcast range [m]
MAX_LOCAL_DRONES = 6
LOCAL_DRONE_FEATURES = 9           # rel pos (3), rel vel (3), predicted CPA time/distance (2), neighbor phase (1)
CLEARANCE_RADIUS = 10.0
EGO_FRAME = True                   # observations AND actions in the frame whose x axis points horizontally to the goal
# range sensor ("lidar"): rings of rays (elevation in degrees, number of azimuths) + straight up + straight down,
# ray-marched on the height map; ground, ceiling and the map border also stop a ray
RAY_RINGS = ((0.0, 24), (35.0, 8), (-35.0, 8))
RAY_RANGE = 40.0                   # metres
RAY_STEP = 2.0                     # metres, equal to GRID_RES so that no height-map cell can be skipped
N_RAYS = sum(n for _, n in RAY_RINGS) + 2
# Observation blocks: base state, neighbours, range rays, and mission state.
BASE_OBS_DIM = 17                  # goal direction (3), far and near goal vectors (3 + 3), goal distance, velocity (3),
                                   # altitude, height above ground, clearance, gap to the ceiling
OBS_CLEARANCE_INDEX = 15           # clearance entry inside the base block
TAIL_OBS_DIM = 9                   # mission phase, pad free, time left, previous command (3), wind estimate (3)
OBS_DIM = BASE_OBS_DIM + MAX_LOCAL_DRONES * LOCAL_DRONE_FEATURES + N_RAYS + TAIL_OBS_DIM
MAX_LOCAL_HAZARDS = 4
HAZARD_FEATURES = 8  # relative position, relative velocity, type, validity
HAZARD_OBS_DIM = MAX_LOCAL_HAZARDS * HAZARD_FEATURES


def _make_ray_dirs() -> np.ndarray:
    dirs = []
    for elev_deg, n_az in RAY_RINGS:
        el = math.radians(elev_deg)
        for k in range(n_az):
            az = 2.0 * math.pi * k / n_az
            dirs.append([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    dirs.append([0.0, 0.0, 1.0])
    dirs.append([0.0, 0.0, -1.0])
    return np.array(dirs, dtype=np.float64)


RAY_DIRS_LOCAL = _make_ray_dirs()      # (N_RAYS, 3) in the goal-aligned frame; ray 0 points at the goal

_RAY_AZ = np.arctan2(RAY_DIRS_LOCAL[:, 1], RAY_DIRS_LOCAL[:, 0])      # azimuth of every ray in the goal-aligned frame
_RAY_VERT = np.abs(RAY_DIRS_LOCAL[:, 2]) > 0.999                       # straight up / down (altimeter, ceiling): always visible
_CAN_AZ = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)          # canyon factor: skyline sampled on 16 azimuths ...
_CAN_DIST = np.array([10.0, 20.0, 35.0])                               # ... at these horizontal distances [m]
G_ACC = 9.81
REALISM_RAMP_LEVEL = 0.5           # noise / wind reach full strength when the curriculum level reaches this value

# path follower used for the classical baselines
FOLLOW_LOOKAHEAD = 8.0             # pure-pursuit look-ahead [m]
FOLLOW_CRUISE_FRACTION = 0.8       # cruise air speed as a fraction of the air-speed limit (margin for wind)
FOLLOW_KV = 1.2                    # velocity-error gain [1/s]
FOLLOW_BRAKE = 2.0                 # deceleration used for the landing speed profile [m/s^2]
FOLLOW_LAND_SPEED = 0.6            # speed in the last metres of the landing approach [m/s]
REACT_RANGE = 10.0                 # reactive layer: obstacles closer than this push the drone away
REACT_GAIN = 8.0
REACT_OFF_DIST = 12.0              # reactive layer is off this close to the goal (landing / hover)


@dataclass
class Realism:
    """Configuration for sensor noise, latency, flight dynamics, and wind.

    Set ``enabled=False`` to use ideal sensing and dynamics. Values marked as
    assumed are engineering estimates rather than sourced measurements.
    """
    enabled: bool = False
    # --- localisation: Gauss-Markov noise per episode + canyon-dependent bias ---
    pos_sigma_min: float = 1.0         # m, per-episode noise level is drawn from [min, max]
    pos_sigma_max: float = 3.0
    pos_corr_time: float = 5.0         # s (assumed)
    vert_sigma_factor: float = 0.7     # vertical noise relative to horizontal (barometer helps)
    bias_max: float = 10.0             # m, reached in a deep canyon (canyon factor 1)
    bias_corr_time: float = 3.0        # s: how fast the bias follows the canyon factor (assumed)
    vel_sigma: float = 0.3             # m/s white noise on the velocity estimate (assumed)
    terminal_range: float = 25.0       # m: inside this range the goal-relative error shrinks (visual marker); 0 = off (assumed)
    # --- obstacle sensing ---
    sensor_range: float = 30.0         # m
    sensor_hfov_deg: float = 200.0     # horizontal field of view centred on the goal direction; up / down always visible
    ray_noise_std: float = 0.3         # m on every range return
    # --- latency ---
    delay_min: float = 0.1             # s: command delay, drawn per episode (<= DT)
    delay_max: float = 0.2
    # --- neighbours: delayed, noisy, lossy broadcasts of the sender's own position estimate ---
    bcast_lat_min: int = 1             # steps (x DT)
    bcast_lat_max: int = 2
    bcast_drop: float = 0.1            # probability that a message is lost (per receiver and step)
    bcast_pos_sigma: float = 0.5       # extra m of noise (quantisation / sender estimate error beyond its own)
    bcast_vel_sigma: float = 0.5       # m/s
    # --- dynamics ---
    tau_min: float = 0.2               # s: first-order lag of the acceleration command (suggested range, not sourced)
    tau_max: float = 0.3
    tilt_max_deg: float = 35.0         # horizontal acceleration limit = g * tan(tilt)
    acc_up: float = 4.0                # m/s^2
    acc_down: float = 5.0
    drag_lin: float = 0.05             # 1/s
    drag_quad: float = 0.02            # 1/m
    max_speed: float = 12.0            # m/s AIR speed limit (10-15 m/s suggested)
    # --- wind ---
    wind_max: float = 8.0              # m/s, mean wind per crop drawn from [0, wind_max]
    turb_base: float = 0.3             # m/s turbulence std = base + frac * mean wind
    turb_frac: float = 0.15
    gust_time: float = 2.0             # s, correlation time of the turbulence
    shelter: bool = True               # wind is weaker close to the ground / between buildings
    wind_est_sigma: float = 0.5        # m/s error of the wind estimate the policy sees


ACTIVE_REALISM = Realism()             # default for environments created without an explicit realism argument


def set_active_realism(r: Realism) -> None:
    global ACTIVE_REALISM
    ACTIVE_REALISM = r


def make_realism(name: str = "off", max_speed: float | None = None, wind_max: float | None = None) -> Realism:
    name = (name or "off").lower()
    if name == "off":
        return Realism(enabled=False)
    if name != "on":
        raise ValueError("realism must be 'off' or 'on'")
    r = Realism(enabled=True)
    if max_speed is not None:
        r.max_speed = float(max_speed)
    if wind_max is not None:
        r.wind_max = float(wind_max)
    if r.wind_max > 0.75 * r.max_speed:
        logger.warning(f"[realism] warning: mean wind up to {r.wind_max:.1f} m/s with an air-speed limit of {r.max_speed:.1f} m/s "
              f"leaves little ground-speed margin against a headwind; raise --max-speed")
    return r


# ---- reward (return of a good episode is O(10)); style weights multiply some terms ----
PROGRESS_COEF = 0.1                # per metre closer to goal
STEP_COST = 0.02                   # x style urgency
DELIVERY_BONUS = 5.0
GOAL_BONUS = 10.0                 # paid only for a low-speed landing after delivery
COLLISION_PENALTY = 10.0           # x style risk aversion
PROXIMITY_COEF = 0.2               # x style risk aversion
CLEARANCE_COEF = 0.1               # x style risk aversion
CEILING_COEF = 0.1                 # soft zone below the ceiling
CLIMB_COEF = 0.03                  # per metre climbed (small energy cost: discourages needless climbing)
SPEED_PEN_COEF = 0.05              # penalty for exceeding the style's preferred speed

# ---- curriculum (performance-gated: the goal range grows only while the policy is good enough) ----
MIN_GOAL_DIST = 30.0                # must stay well below CURR_START_DIST (checked by a selftest)
CURR_START_DIST = 150.0            # maximum full mission distance (start to delivery to home), metres
CURR_END_DIST = 700.0              # final full-mission distance cap [m]
GATE_SUCCESS = 0.75                # advance only while the smoothed train success is above this
GATE_STEP = 0.05                   # fraction of the way from CURR_START_DIST to CURR_END_DIST per advance
GATE_INTERVAL = 10                 # minimum iterations between two advances
GATE_EMA = 0.3                     # smoothing of the success rate used by the gate
GATE_MIN_EPISODES = 10             # iterations with fewer finished episodes do not update the gate

# ---- PPO ----
HIDDEN = 128
HIDDEN_LAYERS = 2
INIT_LOG_STD = -0.5
LOG_STD_MIN, LOG_STD_MAX = -2.0, 0.5

GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_CLIP = 0.2
ENTROPY_COEF = 0.003
VALUE_COEF = 0.5
MAX_GRAD_NORM = 2.0                # actor (+ log_std, phi); the gradient norm is typically 1-2, so a tighter clip would act on every step
MAX_GRAD_NORM_CRITIC = 2.0         # separate gradient clipping for the critic
REWARD_SCALE = 0.1                 # rewards x 0.1 before GAE: returns O(1-3) instead of O(10-30)
STD_CAP_END = 0.35                 # the policy std is capped by a schedule that falls from 1.0 to STD_CAP_END ...
STD_ANNEAL_ITERS = 150             # ... over this many iterations, starting when the goal curriculum has finished
LR = 3e-4
LR_FINAL_FRACTION = 0.5
PPO_EPOCHS = 4
MINIBATCH_SIZE = 1024
TARGET_KL = 0.03
ROLLOUT_STEPS = 128
NUM_ENVS = 8

# ---- EPO ----
POPULATION_SIZE = 8                # index 0 = master (neutral style, never evolved)
LATENT_DIM = 8
PHI_INIT_STD = 0.5
EVOLUTION_INTERVAL = 20            # iterations between evolution checks
FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM = False
MIN_EPISODES_PER_LATENT = 100      # every follower needs this many finished episodes before a selection
FITNESS_EMA = 0.3                  # smoothing of the logged per-latent fitness
MUTATION_STD = 0.15                # base standard deviation for latent mutation
STYLE_MUTATION_STD = 0.15          # mutation of the style genes (normalised [-1, 1] space)
STYLE_CANDIDATES = 8               # choose the child style farthest from its nearest retained follower
USE_STYLES = True                  # each latent owns a reward style that evolves with it
USE_OFF_POLICY = False             # Eq. 4 master term; keep OFF with styles (followers use other reward weights)
OFF_POLICY_LAMBDA = 0.5
MASTER_PROB = 0.35                 # probability that an episode uses the master latent (index 0); rest: uniform over followers
FITNESS_PROGRESS_W = 0.5           # weight of the mission-progress fraction in the shaped fitness
EVO_REPLACE_FRAC = 0.2             # fraction of the followers that may be replaced per evolution event
EVO_Z = 1.0                        # a follower is replaced only if it is EVO_Z standard errors worse than the elite mean
EVO_MAX_WINDOW = 600               # episodes per follower after which an inconclusive window is halved
PHI_MIN_DIST = 0.6                 # children closer than this to another follower are pushed away
PHI_LR_FACTOR = 0.0                # learning-rate factor of phi in the optimiser; 0 = phi is moved by evolution only
FILM_INIT_STD = 0.1                # init of the FiLM heads (small: starts near a latent-independent policy)
USE_DIVERSITY = True               # hinge loss that keeps the followers' action means apart (epo variant only)
DIV_COEF = 0.05
DIV_TARGET = 0.15                  # target mean pairwise distance of the followers' action means (normalised actions)
DIV_BATCH = 64                     # states per minibatch used for the diversity term
USE_PROMOTION = True               # copy the best follower (latent + style) into the master when significantly better
PROMOTE_INTERVAL = 100             # iterations between promotion checks
PROMOTE_Z = 1.5

# ---- logging / checkpoints ----
USE_WANDB = False
WANDB_PROJECT = "epo-uav"
WANDB_RUN_NAME = None
WANDB_ENTITY = None                # team / user name, None = default account
WANDB_MODE = None                  # None = online; "offline" (sync later) or "disabled"
WANDB_TAGS: list[str] = []
WANDB_WATCH_GRADIENTS = False      # gradient / weight histograms of the network (slower)
HIST_EVERY = 10                    # iterations between histograms (fitness, phi, advantages)
IMAGE_EVERY = 100                  # iterations between eval trajectory images (needs a multiple of EVAL_EVERY)
EVAL_EVERY = 20
EVAL_CROPS = 10                   # total fixed-seed crops, distributed across evaluation maps
EVAL_SMOOTH = 3                   # the 'best' score is the mean of the last evaluations of the final curriculum stage
EVAL_SEED = 4242
EVAL_STEPS = MAX_EPISODE_STEPS  # evaluate at least one entire mission horizon
SAVE_EVERY = 25
MODEL_DIR = Path("model")
LOG_DIR = Path("logs")                # comparison outputs and training histories
IMG_DIR = Path("img")

DEVICE = torch.device("cuda" if not os.environ.get("EPO_ROLLOUT_WORKER") and torch.cuda.is_available() else "cpu")

logger = logging.getLogger("epo")

def hazard_counts_for_fleet(num_drones: int, stage: int, pedestrian_hazards: bool = False) -> tuple[int, int]:
    """Resolve the configured bird and pedestrian targets for this fleet."""
    stage = min(max(int(stage), 0), MAX_HAZARD_STAGE)
    if stage == 0:
        return 0, 0
    default_count = math.ceil(num_drones * HAZARD_STAGE1_PER_UAV)
    birds = default_count if HAZARD_STAGE1_BIRDS is None else HAZARD_STAGE1_BIRDS
    pedestrians = default_count if HAZARD_STAGE1_PEDESTRIANS is None else HAZARD_STAGE1_PEDESTRIANS
    multiplier = HAZARD_STAGE_MULTIPLIERS[stage - 1]
    return birds * multiplier, pedestrians * multiplier if pedestrian_hazards else 0

def checkpoint_pedestrian_hazards(config: dict[str, Any]) -> bool:
    hazard_config = config.get("hazard_config", {})
    stage_one = hazard_config.get("stage_counts_per_type", {}).get("1", {})
    # Checkpoints can set the flag while configuring zero pedestrian slots.
    return bool(hazard_config.get("pedestrian_hazards", False) and stage_one.get("pedestrians", 1) > 0)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

STYLE_NEUTRAL_Z = (0.0, 0.0, 1.0)     # neutral urgency and risk genes, full preferred speed

SAFETY_STYLE_BASE = 1.25

SAFETY_STYLE_SPREAD = 0.15

def collect_hyperparameters() -> dict[str, Any]:
    """Every UPPER_CASE constant of this file (simple types only), logged as the wandb config 'hyper'."""
    out: dict[str, Any] = {}
    for k, v in list(globals().items()):
        if not k.isupper() or k.startswith("_"):
            continue
        if isinstance(v, (bool, int, float, str, type(None))):
            out[k] = v
        elif isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, (tuple, list)):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = dict(v)
    return out

def _wandb_active() -> bool:
    return wandb is not None and wandb.run is not None

def normalize_geojson_paths(
    geojson_paths: list[str] | None = None,
    geojson_path: str | None = None,
) -> list[str]:
    if geojson_paths is not None:
        paths = list(geojson_paths)
    elif geojson_path is not None:
        paths = [geojson_path]
    else:
        paths = list(DEFAULT_GEOJSON_PATHS)
    if not paths:
        raise ValueError("No GeoJSON map files were provided.")
    return paths

def resolve_geojson_path(path: str | Path) -> Path:
    map_path = Path(path)
    if map_path.is_absolute() or map_path.is_file():
        return map_path
    project_root = Path(__file__).resolve().parents[2]
    project_path = project_root / map_path
    return project_path if project_path.is_file() else map_path


def held_out_geojson_paths(
    training_paths: list[str], defaults: list[str], override: list[str] | None = None,
) -> list[str]:
    """Select a suite with no geographic maps shared with training."""
    if override is not None:
        paths = normalize_geojson_paths(override)
    else:
        paths = ["synthetic"] if training_paths == ["synthetic"] else list(defaults)
    geographic_training = {
        resolve_geojson_path(path).resolve() for path in training_paths if path != "synthetic"
    }
    overlap = [
        path for path in paths
        if path != "synthetic" and resolve_geojson_path(path).resolve() in geographic_training
    ]
    if overlap:
        raise ValueError(f"Training and held-out maps overlap: {', '.join(overlap)}")
    return paths

DIST_BIN_EDGES = [(0.0, 50.0), (50.0, 100.0), (100.0, 200.0), (200.0, 1e9)]     # 3D start-goal distance bins [m]

BENCHMARK_CROP_WIDTH = 1500.0

BENCHMARK_MISSION_BINS = ((1000.0, 1200.0), (1200.0, 1400.0), (1400.0, 1600.0))

BENCHMARK_EPISODE_STEPS = 2400  # 480 s at DT=0.2, allowing detours and landing at the nominal 6 m/s limit

STEERING_REPLAY_STEPS = round(3.0 / DT)

STEERING_RECOVERY_STEPS = round(2.0 / DT)

STEERING_HARM_TOLERANCE_M = 0.05

STEERING_REPLAY_REASONS = (
    "short_history", "baseline_mismatch", "crop_switch", "pair_mission_timeout", "other_mission_end_changed",
)

BENCHMARK_METHODS = ("astar", "rrt", "astar_smooth", "rrt_star", "apf", "orca")

VARIANTS = ("epo", "latent", "ppo")
