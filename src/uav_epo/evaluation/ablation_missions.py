"""Matched initial-mission evaluation for the PPO/EPO ablation."""

from dataclasses import asdict, dataclass
from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
import json
import random

import numpy as np
import torch

from ..config import CURR_END_DIST, DEVICE, MIN_GOAL_DIST
from ..maps.sources import BuildingSource

_OUTCOMES = {
    "success": "success_rate",
    "collided": "collision_rate",
    "building_collision": "collision_building_rate",
    "small_obstacle_collision": "collision_small_obstacle_rate",
    "boundary_hit": "collision_boundary_rate",
    "drone_hit": "collision_drone_rate",
    "hazard_hit": "collision_hazard_rate",
    "timeout": "timeout_rate",
}


@dataclass(frozen=True)
class MissionScenario:
    map_path: str
    source: BuildingSource
    seed: int
    start_digest: str


@contextmanager
def _preserve_scenario_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _reset_scenario(env, source, seed):
    random.seed(seed)
    np.random.seed(seed)
    env.sources = [source]
    env.reseed_noise(seed)
    obs, _ = env.reset(seed=seed)
    digest = sha256()
    for data in (env.map.crop_center, env.map.bounds, env.pos, env.delivery_goal,
                 env.home, env.hazard_pos, env.hazard_active, obs):
        digest.update(np.asarray(data).tobytes())
    return obs, digest.hexdigest()


def build_mission_manifest(env, map_paths, requested_missions):
    """Allocate complete fleets round-robin across held-out maps."""
    if requested_missions < 1:
        raise ValueError("ablation requires at least one requested mission")
    sources = tuple(env.sources)
    fleet_count = max(len(sources), (requested_missions + env.num_drones - 1) // env.num_drones)
    scenarios, rows = [], []
    env.set_goal_range(MIN_GOAL_DIST, CURR_END_DIST)
    env.set_mission_limit(CURR_END_DIST)
    realism = json.dumps(asdict(env.realism), sort_keys=True)
    with _preserve_scenario_rng():
        for index in range(fleet_count):
            map_index = index % len(sources)
            seed = 1000 + index
            source, map_path = sources[map_index], map_paths[map_index]
            _, digest = _reset_scenario(env, source, seed)
            scenarios.append(MissionScenario(map_path, source, seed, digest))
            for slot in range(env.num_drones):
                rows.append({
                    "mission_id": f"{seed}:{slot}", "map": map_path,
                    "scenario_seed": seed, "noise_seed": seed, "slot": slot,
                    "start_xyz_m": json.dumps(env.pos[slot].tolist()),
                    "delivery_xyz_m": json.dumps(env.delivery_goal[slot].tolist()),
                    "home_xyz_m": json.dumps(env.home[slot].tolist()),
                    "crop_center_m": json.dumps(env.map.crop_center.tolist()),
                    "crop_bounds_m": json.dumps(list(env.map.bounds)),
                    "crop_radius_m": float(env.map.crop_radius),
                    "ceiling_m": float(env.ceiling),
                    "fleet_size": env.num_drones, "horizon_steps": env.max_episode_steps,
                    "hazard_controller": "off" if env.hazard_mode == "off" else "scripted",
                    "hazard_stage": env.hazard_stage,
                    "pedestrian_hazards": env.pedestrian_hazards,
                    "realism": realism, "start_digest": digest,
                })
    return scenarios, rows


@torch.no_grad()
def evaluate_mission_manifest(trainer, env, scenarios):
    """Score each initial slot once using the final master and shared traffic."""
    if not env.fixed_missions:
        raise ValueError("matched evaluation requires fixed missions")
    rows = []
    phi = trainer.phi[:1].detach().expand(env.num_drones, -1)
    with _preserve_scenario_rng():
        for scenario in scenarios:
            obs, digest = _reset_scenario(env, scenario.source, scenario.seed)
            if digest != scenario.start_digest:
                raise RuntimeError(f"Ablation scenario {scenario.seed} did not reproduce its initial state")
            direct = np.linalg.norm(env.delivery_goal - env.pos, axis=1)
            direct += np.linalg.norm(env.home - env.delivery_goal, axis=1)
            length = np.zeros(env.num_drones, dtype=np.float64)
            delivered = np.zeros(env.num_drones, dtype=bool)
            outcomes = [None] * env.num_drones
            for step in range(1, env.max_episode_steps + 1):
                before = env.pos.copy()
                live = env.active.copy()
                inputs = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                actions = trainer.policy.inference_action(inputs, phi, deterministic=True)
                # With no hazard actions the simulator uses the shared scripted controller.
                obs, _, terminated, truncated, info = env.step(actions.cpu().numpy())
                if info["crop_switched"]:
                    raise RuntimeError(f"Unexpected crop switch in ablation scenario {scenario.seed}")
                length[live] += np.linalg.norm(info["final_pos"][live] - before[live], axis=1)
                delivered |= info["delivery_reached"]
                for slot in np.flatnonzero(live & (terminated | truncated)):
                    success = bool(info["reached"][slot])
                    timeout = bool(truncated[slot])
                    flags = {key: bool(info[key][slot]) for key in _OUTCOMES
                             if key not in ("success", "timeout")}
                    outcomes[slot] = {
                        "mission_id": f"{scenario.seed}:{slot}", "map": scenario.map_path,
                        "scenario_seed": scenario.seed, "slot": int(slot), "steps": step,
                        "outcome": "success" if success else "timeout" if timeout else "collision",
                        "success": success, "timeout": timeout, "delivered": bool(delivered[slot]),
                        "path_efficiency": float(np.clip(direct[slot] / max(length[slot], 1e-6), 0, 1))
                        if success else None,
                        **flags,
                    }
                if not env.active.any():
                    break
            if any(row is None for row in outcomes):
                raise RuntimeError(f"Incomplete mission outcomes for ablation scenario {scenario.seed}")
            rows.extend(outcomes)
    return rows


def summarize_missions(rows):
    if not rows:
        raise ValueError("ablation requires at least one scored mission")
    success = [row["path_efficiency"] for row in rows if row["success"]]
    return {
        "episodes": len(rows),
        "landings": len(success),
        **{rate: sum(row[flag] for row in rows) / len(rows) for flag, rate in _OUTCOMES.items()},
        "mean_path_efficiency": float(np.mean(success)) if success else float("nan"),
    }


def paired_ablation_results(results):
    """Return within-seed percentage-point differences for each method pair."""
    by_seed = {}
    for row in results:
        by_seed.setdefault(row["seed"], {})[row["variant"]] = row
    paired = []
    for seed, variants in by_seed.items():
        methods = [method for method in ("epo", "latent", "ppo") if method in variants]
        for method, ref in combinations(methods, 2):
            a, b = variants[method], variants[ref]
            paired.append({
                "seed": seed, "method": method, "reference": ref, "episodes": a["episodes"],
                "landing_delta": a["landings"] - b["landings"],
                **{f"{rate}_delta_pp": 100 * (a[rate] - b[rate]) for rate in _OUTCOMES.values()},
            })
    return paired
