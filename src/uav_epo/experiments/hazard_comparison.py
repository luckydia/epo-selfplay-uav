"""Comparison of training with clear airspace, scripted hazards, and learned hazards."""


from typing import Any
import math

import numpy as np
import torch

from ..config import (
    CURR_END_DIST,
    DEVICE,
    DRONE_COLLISION_DISTANCE,
    ENCOUNTER_RELEASE_DISTANCE,
    EVAL_GEOJSON_PATHS,
    HAZARD_STAGE_ITERATIONS,
    LOG_DIR,
    MAX_HAZARD_STAGE,
    MODEL_DIR,
    NUM_DRONES,
    NUM_ENVS,
    POPULATION_SIZE,
    ROLLOUT_STEPS,
    TEST_GEOJSON_PATHS,
    WELL_CLEAR_DISTANCE,
    hazard_counts_for_fleet,
    held_out_geojson_paths,
    normalize_geojson_paths,
    set_seed,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..evaluation.metrics import save_results_csv
from ..maps.sources import get_building_source
from ..training.epo_trainer import EPOSelfPlayTrainer, build_trainer

@torch.no_grad()
def evaluate_hazard_comparison(
    trainer: EPOSelfPlayTrainer, test_paths: list[str], eval_stage: int,
    n_missions: int, test_seed: int, num_drones: int, pedestrian_hazards: bool,
) -> list[dict[str, Any]]:
    """Score the original missions in common seeded scenarios with scripted traffic."""
    n_scenarios = max(math.ceil(n_missions / num_drones), len(test_paths))
    slots, remaining_slots = divmod(n_missions, n_scenarios)
    phi = trainer.phi[0:1].expand(num_drones, -1)
    rows = []
    for i in range(n_scenarios):
        map_path = test_paths[i % len(test_paths)]
        seed = (test_seed + i) % (2**32 - 1)
        set_seed(seed)
        env = MultiDroneBuildingEnv(
            sources=[get_building_source(map_path)], num_drones=num_drones, realism=trainer.realism,
            hazard_mode="scripted", pedestrian_hazards=pedestrian_hazards, hazard_stage=eval_stage,
        )
        try:
            env.set_mission_limit(CURR_END_DIST)
            env.reseed_noise(seed)
            obs, _ = env.reset(seed=seed)
            env.crop_life_cur = max(env.crop_life_cur, env.max_episode_steps + 1)
            active = np.zeros((num_drones, env.max_hazards), dtype=bool)
            scored = slots + int(i < remaining_slots)
            pending = np.arange(num_drones) < scored
            completed = interrupted = 0
            encounters = np.zeros(env.max_hazards, dtype=np.int64)
            collisions = np.zeros_like(encounters)
            minimum_separation = float("inf")
            initial_birds = int(env.hazard_active[env.bird_indices].sum())
            initial_pedestrians = int(env.hazard_active[env.pedestrian_indices].sum())
            for _ in range(env.max_episode_steps):
                # A policy trained without hazards keeps its original observation shape.
                o = torch.as_tensor(obs[:, :trainer.obs_dim], dtype=torch.float32, device=DEVICE)
                actions = trainer.policy.mean_action(o, phi)
                obs, _, term, trunc, info = env.step(actions.cpu().numpy())
                distances = np.where(pending[:, None], info["swept_hazard_distances"], np.inf)
                minimum_separation = min(minimum_separation, float(distances.min(initial=np.inf)))
                entered = (distances < WELL_CLEAR_DISTANCE) & ~active
                encounters += entered.sum(axis=0)
                collisions += (distances < DRONE_COLLISION_DISTANCE).sum(axis=0)
                active = (active | entered) & (distances < ENCOUNTER_RELEASE_DISTANCE)
                completed += int((pending & info["reached"]).sum())
                if info["crop_switched"]:
                    interrupted += int((pending & ~term).sum())
                    break
                pending &= ~(term | trunc)
                if not pending.any():
                    break
            row = {
                "scenario": i, "map": str(map_path), "scenario_seed": seed, "missions": scored,
                "missions_completed": completed, "missions_interrupted": interrupted,
                "initial_birds": initial_birds, "initial_pedestrians": initial_pedestrians,
                "minimum_hazard_separation_m": minimum_separation if np.isfinite(minimum_separation) else float("nan"),
            }
            for kind, indices in (("bird", env.bird_indices), ("pedestrian", env.pedestrian_indices)):
                row[f"{kind}_encounters"] = int(encounters[indices].sum())
                row[f"{kind}_collisions"] = int(collisions[indices].sum())
            rows.append(row)
        finally:
            env.close()
    return rows

def summarize_hazard_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool encounter rates by event count and report the worst observed separation."""
    result = {}
    for key in ("missions", "missions_completed", "missions_interrupted", "bird_encounters",
                "bird_collisions", "pedestrian_encounters", "pedestrian_collisions"):
        result[key] = sum(row[key] for row in rows)
    result["success_rate"] = result["missions_completed"] / result["missions"]
    result["hazard_encounters"] = result["bird_encounters"] + result["pedestrian_encounters"]
    result["hazard_collisions"] = result["bird_collisions"] + result["pedestrian_collisions"]
    for kind in ("hazard", "bird", "pedestrian"):
        count = result[f"{kind}_encounters"]
        result[f"{kind}_collisions_per_encounter"] = result[f"{kind}_collisions"] / count if count else float("nan")
    finite = [row["minimum_hazard_separation_m"] for row in rows
              if np.isfinite(row["minimum_hazard_separation_m"])]
    result["minimum_hazard_separation_m"] = min(finite, default=float("nan"))
    return result

def run_hazard_comparison(
    train_maps: list[str] | None = None,
    test_maps: list[str] | None = None,
    iterations: int = 300,
    seeds: tuple[int, ...] = (0,),
    n_test_episodes: int = 100,
    num_envs: int = NUM_ENVS,
    num_drones: int = NUM_DRONES,
    population_size: int = POPULATION_SIZE,
    rollout_steps: int = ROLLOUT_STEPS,
    use_wandb: bool = False,
    pedestrian_hazards: bool = False,
    step_backend: str = "serial",
    *,
    eval_map_paths: list[str] | None = None,
    **wandb_kwargs: Any,
) -> list[dict[str, Any]]:
    """Train matched UAV policies and test them against the same scripted traffic scenarios."""
    modes = ("off", "scripted", "ppo")
    if min(int(iterations), int(n_test_episodes), int(num_envs), int(num_drones),
           int(population_size), int(rollout_steps)) < 1:
        raise ValueError("iterations, episodes, environment counts, population size, and rollout steps must be positive")
    if not seeds:
        raise ValueError("Specify at least one training seed")
    train_paths = normalize_geojson_paths(train_maps)
    eval_map_paths = held_out_geojson_paths(train_paths, EVAL_GEOJSON_PATHS, eval_map_paths)
    test_paths = held_out_geojson_paths(train_paths, TEST_GEOJSON_PATHS, test_maps)
    if n_test_episodes < len(test_paths):
        raise ValueError("The comparison needs at least one scored mission per held-out map")
    model_root, log_root = MODEL_DIR, LOG_DIR
    records: list[dict[str, Any]] = []
    scenario_records: list[dict[str, Any]] = []
    sample_budget = int(iterations) * int(rollout_steps) * int(num_envs) * int(num_drones)
    eval_stage = min(MAX_HAZARD_STAGE, 1 + (iterations - 1) // HAZARD_STAGE_ITERATIONS)
    birds, pedestrians = hazard_counts_for_fleet(num_drones, eval_stage, pedestrian_hazards=pedestrian_hazards)
    for mode in modes:
        for seed in seeds:
            run_name = f"hazards-{mode}-s{seed}"
            print(f"\n########## hazard comparison {run_name} ##########")
            kw = dict(wandb_kwargs)
            kw["wandb_run_name"] = run_name
            trainer = build_trainer(train_paths, num_envs=num_envs, num_drones=num_drones, seed=seed,
                                    population_size=population_size, variant="epo", hazard_mode=mode,
                                    pedestrian_hazards=pedestrian_hazards, step_backend=step_backend,
                                    rollout_steps=rollout_steps,
                                    use_wandb=use_wandb, eval_map_paths=eval_map_paths, **kw)
            trainer.model_dir = model_root / run_name
            trainer.history_path = log_root / run_name / "train_log.csv"
            try:
                trainer.train(iterations=int(iterations))
            finally:
                trainer.close()
            test_seed = 10_000 + int(seed)
            rows = evaluate_hazard_comparison(
                trainer, test_paths, eval_stage, n_test_episodes, test_seed, num_drones, pedestrian_hazards,
            )
            config = {
                "hazard_mode": mode, "seed": seed, "test_seed": test_seed, "evaluation_hazard_mode": "scripted",
                "hazard_stage": eval_stage, "evaluation_target_birds": birds,
                "evaluation_target_pedestrians": pedestrians,
                "uav_sample_budget": sample_budget,
            }
            records.append({**config, **summarize_hazard_comparison(rows)})
            scenario_records.extend({**config, **row, **summarize_hazard_comparison([row])} for row in rows)

    save_results_csv(records, str(log_root / "hazard_comparison.csv"))
    save_results_csv(scenario_records, str(log_root / "hazard_comparison_scenarios.csv"))
    print("\n=== Hazard comparison: trained policies, equal UAV sample budgets ===")
    for mode in modes:
        result = summarize_hazard_comparison([row for row in scenario_records if row["hazard_mode"] == mode])
        rate = result["hazard_collisions_per_encounter"]
        separation = result["minimum_hazard_separation_m"]
        print(f" {mode:<8} completed {result['missions_completed']}/{result['missions']} | "
              f"collisions/encounters {result['hazard_collisions']}/{result['hazard_encounters']} "
              f"({f'{rate:.3f}' if np.isfinite(rate) else 'n/a'}) | "
              f"minimum separation {f'{separation:.2f} m' if np.isfinite(separation) else 'n/a'}")
    return records
