"""PPO, latent PPO, and EPO ablation experiments."""


from typing import Any

import numpy as np

from ..config import (
    EVAL_GEOJSON_PATHS,
    LOG_DIR,
    MAX_HAZARD_STAGE,
    MODEL_DIR,
    NUM_DRONES,
    NUM_ENVS,
    POPULATION_SIZE,
    ROLLOUT_STEPS,
    TEST_GEOJSON_PATHS,
    VARIANTS,
    held_out_geojson_paths,
    normalize_geojson_paths,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..evaluation.ablation_missions import (
    build_mission_manifest, evaluate_mission_manifest, paired_ablation_results, summarize_missions,
)
from ..evaluation.metrics import save_results_csv
from ..maps.sources import _RolloutMapStore
from ..training.epo_trainer import build_trainer

def run_ablation(
    geojson_paths: list[str] | None = None,
    iterations: int = 300,
    variants: tuple[str, ...] = VARIANTS[::-1],
    seeds: tuple[int, ...] = (0,),
    use_wandb: bool = False,
    n_test_episodes: int = 100,
    test_maps: list[str] | None = None,
    *,
    eval_map_paths: list[str] | None = None,
    step_backend: str = "serial",
    num_envs: int = NUM_ENVS,
    num_drones: int = NUM_DRONES,
    population_size: int = POPULATION_SIZE,
    rollout_steps: int = ROLLOUT_STEPS,
    hazard_mode: str = "off",
    pedestrian_hazards: bool = False,
    pairwise_diversity: bool = False,
    **wandb_kwargs: Any,
) -> list[dict[str, Any]]:
    """Train each variant and seed, then evaluate its final master.

    Replay the same held-out fleet missions for every variant and training seed.
    Save mission outcomes and within-seed comparisons beside the run summaries.
    """
    if len(set(seeds)) != len(seeds) or len(set(variants)) != len(variants):
        raise ValueError("ablation seeds and variants must be unique")
    model_root, log_root = MODEL_DIR, LOG_DIR
    train_paths = normalize_geojson_paths(geojson_paths)
    eval_map_paths = held_out_geojson_paths(train_paths, EVAL_GEOJSON_PATHS, eval_map_paths)
    test_paths = held_out_geojson_paths(train_paths, TEST_GEOJSON_PATHS, test_maps)
    results: list[dict[str, Any]] = []
    mission_results = []
    rollout_map_store = None
    test_env = MultiDroneBuildingEnv(
        geojson_paths=test_paths, num_drones=num_drones,
        hazard_mode=hazard_mode, hazard_stage=MAX_HAZARD_STAGE if hazard_mode != "off" else 0,
        pedestrian_hazards=pedestrian_hazards, fixed_missions=True,
    )
    try:
        scenarios, manifest = build_mission_manifest(test_env, test_paths, n_test_episodes)
        save_results_csv(manifest, str(log_root / "ablation_manifest.csv"))
        expected_ids = [mission["mission_id"] for mission in manifest]
        print(f"[ablation] requested {n_test_episodes} missions; scoring {len(manifest)} "
              f"across {len(scenarios)} fleets per method and seed")
        rollout_map_store = _RolloutMapStore() if step_backend == "process" else None
        for variant in variants:
            for seed in seeds:
                name = f"{variant}-s{seed}"
                print(f"\n########## ablation run {name} ##########")
                kw = dict(wandb_kwargs)
                kw["wandb_run_name"] = name
                trainer = build_trainer(
                    train_paths, variant=variant, seed=seed, use_wandb=use_wandb,
                    step_backend=step_backend, num_envs=num_envs, num_drones=num_drones,
                    population_size=population_size, rollout_steps=rollout_steps,
                    hazard_mode=hazard_mode, pedestrian_hazards=pedestrian_hazards,
                    pairwise_diversity=pairwise_diversity, eval_map_paths=eval_map_paths,
                    rollout_map_store=rollout_map_store, **kw,
                )
                trainer.model_dir = model_root / name
                trainer.history_path = log_root / name / "train_log.csv"
                try:
                    trainer.train(iterations=iterations)
                    rows = evaluate_mission_manifest(trainer, test_env, scenarios)
                    if [row["mission_id"] for row in rows] != expected_ids:
                        raise RuntimeError(f"Ablation mission coverage differs for {name}")
                    checkpoint = str(trainer.model_dir / "epo_final.pt")
                    metadata = {
                        "variant": variant, "seed": seed,
                        "checkpoint": checkpoint, "iteration": trainer.iteration,
                    }
                finally:
                    trainer.close()
                res = summarize_missions(rows)
                mission_results.extend({**metadata, **row} for row in rows)
                results.append({**metadata, **res, "requested_episodes": n_test_episodes})
                print(f"[ablation] {name}: success {res['success_rate']:.2f} |"
                      f" building {res['collision_building_rate']:.2f} | "
                      f"drone {res['collision_drone_rate']:.2f} | timeout {res['timeout_rate']:.2f}")
    finally:
        test_env.close()
        if rollout_map_store is not None:
            rollout_map_store.close()
    print("\n=== Ablation summary (mean +- std over seeds) ===")
    for variant in variants:
        rows = [r for r in results if r["variant"] == variant]
        if rows:
            sr = np.array([r["success_rate"] for r in rows])
            print(f" {variant:<7} success {sr.mean():.3f} +- {sr.std():.3f} | "
                  f"building coll {np.mean([r['collision_building_rate'] for r in rows]):.3f} | "
                  f"drone coll {np.mean([r['collision_drone_rate'] for r in rows]):.3f} | n={len(rows)}")
    paired = paired_ablation_results(results)
    for row in paired:
        print(f"[paired] seed {row['seed']} | {row['method']} vs {row['reference']} | "
              f"landings {row['landing_delta']:+d} | success {row['success_rate_delta_pp']:+.2f} pp | "
              f"UAV collisions {row['collision_drone_rate_delta_pp']:+.2f} pp | "
              f"building collisions {row['collision_building_rate_delta_pp']:+.2f} pp")
    for method, ref in dict.fromkeys((row["method"], row["reference"]) for row in paired):
        gains = [row["success_rate_delta_pp"] for row in paired
                 if row["method"] == method and row["reference"] == ref]
        print(f"[paired mean] {method} vs {ref} | success {np.mean(gains):+.2f} pp | n={len(gains)} seeds")
    save_results_csv(results, str(log_root / "ablation.csv"))
    save_results_csv(mission_results, str(log_root / "ablation_missions.csv"))
    save_results_csv(paired, str(log_root / "ablation_paired.csv"))
    return results
