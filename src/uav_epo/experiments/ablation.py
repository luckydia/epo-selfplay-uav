"""PPO, latent PPO, and EPO ablation experiments."""


from typing import Any

import numpy as np

from ..config import (
    EVAL_GEOJSON_PATHS,
    LOG_DIR,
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
from ..evaluation.metrics import save_results_csv
from ..evaluation.policy_test import run_policy_test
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
    """
    Train every variant (ppo, latent, epo) for every seed, then test the final master with run_policy_test on the same
    problems (same test seed per variant). Checkpoints / logs go to model/<variant>-s<seed>/ and logs/<variant>-s<seed>/.
    The result table is written to logs/ablation.csv. The cost is len(variants) * len(seeds) full trainings.
    """
    model_root, log_root = MODEL_DIR, LOG_DIR
    train_paths = normalize_geojson_paths(geojson_paths)
    eval_map_paths = held_out_geojson_paths(train_paths, EVAL_GEOJSON_PATHS, eval_map_paths)
    test_paths = held_out_geojson_paths(train_paths, TEST_GEOJSON_PATHS, test_maps)
    results: list[dict[str, Any]] = []
    rollout_map_store = _RolloutMapStore() if step_backend == "process" else None
    try:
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
                    test_env = MultiDroneBuildingEnv(
                        geojson_paths=test_paths, num_drones=num_drones, realism=trainer.realism,
                        hazard_mode=hazard_mode, pedestrian_hazards=pedestrian_hazards,
                    )
                    try:
                        res = run_policy_test(
                            trainer, n_episodes=n_test_episodes, seed=1000, verbose=False, env=test_env,
                        )
                    finally:
                        test_env.close()
                finally:
                    trainer.close()
                results.append({"variant": variant, "seed": seed, **{k: res[k] for k in (
                    "episodes", "success_rate", "collision_building_rate", "collision_drone_rate", "timeout_rate",
                    "mean_path_efficiency")}})
                print(f"[ablation] {name}: success {res['success_rate']:.2f} |"
                      f" building {res['collision_building_rate']:.2f} | "
                      f"drone {res['collision_drone_rate']:.2f} | timeout {res['timeout_rate']:.2f}")
    finally:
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
    save_results_csv(results, str(log_root / "ablation.csv"))
    return results
