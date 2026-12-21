"""Run the simulator's synthetic regression checks."""


import time
import traceback
from unittest import FunctionTestCase, TestSuite

from .test_benchmark import (
    _st_matched_ablation,
    _st_apf_landing,
    _st_benchmark_stats,
    _st_counterfactual_steering,
    _st_experiment_metrics,
    _st_path_follower,
    _st_planners,
    _st_steering_harm_shares,
)
from .test_environment import (
    _st_fixed_missions_retire,
    _st_ceiling_and_spawn,
    _st_crop_switch,
    _st_departure_crossing_sampler,
    _st_ego_frame,
    _st_env_api,
    _st_full_mission_curriculum_and_horizon,
    _st_greedy_solvable,
    _st_realism_dynamics,
    _st_realism_sensing,
    _st_respawn_robustness,
    _st_station_sampling_and_cpa,
    _st_stations_and_pad_exclusivity,
    _st_style_scales_penalty,
    _st_swept_step_metrics,
    _st_tall_crops,
    _st_termination_and_respawn,
    _st_time_feature,
)
from .test_hazards import (
    _st_bird_flight,
    _st_hazard_environment,
    _st_hazard_joint_rollout,
    _st_hazard_occlusion_and_vertical_clearance,
    _st_hazard_ppo_update,
    _st_hazard_stage_curriculum,
)
from .test_maps_and_geometry import (
    _st_cli_map_splits,
    _st_encounter_helper,
    _st_heightmap,
    _st_held_out_maps,
    _st_ray_math,
    _st_rays,
    _st_small_obstacles,
    _st_swept_drone_collisions,
    _st_swept_hazard_crossing,
)
from .test_training import (
    _st_checkpoint,
    _st_checkpoint_eval_distance,
    _st_curriculum_gate,
    _st_eval_restores_rng,
    _st_evolution,
    _st_gae,
    _st_goal_constants,
    _st_latent_divergence,
    _st_policy,
    _st_promotion,
    _st_realism_training,
    _st_rollout_and_update,
    _st_variants,
    _st_wandb_logging_failure,
    _st_worker_promotion_cache,
)

SELF_TESTS = (
    _st_fixed_missions_retire,
    _st_matched_ablation,
    _st_heightmap,
    _st_held_out_maps,
    _st_cli_map_splits,
    _st_env_api,
    _st_termination_and_respawn,
    _st_swept_drone_collisions,
    _st_swept_hazard_crossing,
    _st_bird_flight,
    _st_hazard_environment,
    _st_hazard_ppo_update,
    _st_hazard_joint_rollout,
    _st_hazard_stage_curriculum,
    _st_hazard_occlusion_and_vertical_clearance,
    _st_swept_step_metrics,
    _st_station_sampling_and_cpa,
    _st_stations_and_pad_exclusivity,
    _st_style_scales_penalty,
    _st_ceiling_and_spawn,
    _st_departure_crossing_sampler,
    _st_encounter_helper,
    _st_crop_switch,
    _st_greedy_solvable,
    _st_gae,
    _st_policy,
    _st_rollout_and_update,
    _st_evolution,
    _st_variants,
    _st_checkpoint,
    _st_checkpoint_eval_distance,
    _st_planners,
    _st_small_obstacles,
    _st_ray_math,
    _st_rays,
    _st_ego_frame,
    _st_curriculum_gate,
    _st_tall_crops,
    _st_counterfactual_steering,
    _st_steering_harm_shares,
    _st_benchmark_stats,
    _st_experiment_metrics,
    _st_full_mission_curriculum_and_horizon,
    _st_goal_constants,
    _st_respawn_robustness,
    _st_time_feature,
    _st_eval_restores_rng,
    _st_worker_promotion_cache,
    _st_wandb_logging_failure,
    _st_realism_dynamics,
    _st_realism_sensing,
    _st_path_follower,
    _st_apf_landing,
    _st_realism_training,
    _st_latent_divergence,
    _st_promotion,
)


def load_tests(loader, standard_tests, pattern):
    """Expose the CLI checks to package-aware unittest discovery."""
    return TestSuite(FunctionTestCase(test) for test in SELF_TESTS)


def run_selftests(verbose: bool = True) -> bool:
    """Run the synthetic checks and report each result."""
    results = []
    print("\n=== Self-tests (synthetic city) ===")
    for fn in SELF_TESTS:
        t0 = time.time()
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as exc:                                   # noqa: BLE001 - report every failure
            status, msg = "FAIL", f"{type(exc).__name__}: {exc}"
            if verbose:
                traceback.print_exc()
        results.append((fn.__name__.replace("_st_", ""), status, msg, time.time() - t0))
        print(f" [{status}] {results[-1][0]:<26} {results[-1][3]:5.1f}s  {msg}")
    ok = all(r[1] == "PASS" for r in results)
    print(f"=== {sum(r[1] == 'PASS' for r in results)}/{len(results)} passed ===\n")
    return ok
