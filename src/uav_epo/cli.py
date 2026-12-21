"""Command-line entry point for training, evaluation, and figures."""


from pathlib import Path
import argparse
import logging
import multiprocessing as mp
import sys
import time

from . import config
from .config import (
    BENCHMARK_EPISODE_STEPS,
    BENCHMARK_METHODS,
    DEFAULT_GEOJSON_PATHS,
    DEVICE,
    EVAL_GEOJSON_PATHS,
    IMG_DIR,
    LOG_DIR,
    NUM_DRONES,
    NUM_ENVS,
    POPULATION_SIZE,
    ROLLOUT_STEPS,
    TEST_GEOJSON_PATHS,
    VARIANTS,
    WANDB_ENTITY,
    WANDB_MODE,
    WANDB_PROJECT,
    WANDB_RUN_NAME,
    held_out_geojson_paths,
    make_realism,
    set_active_realism,
)
from .envs.drone_env import MultiDroneBuildingEnv
from .evaluation.benchmark import benchmark_checkpoint
from .evaluation.policy_test import run_policy_test, select_eval_latent, test_population
from .experiments.ablation import run_ablation
from .experiments.hazard_comparison import run_hazard_comparison
from .experiments.rollout_profile import profile_rollout
from .training.checkpoints import (
    _checkpoint_history_path,
    latest_training_checkpoint,
    load_trained_epo_trainer,
)
from .training.epo_trainer import sanity_check_single_drone, train_epo_selfplay
from .visualization.plots import plot_training_curves
from .visualization.trajectories import run_visualizations

def smoke_test(
    geojson_paths: list[str] | None = None, steps: int = 30, render: bool = False,
    hazard_mode: str = "off", pedestrian_hazards: bool = False,
) -> None:
    """Run a short random-action environment check and report basic metrics."""
    env = MultiDroneBuildingEnv(geojson_paths=geojson_paths, hazard_mode=hazard_mode,
                                pedestrian_hazards=pedestrian_hazards)
    obs, _ = env.reset()
    print("obs", obs.shape, "| action", env.action_space.shape, "| crop", env.map.crop_info())
    t0 = time.time()
    for _ in range(steps):
        _, r, _, _, info = env.step(env.action_space.sample())
        if render:
            env.render()
    print(f"{steps} steps in {time.time() - t0:.3f}s | mean reward {r.mean():.3f} |"
          f" dist {info['mean_distance_to_goal']:.1f}")
    env.close()

def _build_parser() -> argparse.ArgumentParser:
    """Command-line options of every mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train",
                        choices=["smoke", "sanity", "train", "benchmark", "selftest", "test", "viz", "curves", "ablation",
                                 "hazard-comparison", "rollout-profile"])
    parser.add_argument("--iters", type=int, default=None, help="default: train 1000, ablation 400, sanity 100")
    parser.add_argument("--ckpt", help="checkpoint for test, benchmark, viz, or curves (default: newest training checkpoint)")
    parser.add_argument("--maps", default=",".join(DEFAULT_GEOJSON_PATHS), help="comma list; 'synthetic' = built-in city")
    parser.add_argument("--problems", type=int, default=100,
                        help="total benchmark problems, at least one per selected map")
    parser.add_argument("--safety-scenarios", type=int, default=10,
                        help="total multi-drone safety scenarios, at least one per map or 0 to skip")
    parser.add_argument("--safety-steps", type=int, default=2 * BENCHMARK_EPISODE_STEPS,
                        help="steps per multi-drone safety scenario (default: two benchmark mission time limits)")
    parser.add_argument("--eval-maps", default=None,
                        help="comma-separated maps for periodic evaluation and viz (default: EVAL_GEOJSON_PATHS)")
    parser.add_argument("--test-maps", default=None,
                        help="comma-separated maps for test, benchmark and final comparison (default: TEST_GEOJSON_PATHS)")
    parser.add_argument("--episodes", type=int, default=100,
                        help="episodes for test or scored missions per seed in hazard-comparison")
    parser.add_argument("--out", default=str(IMG_DIR), help="output folder for benchmark, viz, or curves")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--seed", type=int, help="scenario or training seed")
    parser.add_argument("--variant", choices=list(VARIANTS), help="training variant (inherits the variant on resume)")
    parser.add_argument("--pairwise-diversity", action=argparse.BooleanOptionalAction, default=None,
                        help="apply the EPO action-diversity hinge to each follower pair during training")
    parser.add_argument("--seeds", default="0", help="comma list of seeds for --mode ablation")
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS, help="number of rollout environments")
    parser.add_argument("--num-drones", type=int, default=NUM_DRONES, help="UAVs per rollout environment")
    parser.add_argument("--population-size", type=int, help="latent population size")
    parser.add_argument("--rollout-steps", type=int, help="steps per environment update")
    parser.add_argument("--step-backend", choices=["serial", "process"], default="serial",
                        help="rollout stepping for train, ablation, hazard-comparison and rollout-profile")
    parser.add_argument("--resume", default=None, help="checkpoint to continue training from (--mode train)")
    parser.add_argument("--hazards", choices=["off", "scripted", "ppo"],
                        help="hazard control mode (default: checkpoint setting on resume, otherwise off)")
    parser.add_argument("--pedestrians", dest="pedestrian_hazards", action=argparse.BooleanOptionalAction, default=None,
                        help="enable optional pedestrian hazards (new runs default to birds only)")
    parser.add_argument("--realism", default=None, choices=["off", "on"],
                        help="sensing noise, delay, dynamics and wind. train: default off; "
                             "test, viz and benchmark: the checkpoint's setting")
    parser.add_argument("--max-speed", type=float, default=None, help="air-speed limit with --realism on (default 12 m/s; 10-15 suggested)")
    parser.add_argument("--wind-max", type=float, default=None, help="maximum mean wind with --realism on (default 8 m/s)")
    parser.add_argument("--static-baselines", action="store_true",
                        help="benchmark geometric planners as static feasibility tests")
    parser.add_argument("--benchmark-methods", nargs="+", choices=BENCHMARK_METHODS, default=("astar", "rrt"),
                        help="classical methods to compare with the checkpoint (default: astar rrt)")
    parser.add_argument("--rrt-iters", type=int, default=4000, help="iteration budget per RRT or RRT* leg")
    parser.add_argument("--phi", default="master",
                        help="latent used by test / viz / benchmark: master | best | <index> (test also accepts all)")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--wandb-entity", default=WANDB_ENTITY)
    parser.add_argument("--wandb-mode", default=WANDB_MODE, choices=[None, "online", "offline", "disabled"])
    parser.add_argument("--run-name", default=WANDB_RUN_NAME)
    parser.add_argument("--tags", default="", help="comma separated wandb tags")
    return parser

def main(argv: list[str] | None = None) -> None:
    """Parse command-line options and dispatch the requested simulator mode."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed = 0 if args.seed is None else args.seed
    population_size = POPULATION_SIZE if args.population_size is None else args.population_size
    rollout_steps = ROLLOUT_STEPS if args.rollout_steps is None else args.rollout_steps
    if args.ckpt is None and args.mode in ("test", "benchmark", "viz"):
        args.ckpt = str(latest_training_checkpoint())
    maps = [path.strip() for path in args.maps.split(",") if path.strip()]
    tags = [t for t in args.tags.split(",") if t]
    eval_override = [m.strip() for m in (args.eval_maps or "").split(",") if m.strip()]
    test_override = [m.strip() for m in (args.test_maps or "").split(",") if m.strip()]
    eval_maps, test_maps = [], []
    try:
        if args.mode in ("train", "ablation", "hazard-comparison", "viz"):
            eval_maps = held_out_geojson_paths(maps, EVAL_GEOJSON_PATHS, eval_override or None)
        if args.mode in ("ablation", "hazard-comparison", "test", "benchmark"):
            test_maps = held_out_geojson_paths(maps, TEST_GEOJSON_PATHS, test_override or None)
    except ValueError as exc:
        parser.error(str(exc))
    iters = args.iters if args.iters is not None else {"sanity": 100, "train": 1000, "ablation": 400}.get(args.mode, 300)
    wb = dict(wandb_project=args.wandb_project, wandb_run_name=args.run_name, wandb_entity=args.wandb_entity,
              wandb_mode=args.wandb_mode, wandb_tags=tags)
    realism_override = make_realism(args.realism, args.max_speed, args.wind_max) if args.realism else None
    if args.mode in ("smoke", "sanity", "train", "ablation", "hazard-comparison", "rollout-profile"):
        set_active_realism(realism_override if realism_override is not None else make_realism("off"))
    realism_from_checkpoint = (realism_override is None and
                               (args.mode in ("test", "viz", "benchmark") or args.mode == "train" and args.resume))
    requested_realism = realism_override if realism_override is not None else config.ACTIVE_REALISM
    realism_label = "checkpoint" if realism_from_checkpoint else ("on" if requested_realism.enabled else "off")
    print("device:", DEVICE, "| train maps:", maps, "| evaluation maps:", eval_maps,
          "| test maps:", test_maps, "| realism:", realism_label)
    if args.mode == "selftest":
        from tests import run_selftests

        sys.exit(0 if run_selftests() else 1)
    elif args.mode == "smoke":
        smoke_test(maps, hazard_mode=args.hazards or "off", pedestrian_hazards=bool(args.pedestrian_hazards))
    elif args.mode == "sanity":
        sanity_check_single_drone(maps, iterations=iters, use_wandb=args.wandb, seed=seed, **wb)
    elif args.mode == "train":
        train_epo_selfplay(maps, iterations=iters, use_wandb=args.wandb, seed=seed, variant=args.variant,
                           resume=args.resume, hazard_mode=args.hazards,
                           pedestrian_hazards=args.pedestrian_hazards, step_backend=args.step_backend,
                           num_envs=args.num_envs, num_drones=args.num_drones, population_size=args.population_size,
                           rollout_steps=args.rollout_steps, pairwise_diversity=args.pairwise_diversity,
                           eval_map_paths=eval_maps, realism=realism_override, **wb)
    elif args.mode == "rollout-profile":
        profile_rollout(maps, args.step_backend, repeats=args.iters if args.iters is not None else 3,
                        num_envs=args.num_envs, num_drones=args.num_drones, population_size=population_size,
                        rollout_steps=rollout_steps, seed=seed, variant=args.variant or "epo",
                        hazard_mode=args.hazards or "off", pedestrian_hazards=bool(args.pedestrian_hazards))
    elif args.mode == "ablation":
        wb_ab = {k: v for k, v in wb.items() if k != "wandb_run_name"}
        run_ablation(maps, iterations=iters, seeds=tuple(int(x) for x in args.seeds.split(",") if x),
                     use_wandb=args.wandb, n_test_episodes=args.episodes,
                     test_maps=test_maps, eval_map_paths=eval_maps,
                     step_backend=args.step_backend, num_envs=args.num_envs, num_drones=args.num_drones,
                     population_size=population_size, rollout_steps=rollout_steps,
                     hazard_mode=args.hazards or "off", pedestrian_hazards=bool(args.pedestrian_hazards),
                     pairwise_diversity=bool(args.pairwise_diversity), **wb_ab)
    elif args.mode == "hazard-comparison":
        wb_hazard = {k: v for k, v in wb.items() if k != "wandb_run_name"}
        run_hazard_comparison(maps, test_maps, iterations=iters, eval_map_paths=eval_maps,
                              seeds=tuple(int(x) for x in args.seeds.split(",") if x),
                              n_test_episodes=args.episodes, num_envs=args.num_envs,
                              num_drones=args.num_drones, population_size=population_size,
                              rollout_steps=rollout_steps, pedestrian_hazards=bool(args.pedestrian_hazards),
                              step_backend=args.step_backend, use_wandb=args.wandb, **wb_hazard)
    elif args.mode == "benchmark":
        benchmark_checkpoint(args.ckpt, test_maps, n_problems=args.problems,
                             safety_scenarios=args.safety_scenarios, safety_steps=args.safety_steps,
                             use_wandb=args.wandb, realism=realism_override,
                             execute_baselines=not args.static_baselines, phi=args.phi,
                             pedestrian_hazards=args.pedestrian_hazards, methods=tuple(args.benchmark_methods),
                             rrt_iterations=args.rrt_iters, out_dir=args.out, seed=seed, **wb)
    elif args.mode == "test":
        trainer = load_trained_epo_trainer(args.ckpt, test_maps, realism=realism_override,
                                           pedestrian_hazards=args.pedestrian_hazards)
        try:
            test_seed = 123 if args.seed is None else args.seed
            if args.phi.lower() == "all":
                test_population(trainer, n_episodes=args.episodes, seed=test_seed)
            else:
                select_eval_latent(trainer, args.phi)
                run_policy_test(trainer, n_episodes=args.episodes, phi_index=trainer.eval_phi, seed=test_seed)
        finally:
            trainer.close()
    elif args.mode == "viz":
        trainer = load_trained_epo_trainer(args.ckpt, eval_maps, realism=realism_override,
                                           pedestrian_hazards=args.pedestrian_hazards)
        try:
            select_eval_latent(trainer, args.phi)
            run_visualizations(trainer, out_dir=args.out, make_gif=not args.no_gif, seed=seed)
        finally:
            trainer.close()
    else:
        checkpoint = Path(args.ckpt) if args.ckpt else latest_training_checkpoint()
        history = _checkpoint_history_path(checkpoint)
        if args.ckpt is None and not history.is_file():
            history = LOG_DIR / "train_log.csv"
        plot_training_curves(history, Path(args.out) / "training_curves.png")


if __name__ == "__main__":
    mp.freeze_support()
    main()
