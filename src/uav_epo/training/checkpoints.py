"""Checkpoint persistence and reconstruction of training state."""


from dataclasses import asdict
from pathlib import Path
from typing import Any
import csv
import tempfile

import numpy as np
import torch

from ..config import (
    DEVICE,
    HAZARD_FEATURES,
    HAZARD_OBS_DIM,
    HAZARD_STAGE_ITERATIONS,
    HIDDEN,
    LOCAL_OBS_RADIUS,
    LOG_DIR,
    MAX_HAZARD_STAGE,
    MAX_LOCAL_HAZARDS,
    MODEL_DIR,
    OBS_DIM,
    POPULATION_SIZE,
    Realism,
    TEST_GEOJSON_PATHS,
    checkpoint_pedestrian_hazards,
    logger,
)

def _torch_load(path) -> Any:
    """torch.load that also works with the newer weights_only default (checkpoints hold plain python objects)."""
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)

def _checkpoint_history_path(checkpoint: Path) -> Path:
    run_dir = checkpoint.parent
    sibling = run_dir / "train_log.csv"
    if sibling.is_file():
        return sibling
    if run_dir.parent.resolve() != MODEL_DIR.resolve():
        return sibling
    named_history = LOG_DIR / run_dir.name / "train_log.csv"
    return named_history if named_history.is_file() else sibling


def _newest_checkpoint_in(directory: Path) -> Path | None:
    candidates = [directory / "epo_latest.pt", *directory.glob("run-*/epo_latest.pt")]
    return max((path for path in candidates if path.is_file()),
               key=lambda path: path.stat().st_mtime_ns, default=None)


def latest_training_checkpoint() -> Path:
    """Find the newest checkpoint in the configured model directory."""
    current = _newest_checkpoint_in(MODEL_DIR)
    return current if current is not None else MODEL_DIR / "epo_latest.pt"


def _checkpoint_realism(config: dict[str, Any]) -> Realism:
    settings = config.get("realism") or {}
    return Realism(**{key: value for key, value in settings.items() if key in Realism.__dataclass_fields__})

def load_trained_epo_trainer(
    checkpoint_path: str, geojson_paths: list[str] | None = None, num_envs: int = 1, use_wandb: bool = False,
    realism: Realism | None = None,
    pedestrian_hazards: bool | None = None,
) -> "EPOSelfPlayTrainer":
    from .epo_trainer import build_trainer

    ckpt = _torch_load(checkpoint_path)
    cfg = ckpt.get("config", {})
    hazard_mode = cfg.get("hazard_mode", "off")
    if pedestrian_hazards is None:
        pedestrian_hazards = checkpoint_pedestrian_hazards(cfg)
    expected_obs_dim = OBS_DIM + (HAZARD_OBS_DIM if hazard_mode != "off" else 0)
    if int(cfg.get("obs_dim", OBS_DIM)) != expected_obs_dim:
        raise ValueError(f"Checkpoint obs_dim {cfg.get('obs_dim')} != expected {expected_obs_dim} for hazard_mode={hazard_mode}.")
    rl = realism if realism is not None else _checkpoint_realism(cfg)
    trainer = build_trainer(
        TEST_GEOJSON_PATHS if geojson_paths is None else geojson_paths, num_envs=num_envs, num_drones=1,
        population_size=int(cfg.get("population_size", POPULATION_SIZE)), use_wandb=use_wandb,
        hazard_mode=hazard_mode, pedestrian_hazards=pedestrian_hazards, realism=rl,
    )
    trainer.history_path = _checkpoint_history_path(Path(checkpoint_path))
    trainer.policy.load_state_dict(ckpt["policy_state_dict"])
    if ckpt.get("hazard_policy_state_dict"):
        trainer.hazard_policies.load_state_dict(ckpt["hazard_policy_state_dict"], strict=False)
    trainer.hazard_stage = int(ckpt.get("curriculum", {}).get(
        "hazard_stage", 1 if hazard_mode != "off" else 0))
    if hazard_mode != "off":
        trainer.hazard_stage = int(np.clip(trainer.hazard_stage, 1, MAX_HAZARD_STAGE))
    for env in trainer.envs:
        env.hazard_stage = trainer.hazard_stage
        env._reset_hazards()
    with torch.no_grad():
        trainer.phi.copy_(ckpt["phi"].to(DEVICE))
        if ckpt.get("style_z") is not None and ckpt["style_z"].shape == trainer.style_z.shape:
            trainer.style_z.copy_(ckpt["style_z"].to(DEVICE))
            trainer._refresh_style_table()
    trainer._restore_fitness(ckpt)
    trainer.iteration = int(ckpt.get("iteration", 0))
    trainer.policy.std_cap = float(ckpt.get("std_cap", trainer.policy.std_cap))
    return trainer

@torch.no_grad()
def restore_fitness(trainer, checkpoint: dict[str, Any]) -> None:
    scores = checkpoint.get("fitness")
    if scores is None or scores.shape != trainer.fitness.shape:
        return
    trainer.fitness.copy_(scores)
    scored = checkpoint.get("fit_init")
    if scored is not None and scored.shape == trainer.fit_init.shape:
        trainer.fit_init.copy_(scored)
    else:
        # Checkpoints without fit_init cannot distinguish an unscored latent from a measured zero.
        trainer.fit_init.copy_(trainer.fitness != 0)

def resume_training(trainer, path: str) -> None:
    """Continue a training run: policy, optimizer, latents, styles, curriculum state and iteration counter."""
    ckpt = _torch_load(path)
    cfg = ckpt.get("config", {})
    if int(cfg.get("obs_dim", trainer.obs_dim)) != trainer.obs_dim:
        raise ValueError(f"Checkpoint obs_dim {cfg.get('obs_dim')} != {trainer.obs_dim} (old checkpoint?)")
    if int(cfg.get("population_size", trainer.population_size)) != trainer.population_size:
        raise ValueError("Checkpoint population size differs from the trainer's")
    trainer.policy.load_state_dict(ckpt["policy_state_dict"])
    if ckpt.get("hazard_policy_state_dict"):
        trainer.hazard_policies.load_state_dict(ckpt["hazard_policy_state_dict"], strict=False)
    for kind, state in ckpt.get("hazard_optimizer_state_dicts", {}).items():
        if kind in trainer.hazard_optimizers:
            trainer.hazard_optimizers[kind].load_state_dict(state)
    with torch.no_grad():
        trainer.phi.copy_(ckpt["phi"].to(DEVICE))
        if ckpt.get("style_z") is not None and ckpt["style_z"].shape == trainer.style_z.shape:
            trainer.style_z.copy_(ckpt["style_z"].to(DEVICE))
    trainer._restore_fitness(ckpt)
    trainer._refresh_style_table()
    try:
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    except Exception as exc:                      # noqa: BLE001 - a fresh optimizer is acceptable
        logger.warning(f"[resume] optimizer state not restored ({exc})")
    cur = ckpt.get("curriculum", {})
    trainer.hazard_stage = int(cur.get("hazard_stage", 1 if trainer.hazard_mode != "off" else 0))
    if trainer.hazard_mode != "off":
        trainer.hazard_stage = int(np.clip(trainer.hazard_stage, 1, MAX_HAZARD_STAGE))
    trainer.curr_level = float(cur.get("level", 0.0))
    trainer.succ_ema = cur.get("succ_ema")
    trainer.std_anneal_start = cur.get("std_anneal_start")
    trainer.last_gate_iter = int(cur.get("last_gate_iter", 0))
    trainer.best_eval = float(cur.get("best_eval", -1.0))
    trainer.best_saved = trainer.best_eval > 0.0
    trainer.evolutions = int(cur.get("evolutions", 0))
    trainer.iteration = int(ckpt.get("iteration", 0))
    trainer.hazard_stage_start_iter = int(cur.get("hazard_stage_start_iter", trainer.iteration))
    trainer.set_curriculum(trainer.iteration)
    trainer._reset_rollout_hazards()
    logger.info(f"[resume] {path}: iteration {trainer.iteration}, curriculum level {trainer.curr_level:.2f}")

def save_checkpoint(trainer, tag: str = "latest") -> Path:
    path = trainer.model_dir / f"epo_{tag}.pt"
    state = {
        "policy_state_dict": trainer.policy.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "hazard_policy_state_dict": trainer.hazard_policies.state_dict(),
        "hazard_optimizer_state_dicts": {k: v.state_dict() for k, v in trainer.hazard_optimizers.items()},
        "phi": trainer.phi.detach().cpu(),
        "style_z": trainer.style_z.detach().cpu(),
        "curriculum": {"level": trainer.curr_level, "succ_ema": trainer.succ_ema,
                       "std_anneal_start": trainer.std_anneal_start, "last_gate_iter": trainer.last_gate_iter,
                       "best_eval": trainer.best_eval, "evolutions": trainer.evolutions,
                        "hazard_stage": trainer.hazard_stage,
                        "hazard_stage_start_iter": trainer.hazard_stage_start_iter},
        "std_cap": float(trainer.policy.std_cap),
        "fitness": trainer.fitness.detach().cpu(),
        "fit_init": trainer.fit_init.detach().cpu(),
        "iteration": trainer.iteration,
        "config": {
            "variant": trainer.variant, "population_size": trainer.population_size, "latent_dim": trainer.latent_dim,
            "rollout_steps": trainer.rollout_steps, "obs_dim": trainer.obs_dim,
            "action_dim": trainer.action_dim, "hidden": HIDDEN,
            "dynamics": "realistic" if trainer.realism.enabled else "point_mass_accel",
            "realism": asdict(trainer.realism),
            "use_styles": trainer.use_styles, "use_evolution": trainer.use_evolution,
            "pairwise_diversity": trainer.pairwise_diversity,
            "departure_crossing_prob": trainer.envs[0].departure_crossing_prob,
            "hazard_mode": trainer.envs[0].hazard_mode,
            "hazard_config": {
                "schema_version": 2,
                "pedestrian_hazards": trainer.envs[0].pedestrian_hazards,
                "observation_dim": HAZARD_OBS_DIM,
                "max_observed_hazards": MAX_LOCAL_HAZARDS,
                "features_per_hazard": HAZARD_FEATURES,
                "feature_names": ["relative_x", "relative_y", "relative_z", "relative_vx",
                                  "relative_vy", "relative_vz", "type_encoding", "valid"],
                "sensor_range_m": LOCAL_OBS_RADIUS,
                "stage1_total_for_fleet": trainer.envs[0].hazard_stage1_total,
                "stage_counts_per_type": {
                    str(stage): {"birds": trainer.envs[0].hazard_counts_for_stage(stage)[0],
                                 "pedestrians": trainer.envs[0].hazard_counts_for_stage(stage)[1]}
                    for stage in range(MAX_HAZARD_STAGE + 1)
                },
                "stage_total_for_fleet": {
                    str(stage): sum(trainer.envs[0].hazard_counts_for_stage(stage))
                    for stage in range(MAX_HAZARD_STAGE + 1)
                },
                "hazard_stage_iterations": HAZARD_STAGE_ITERATIONS,
                "pedestrian_route_source": "sibling *_lines.geojson features with kind=road",
            },
        },
    }
    atomic_torch_save(state, path)
    return path


def atomic_torch_save(state: dict[str, Any], path: Path) -> None:
    """Replace the checkpoint only after its new contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        torch.save(state, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)

def save_history_csv(trainer, path: Path | None = None) -> Path | None:
    """Write the scalar metrics of every iteration to a CSV (read by plot_training_curves; wandb is not needed)."""
    if not trainer.history:
        return None
    path = Path(path) if path is not None else (trainer.history_path or trainer.model_dir / "train_log.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(key for row in trainer.history for key in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(trainer.history)
    return path
