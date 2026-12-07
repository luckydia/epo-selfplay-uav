"""Mission and hazard progression and the policy exploration schedule."""


import numpy as np

from ..config import (
    CURR_END_DIST,
    CURR_START_DIST,
    GATE_EMA,
    GATE_INTERVAL,
    GATE_MIN_EPISODES,
    GATE_STEP,
    GATE_SUCCESS,
    HAZARD_STAGE_ITERATIONS,
    MAX_HAZARD_STAGE,
    MIN_GOAL_DIST,
    REALISM_RAMP_LEVEL,
    STD_ANNEAL_ITERS,
    STD_CAP_END,
)
from .rollout import _configure_rollout_env

def configure_curriculum(trainer, iteration: int) -> None:
    """Curriculum gates full mission distance, not merely the outbound leg."""
    goal_max = CURR_START_DIST + trainer.curr_level * (CURR_END_DIST - CURR_START_DIST)
    trainer.curr_range = (MIN_GOAL_DIST, goal_max)
    trainer.real_scale = (min(1.0, trainer.curr_level / max(REALISM_RAMP_LEVEL, 1e-6)) if trainer.realism.enabled else 1.0)
    settings = (trainer.curr_range, trainer.ceil_blend, trainer.real_scale, trainer.hazard_stage)
    if trainer.rollout_workers is not None:
        trainer.rollout_workers.exchange("curriculum", [settings] * trainer.num_envs)
        for env in trainer.envs:
            env.hazard_stage = trainer.hazard_stage
    else:
        for env in trainer.envs:
            _configure_rollout_env(env, *settings)
    if trainer.curr_level >= 1.0 and trainer.std_anneal_start is None:
        trainer.std_anneal_start = int(iteration)           # exploration noise is reduced only on the final task
    f = 0.0 if trainer.std_anneal_start is None else float(
        np.clip((iteration - trainer.std_anneal_start) / max(1, STD_ANNEAL_ITERS), 0.0, 1.0))
    trainer.policy.std_cap = 1.0 + f * (STD_CAP_END - 1.0)

def advance_mission_curriculum(trainer, iteration: int, stats: dict[str, float]) -> bool:
    """Performance gate: make the goals farther only while the smoothed train success is high enough."""
    eps = stats.get("episodes", 0.0)
    if eps >= GATE_MIN_EPISODES:
        rate = stats.get("successes", 0.0) / eps
        trainer.succ_ema = rate if trainer.succ_ema is None else (1.0 - GATE_EMA) * trainer.succ_ema + GATE_EMA * rate
    if (trainer.curr_level < 1.0 and trainer.succ_ema is not None and trainer.succ_ema >= GATE_SUCCESS
            and iteration - trainer.last_gate_iter >= GATE_INTERVAL):
        trainer.curr_level = min(1.0, trainer.curr_level + GATE_STEP)
        trainer.last_gate_iter = iteration
        return True
    return False

def advance_hazard_curriculum(trainer, iteration: int) -> bool:
    """Use the same traffic schedule for scripted and learned hazards."""
    if (trainer.hazard_mode == "off" or trainer.hazard_stage >= MAX_HAZARD_STAGE
            or iteration - trainer.hazard_stage_start_iter < HAZARD_STAGE_ITERATIONS):
        return False
    trainer.hazard_stage += 1
    trainer.hazard_stage_start_iter = int(iteration)
    trainer._reset_rollout_hazards()
    return True
