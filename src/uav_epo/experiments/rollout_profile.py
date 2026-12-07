"""Rollout backend profiling."""


import time

import numpy as np

from ..training.epo_trainer import build_trainer

def profile_rollout(maps, step_backend, repeats=3, **trainer_kwargs) -> None:
    """Time steady-state collection separately from worker startup and PPO updates."""
    if repeats < 1:
        raise ValueError("Rollout profile needs at least one timed rollout")
    start = time.perf_counter()
    trainer = build_trainer(maps, step_backend=step_backend, use_wandb=False, **trainer_kwargs)
    try:
        print(f"[rollout-profile] backend={step_backend} startup={time.perf_counter() - start:.3f}s "
              f"envs={trainer.num_envs} drones={trainer.num_drones} steps={trainer.rollout_steps}", flush=True)
        trainer.collect_rollout()  # warm-up
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            batch, _ = trainer.collect_rollout()
            durations.append(time.perf_counter() - start)
        times = ",".join(f"{value:.3f}" for value in durations)
        print(f"[rollout-profile] samples={len(batch.obs)} seconds={times} "
              f"median={float(np.median(durations)):.3f}s", flush=True)
    finally:
        trainer.close()
