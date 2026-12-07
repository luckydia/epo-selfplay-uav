"""Policy and latent evaluation across delivery missions."""


from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..config import (
    CURR_END_DIST,
    DEVICE,
    DIST_BIN_EDGES,
    MIN_GOAL_DIST,
    NUM_DRONES,
    _wandb_active,
    logger,
    set_seed,
    wandb,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..training.epo_trainer import EPOSelfPlayTrainer
from .metrics import _bin_label, wilson_interval

@dataclass(frozen=True, slots=True)
class _PolicyTestEpisode:
    outcome: str
    steps: int
    path_length: float
    delivery_distance: float
    mission_distance: float
    bird_collisions: int
    pedestrian_collisions: int
    bird_near_misses: int
    pedestrian_near_misses: int
    min_hazard_separation: float
    small_obstacle_collision: bool

@torch.no_grad()
def run_policy_test(
    trainer: EPOSelfPlayTrainer,
    n_episodes: int = 100,
    num_drones: int = NUM_DRONES,
    goal_range: tuple[float, float] | None = None,
    ceiling_blend: float = 1.0,
    phi_index: int = 0,
    deterministic: bool = True,
    seed: int = 123,
    env: MultiDroneBuildingEnv | None = None,
    log_to_wandb: bool = False,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Roll out latent `phi_index` (0 = master) until `n_episodes` episodes finished and report
    full-mission success / collision / timeout rates, steps, full-mission path
    efficiency (direct outbound + return distance / flown path), and success
    by outbound distance bin. Episodes cut by a map change are ignored.
    """
    set_seed(seed)
    if env is None:
        env = MultiDroneBuildingEnv(sources=trainer.envs[0].sources, realism=trainer.realism, num_drones=num_drones,
                                    hazard_mode=trainer.envs[0].hazard_mode, hazard_stage=trainer.hazard_stage,
                                    pedestrian_hazards=trainer.envs[0].pedestrian_hazards)
    env.hazard_stage = trainer.hazard_stage
    env.reseed_noise(seed)
    env.set_goal_range(*(goal_range if goal_range is not None else (MIN_GOAL_DIST, CURR_END_DIST)))
    env.set_ceiling_blend(ceiling_blend)
    obs, _ = env.reset()
    N = env.num_drones
    phi = trainer.phi[phi_index:phi_index + 1].detach()

    steps_ep = np.zeros(N, dtype=np.int64)
    path_len = np.zeros(N)
    d0 = np.linalg.norm(env.delivery_goal - env.pos, axis=1)
    mission_direct = d0 + np.linalg.norm(env.home - env.delivery_goal, axis=1)
    prev = env.pos.copy()
    valid: list[_PolicyTestEpisode] = []
    bird_collisions = np.zeros(N, dtype=np.int64)
    pedestrian_collisions = np.zeros(N, dtype=np.int64)
    bird_near_misses = np.zeros(N, dtype=np.int64)
    pedestrian_near_misses = np.zeros(N, dtype=np.int64)
    min_hazard_separation = np.full(N, np.inf, dtype=np.float64)
    max_total = int(n_episodes * env.max_episode_steps / N) + 4 * env.max_episode_steps

    for _ in range(max_total):
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
        a = trainer.policy.inference_action(o, phi.expand(N, -1), deterministic=deterministic)
        obs, _, term, trunc, info = env.step(a.cpu().numpy(), hazard_actions=trainer.act_hazards(env, deterministic=deterministic))
        steps_ep += 1
        path_len += np.linalg.norm(info["final_pos"] - prev, axis=1)
        bird_collisions += info["bird_hit"]
        pedestrian_collisions += info["pedestrian_hit"]
        bird_near_misses += info["bird_near_miss"]
        pedestrian_near_misses += info["pedestrian_near_miss"]
        min_hazard_separation = np.minimum(min_hazard_separation, info["min_hazard_separation"])
        for i in np.flatnonzero(term | trunc):
            if info["reached"][i]:
                outcome = "success"
            elif info["building_hit"][i]:
                outcome = "building"
            elif info["drone_hit"][i]:
                outcome = "drone"
            elif info["hazard_hit"][i]:
                outcome = "hazard"
            else:
                outcome = "timeout"
            if term[i] or not info["crop_switched"]:
                valid.append(_PolicyTestEpisode(
                    outcome=outcome, steps=int(steps_ep[i]), path_length=float(path_len[i]),
                    delivery_distance=float(d0[i]), mission_distance=float(mission_direct[i]),
                    bird_collisions=int(bird_collisions[i]), pedestrian_collisions=int(pedestrian_collisions[i]),
                    bird_near_misses=int(bird_near_misses[i]), pedestrian_near_misses=int(pedestrian_near_misses[i]),
                    min_hazard_separation=float(min_hazard_separation[i]),
                    small_obstacle_collision=bool(info["small_obstacle_collision"][i]),
                ))
            steps_ep[i], path_len[i] = 0, 0.0
            bird_collisions[i] = pedestrian_collisions[i] = 0
            bird_near_misses[i] = pedestrian_near_misses[i] = 0
            min_hazard_separation[i] = np.inf
            d0[i] = float(np.linalg.norm(env.delivery_goal[i] - env.pos[i]))
            mission_direct[i] = d0[i] + float(np.linalg.norm(env.home[i] - env.delivery_goal[i]))
        prev = env.pos.copy()
        if len(valid) >= n_episodes:
            break

    n = len(valid)

    def frac(name: str) -> float:
        return sum(1 for r in valid if r.outcome == name) / max(1, n)

    succ = [r for r in valid if r.outcome == "success"]
    res: dict[str, float] = {
        "phi_index": float(phi_index),
        "episodes": float(n),
        "success_rate": frac("success"),
        "collision_building_rate": frac("building"),
        "collision_small_obstacle_rate": sum(r.small_obstacle_collision for r in valid) / max(1, n),
        "collision_drone_rate": frac("drone"),
        "collision_hazard_rate": frac("hazard"),
        "collision_bird_rate": sum(1 for r in valid if r.bird_collisions > 0) / max(1, n),
        "collision_pedestrian_rate": sum(1 for r in valid if r.pedestrian_collisions > 0) / max(1, n),
        "bird_near_misses_per_episode": float(np.mean([r.bird_near_misses for r in valid])) if valid else 0.0,
        "pedestrian_near_misses_per_episode": float(np.mean([r.pedestrian_near_misses for r in valid])) if valid else 0.0,
        "bird_collisions_per_episode": float(np.mean([r.bird_collisions for r in valid])) if valid else 0.0,
        "pedestrian_collisions_per_episode": float(np.mean([r.pedestrian_collisions for r in valid])) if valid else 0.0,
        "minimum_hazard_separation_m": float(np.mean([r.min_hazard_separation for r in valid if np.isfinite(r.min_hazard_separation)]))
        if any(np.isfinite(r.min_hazard_separation) for r in valid) else float("nan"),
        "timeout_rate": frac("timeout"),
        "mean_steps_success": float(np.mean([r.steps for r in succ])) if succ else float("nan"),
        "mean_path_efficiency": float(np.mean([np.clip(r.mission_distance / max(r.path_length, 1e-6), 0.0, 1.0) for r in succ]))
        if succ else float("nan"),
    }
    res["success_ci_low"], res["success_ci_high"] = wilson_interval(len(succ), n)
    for lo, hi in DIST_BIN_EDGES:
        sel = [r for r in valid if lo <= r.delivery_distance < hi]
        label = _bin_label(lo, hi).replace(" ", "")
        res[f"success_dist_{label}"] = (sum(1 for r in sel if r.outcome == "success") / len(sel)) if sel else float("nan")
        res[f"episodes_dist_{label}"] = float(len(sel))

    if verbose:
        print(f"\n=== Policy test | phi_{phi_index} | {n} episodes | drones={N} |"
              f" goals {env.goal_min:.0f}-{env.goal_max:.0f} m ===")
        print(f"success {res['success_rate']:.2f} [{res['success_ci_low']:.2f}, {res['success_ci_high']:.2f}] |"
              f" building {res['collision_building_rate']:.2f} | "
              f"drone {res['collision_drone_rate']:.2f} | bird {res['collision_bird_rate']:.2f} |"
              f" pedestrian {res['collision_pedestrian_rate']:.2f} | "
              f"timeout {res['timeout_rate']:.2f} | min hazard separation {res['minimum_hazard_separation_m']:.2f} m | "
              f"steps(success) {res['mean_steps_success']:.0f} | path efficiency {res['mean_path_efficiency']:.2f}")
        print("success by start-goal distance: " + " | ".join(
            f"{k.replace('success_dist_', '')}: {v:.2f} (n={int(res['episodes_dist_' + k.replace('success_dist_', '')])})"
            for k, v in res.items() if k.startswith("success_dist_")))
    if log_to_wandb and _wandb_active():
        wandb.log({f"test/phi_{phi_index}/{k}": v for k, v in res.items() if not np.isnan(v)})
    return res

def test_population(trainer: EPOSelfPlayTrainer, n_episodes: int = 40, **kwargs: Any) -> list[dict[str, float]]:
    """Run run_policy_test for every latent: shows whether the population is diverse and whether the master is best."""
    out = [run_policy_test(trainer, n_episodes=n_episodes, phi_index=k, verbose=False, **kwargs)
           for k in range(trainer.population_size)]
    print(f"\n=== Population test ({n_episodes} episodes per latent) ===")
    print(" phi |  success | bld.coll | drone.coll | timeout | efficiency")
    for r in out:
        tag = "master" if int(r["phi_index"]) == 0 else "      "
        print(f" {int(r['phi_index']):>3} | {r['success_rate']:8.2f} | {r['collision_building_rate']:8.2f} | "
              f"{r['collision_drone_rate']:10.2f} | {r['timeout_rate']:7.2f} | {r['mean_path_efficiency']:9.2f}  {tag}")
    return out

def select_eval_latent(trainer: EPOSelfPlayTrainer, spec: str = "master") -> int:
    """spec: 'master' (phi_0), 'best' (best smoothed fitness among all latents) or an index. Sets trainer.eval_phi."""
    spec = str(spec).lower()
    k = 0 if spec == "master" else (trainer.best_latent_index() if spec == "best" else int(spec))
    if not 0 <= k < trainer.population_size:
        raise ValueError(f"latent {k} not in 0..{trainer.population_size - 1}")
    trainer.eval_phi = k
    logger.info(f"[eval] evaluating latent phi_{k}")
    return k
