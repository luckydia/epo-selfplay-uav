"""Latent fitness, follower replacement, and promotion decisions."""


import math

import torch

from ..config import (
    DEVICE,
    EVO_MAX_WINDOW,
    EVO_REPLACE_FRAC,
    EVO_Z,
    FITNESS_EMA,
    MIN_EPISODES_PER_LATENT,
    MUTATION_STD,
    PHI_MIN_DIST,
    PROMOTE_Z,
    STYLE_CANDIDATES,
    STYLE_MUTATION_STD,
)

def update_fitness(trainer) -> None:
    seen = trainer.fit_cnt > 0
    mean = trainer.fit_sum / trainer.fit_cnt.clamp(min=1.0)
    smoothed = torch.where(trainer.fit_init, (1.0 - FITNESS_EMA) * trainer.fitness + FITNESS_EMA * mean, mean)
    trainer.fitness = torch.where(seen, smoothed, trainer.fitness)
    trainer.fit_init = trainer.fit_init | seen
    trainer.fit_sum.zero_()
    trainer.fit_cnt.zero_()

def evolve_followers(trainer) -> bool:
    """
    Selection on the WINDOW of finished episodes (shaped success score). Every follower needs MIN_EPISODES_PER_LATENT
    episodes. The worst EVO_REPLACE_FRAC of the followers are replaced, but only those that are EVO_Z standard
    errors worse than the elite mean (the old spread threshold fired on noise). Children: uniform crossover of two
    elites + Gaussian mutation, pushed away from the other followers when too close (PHI_MIN_DIST); the reward style
    genes are crossed and mutated the same way. Survivors keep half of their window, replaced latents start fresh.
    At the final curriculum stage, follower replacement can be frozen independently of master promotion.
    """
    K = trainer.population_size
    trainer.last_evo_replaced = 0
    trainer.last_evo_spacing_skips = 0
    if not trainer.use_evolution or K < 4 or trainer.follower_replacement_frozen:
        return False
    cnt = trainer.win_cnt[1:]
    if bool((cnt < MIN_EPISODES_PER_LATENT).any()):
        return False                                    # Wait for enough episodes per follower.
    mean = trainer.win_sum[1:] / cnt
    var = (trainer.win_sq[1:] / cnt - mean ** 2).clamp(min=0.0)
    se = torch.sqrt(var / cnt)
    nfol = K - 1
    n_replace = int(min(nfol - 2, max(1, round(EVO_REPLACE_FRAC * nfol))))
    order = torch.argsort(mean, descending=True)        # follower indices (0-based), best first
    elites, weak = order[:nfol - n_replace], order[nfol - n_replace:]
    el_mean = float(mean[elites].mean())
    el_se = math.sqrt(float((se[elites] ** 2).sum())) / len(elites)
    replace = [int(w) for w in weak
               if el_mean - float(mean[w]) > EVO_Z * math.sqrt(float(se[w]) ** 2 + el_se ** 2)]
    if not replace:                                      # Keep collecting and downweight the current window if needed.
        if float(cnt.min()) > EVO_MAX_WINDOW:
            trainer.win_sum *= 0.5
            trainer.win_sq *= 0.5
            trainer.win_cnt *= 0.5
        return False
    offspring = []
    with torch.no_grad():
        for w in replace:
            idx = w + 1
            others = torch.cat([trainer.phi[1:idx], trainer.phi[idx + 1:]])
            for attempt in range(6):                      # push the child away from existing followers
                pick = elites[torch.randperm(len(elites), device=elites.device)[:2]] + 1
                mask = torch.rand(trainer.latent_dim, device=DEVICE) < 0.5
                child = torch.where(mask, trainer.phi[int(pick[0])], trainer.phi[int(pick[1])])
                child = child + torch.randn_like(child) * MUTATION_STD * (1.0 + attempt)
                if float(torch.cdist(child.unsqueeze(0), others).min()) >= PHI_MIN_DIST:
                    break
            else:
                trainer.last_evo_spacing_skips += 1
                continue
            trainer.phi[idx].copy_(child)
            offspring.append((idx, pick))
        if not offspring:
            return False
        survivors = torch.ones(K, dtype=torch.bool, device=DEVICE)
        survivors[[idx for idx, _ in offspring]] = False
        retained_styles = trainer.style_z[1:][survivors[1:]]
        for idx, pick in offspring:
            if trainer.use_styles:
                parents = trainer.style_z[pick]
                zmask = torch.rand(STYLE_CANDIDATES, parents.shape[1], device=DEVICE) < 0.5
                candidates = torch.where(zmask, parents[0], parents[1])
                candidates = (candidates + torch.randn_like(candidates) * STYLE_MUTATION_STD).clamp(-1.0, 1.0)
                nearest = torch.cdist(candidates, retained_styles).amin(dim=1)
                child_style = candidates[nearest.argmax()]
                trainer.style_z[idx] = child_style
                retained_styles = torch.cat([retained_styles, child_style.unsqueeze(0)])
            trainer._reset_latent_evidence(idx)
    trainer._refresh_style_table()
    keep = torch.where(survivors, torch.full((K,), 0.5, device=DEVICE), torch.zeros(K, device=DEVICE))
    trainer.win_sum *= keep
    trainer.win_sq *= keep
    trainer.win_cnt *= keep
    trainer.last_evo_replaced = len(offspring)
    return True

def reset_latent_evidence(trainer, idx: int) -> None:
    trainer.latent_generation[idx] += 1
    trainer.fit_init[idx] = False
    trainer.fitness[idx] = 0.0
    trainer.pro_sum[idx] = trainer.pro_sq[idx] = trainer.pro_cnt[idx] = 0.0
    trainer.win_sum[idx] = trainer.win_sq[idx] = trainer.win_cnt[idx] = 0.0
    state = trainer.optimizer.state.get(trainer.phi, {})
    if "exp_avg" in state:
        state["exp_avg"][idx] = 0.0
        state["exp_avg_sq"][idx] = 0.0

def select_best_latent(trainer) -> int:
    """Index of the latent with the best smoothed fitness (the master if it is at least as good / nothing is known)."""
    K = trainer.population_size
    if K < 2 or not bool(trainer.fit_init[1:].any()):
        return 0
    f = torch.where(trainer.fit_init[1:], trainer.fitness[1:], torch.full_like(trainer.fitness[1:], -1e9))
    b = int(torch.argmax(f)) + 1
    if bool(trainer.fit_init[0]) and float(trainer.fitness[0]) >= float(f[b - 1]):
        return 0
    return b

def promote_follower(trainer) -> bool:
    """
    Nominate a follower using training fitness and validate its fleet safety
    before copying its latent and reward style into the master.
    """
    K = trainer.population_size
    trainer.last_promoted = -1
    trainer.promotion_metrics = {}
    if not trainer.use_evolution or K < 3:
        return False
    cnt = trainer.pro_cnt
    eligible = cnt >= MIN_EPISODES_PER_LATENT
    if not bool(eligible[0]) or not bool(eligible[1:].any()):
        return False
    safe_cnt = cnt.clamp_min(1)
    mean = trainer.pro_sum / safe_cnt
    var = (trainer.pro_sq / safe_cnt - mean ** 2).clamp(min=0.0)
    se = torch.sqrt(var / safe_cnt)
    b = int(mean[1:].masked_fill(~eligible[1:], -torch.inf).argmax()) + 1
    promoted = False
    evaluations = {}
    trainer.promotion_metrics["promotion/live_nominee"] = float(b)
    if float(mean[b] - mean[0]) > PROMOTE_Z * math.hypot(float(se[b]), float(se[0])):
        trainer.promotion_metrics["promotion/challenger"] = float(b)
        promoted = trainer._check_promotion_fleets(b, evaluations, "promotion")
    if promoted:
        with torch.no_grad():
            trainer.phi[0].copy_(trainer.phi[b])
            trainer.style_z[0] = trainer.style_z[b]
            trainer._reset_latent_evidence(0)
        trainer._refresh_style_table()
        trainer.last_promoted = b
        trainer.promotions += 1
    trainer.pro_sum[eligible] = 0.0
    trainer.pro_sq[eligible] = 0.0
    trainer.pro_cnt[eligible] = 0.0
    return promoted

def check_promotion_fleets(trainer, idx: int, evaluations: dict, prefix: str) -> bool:
    master_key = (0, "uniform")
    if master_key not in evaluations:
        evaluations[master_key] = trainer.evaluate_master(promotion_fleet="uniform")
    master = evaluations[master_key]
    for key in ("near_pad_pairs_per_drone_hour", "completions_per_drone_hour"):
        trainer.promotion_metrics[f"{prefix}/master_{key}"] = master[key]
    passed = True
    for fleet in ("mixed", "uniform"):
        fleet_key = (idx, fleet)
        if fleet_key not in evaluations:
            evaluations[fleet_key] = trainer.evaluate_master(phi_index=idx, promotion_fleet=fleet)
        challenger = evaluations[fleet_key]
        gains = master["_crop_near_pad_pairs"] - challenger["_crop_near_pad_pairs"]
        safer = (len(gains) > 1 and float(gains.mean())
                 > PROMOTE_Z * float(gains.std(ddof=1)) / math.sqrt(len(gains)))
        throughput_ok = challenger["completions_per_drone_hour"] >= master["completions_per_drone_hour"]
        for key in ("near_pad_pairs_per_drone_hour", "completions_per_drone_hour"):
            trainer.promotion_metrics[f"{prefix}/{fleet}_{key}"] = challenger[key]
        print(f"[{prefix}] follower {idx} {fleet} fleet | near-pad pairs/drone-hour "
              f"{master['near_pad_pairs_per_drone_hour']:.2f} -> {challenger['near_pad_pairs_per_drone_hour']:.2f} | "
              f"missions/drone-hour {master['completions_per_drone_hour']:.2f} -> "
              f"{challenger['completions_per_drone_hour']:.2f} | "
              f"safety {'pass' if safer else 'fail'}, throughput {'pass' if throughput_ok else 'fail'}")
        if not (safer and throughput_ok):
            passed = False
            break
    return passed
