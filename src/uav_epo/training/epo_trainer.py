"""PPO and EPO trainer and training entry points."""


from collections import Counter
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any
from typing import Literal
import random
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config
from ..agents.hazard_policy import HazardActorCritic
from ..agents.policy import LatentActorCritic
from ..config import (
    CURR_END_DIST,
    CURR_START_DIST,
    DEVICE,
    DIV_BATCH,
    DIV_COEF,
    DIV_TARGET,
    DT,
    ENTROPY_COEF,
    EPO_DEPARTURE_CROSSING_PROB,
    EVAL_CROPS,
    EVAL_EVERY,
    EVAL_GEOJSON_PATHS,
    EVAL_SEED,
    EVAL_SMOOTH,
    EVAL_STEPS,
    EVOLUTION_INTERVAL,
    FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM,
    HIST_EVERY,
    IMAGE_EVERY,
    LATENT_DIM,
    LOG_STD_MAX,
    LOG_STD_MIN,
    LR,
    LR_FINAL_FRACTION,
    MASTER_PROB,
    MAX_GRAD_NORM,
    MAX_GRAD_NORM_CRITIC,
    MINIBATCH_SIZE,
    MIN_GOAL_DIST,
    MODEL_DIR,
    NUM_DRONES,
    NUM_ENVS,
    OFF_POLICY_LAMBDA,
    PHI_INIT_STD,
    PHI_LR_FACTOR,
    POPULATION_SIZE,
    PPO_CLIP,
    PPO_EPOCHS,
    PROMOTE_INTERVAL,
    REWARD_SCALE,
    ROLLOUT_STEPS,
    Realism,
    SAVE_EVERY,
    STYLE_NEUTRAL_Z,
    TARGET_KL,
    USE_DIVERSITY,
    USE_OFF_POLICY,
    USE_PROMOTION,
    USE_STYLES,
    USE_WANDB,
    VALUE_COEF,
    VARIANTS,
    WANDB_ENTITY,
    WANDB_MODE,
    WANDB_PROJECT,
    WANDB_RUN_NAME,
    WANDB_TAGS,
    WANDB_WATCH_GRADIENTS,
    _wandb_active,
    checkpoint_pedestrian_hazards,
    collect_hyperparameters,
    held_out_geojson_paths,
    logger,
    normalize_geojson_paths,
    set_seed,
    wandb,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..envs.rewards import style_from_z
from ..maps.sources import _RolloutMapStore, get_building_source, make_synthetic_source
from ..visualization.plots import plot_eval_topdown
from .checkpoints import (
    _checkpoint_realism,
    _torch_load,
    restore_fitness,
    resume_training,
    save_checkpoint,
    save_history_csv,
)
from .curriculum import advance_hazard_curriculum, advance_mission_curriculum, configure_curriculum
from .evolution import (
    check_promotion_fleets,
    evolve_followers,
    promote_follower,
    reset_latent_evidence,
    select_best_latent,
    update_fitness,
)
from .rollout import (
    TransitionBatch,
    _RolloutWorkers,
    _configure_rollout_env,
    collect_rollout,
    make_hazard_batches,
)

class EPOSelfPlayTrainer:
    """
    Train the UAV policy population and optional bird and pedestrian PPO policies.

    UAVs share an actor-critic conditioned on population latents. Each UAV
    retains one latent for its episode; follower latents evolve while the
    master remains fixed. Hazard policies have separate actor-critics,
    optimizers, rollout batches, and a curriculum independent of UAV distance.
    """

    def __init__(
        self,
        envs: list[MultiDroneBuildingEnv],
        population_size: int = POPULATION_SIZE,
        latent_dim: int = LATENT_DIM,
        lr: float = LR,
        rollout_steps: int = ROLLOUT_STEPS,
        use_wandb: bool = USE_WANDB,
        wandb_project: str = WANDB_PROJECT,
        wandb_run_name: str | None = WANDB_RUN_NAME,
        wandb_entity: str | None = WANDB_ENTITY,
        wandb_mode: str | None = WANDB_MODE,
        wandb_tags: list[str] | None = None,
        seed: int | None = None,
        use_styles: bool = USE_STYLES,
        use_evolution: bool = True,
        use_diversity: bool = USE_DIVERSITY,
        rollout_workers: _RolloutWorkers | None = None,
        pairwise_diversity: bool = False,
    ) -> None:
        self.seed = seed
        self.envs = envs
        self.rollout_workers = rollout_workers
        self.hazard_mode = envs[0].hazard_mode
        self.realism = envs[0].realism
        self.real_scale = 1.0
        self.num_envs = len(envs)
        self.num_drones = envs[0].num_drones
        self.num_agents = self.num_envs * self.num_drones
        self.obs_dim = envs[0].obs_dim
        self.action_dim = envs[0].action_dim
        self.population_size = int(population_size)
        self.latent_dim = int(latent_dim)
        self.lr = float(lr)
        self.rollout_steps = int(rollout_steps)
        self.use_wandb = bool(use_wandb)
        self.iteration = 0
        self.total_iterations = 1
        self.hazard_stage = 1 if self.hazard_mode != "off" else 0
        self.hazard_stage_start_iter = 0
        for env in self.envs:
            env.hazard_stage = self.hazard_stage
            if self.hazard_mode == "ppo" and rollout_workers is None:
                env._reset_hazards()

        self.policy = LatentActorCritic(self.obs_dim, self.action_dim, self.latent_dim).to(DEVICE)
        self.hazard_policies = nn.ModuleDict()
        if self.hazard_mode == "ppo":
            self.hazard_policies["bird"] = HazardActorCritic().to(DEVICE)
            if envs[0].hazard_counts_for_stage(1)[1] > 0:
                self.hazard_policies["pedestrian"] = HazardActorCritic().to(DEVICE)
        self.hazard_optimizers = {kind: torch.optim.Adam(policy.parameters(), lr=self.lr, eps=1e-5)
                                  for kind, policy in self.hazard_policies.items()}
        self.hazard_batches: dict[str, dict[str, torch.Tensor] | None] = {"bird": None, "pedestrian": None}
        self.phi = nn.Parameter(torch.randn(self.population_size, self.latent_dim, device=DEVICE) * PHI_INIT_STD,
                                requires_grad=PHI_LR_FACTOR > 0.0)           # normally moved by evolution only
        # actor side (incl. log_std and phi) and critic are clipped separately: a large critic gradient
        # (value loss) must not shrink the policy-gradient step
        phi_trainable = PHI_LR_FACTOR > 0.0
        self.actor_params = list(self.policy.actor.parameters()) + [self.policy.log_std] + ([self.phi] if phi_trainable else [])
        self.critic_params = list(self.policy.critic.parameters())
        self.params = self.actor_params + self.critic_params
        groups = [{"params": [p for p in self.params if p is not self.phi], "lr_scale": 1.0}]
        if phi_trainable:
            groups.append({"params": [self.phi], "lr_scale": PHI_LR_FACTOR})
        self.optimizer = torch.optim.Adam(groups, lr=self.lr, eps=1e-5)

        self.fitness = torch.zeros(self.population_size, device=DEVICE)
        self.fit_init = torch.zeros(self.population_size, dtype=torch.bool, device=DEVICE)
        self.fit_sum = torch.zeros(self.population_size, device=DEVICE)
        self.fit_cnt = torch.zeros(self.population_size, device=DEVICE)
        # selection window: finished episodes since the last evolution check (success score or return)
        self.win_sum = torch.zeros(self.population_size, device=DEVICE)
        self.win_cnt = torch.zeros(self.population_size, device=DEVICE)
        self.win_sq = torch.zeros(self.population_size, device=DEVICE)        # sum of squared scores (standard errors)
        # promotion window (longer than the selection window): master vs best follower
        self.pro_sum = torch.zeros(self.population_size, device=DEVICE)
        self.pro_sq = torch.zeros(self.population_size, device=DEVICE)
        self.pro_cnt = torch.zeros(self.population_size, device=DEVICE)
        self.eval_phi = 0                                                     # latent used by the benchmark / test / viz functions
        self.last_evo_replaced = 0
        self.last_evo_spacing_skips = 0
        self.last_promoted = -1
        self.promotions = 0
        # Reward-style genes evolve with phi. The master starts with neutral genes.
        self.use_styles = bool(use_styles) and self.population_size > 1
        self.use_evolution = bool(use_evolution) and self.population_size > 3
        self.use_diversity = bool(use_diversity) and self.population_size > 2
        self.pairwise_diversity = bool(pairwise_diversity) and self.use_diversity
        self.encounter_obs: torch.Tensor | None = None
        self.style_z = torch.tensor(STYLE_NEUTRAL_Z, dtype=torch.float32).repeat(self.population_size, 1).to(DEVICE)
        if self.use_styles:
            self.style_z[1:] = torch.empty(self.population_size - 1, 3, device=DEVICE).uniform_(-1.0, 1.0)
        self._refresh_style_table()
        self.curr_level = 0.0                    # performance-gated curriculum level in [0, 1] (goal distance)
        self.succ_ema: float | None = None    # smoothed train success used by the gate
        self.last_gate_iter = 0
        self.std_anneal_start: int | None = None
        self.curr_range = (MIN_GOAL_DIST, CURR_START_DIST)
        self.ceil_blend = 1.0                    # Apply the configured flight ceiling from the start.
        self.eval_env: MultiDroneBuildingEnv | None = None
        self.promotion_env: MultiDroneBuildingEnv | None = None
        self.eval_map_paths: list[str] | None = None

        # persistent rollout state (episodes continue across iterations)
        self.set_curriculum(0)
        self.cur_hazard_obs = None
        if rollout_workers is None:
            obs = [env.reset()[0] for env in self.envs]
            for env in self.envs:
                env.desync()                     # envs switch maps at different times
        else:
            obs, self.cur_hazard_obs = zip(*rollout_workers.exchange("reset", [None] * self.num_envs))
        self.cur_obs = torch.as_tensor(np.concatenate(obs, axis=0), dtype=torch.float32, device=DEVICE)
        self.cur_phi_idx = self._draw_phi(self.num_agents)
        self.latent_generation = torch.zeros_like(self.win_cnt, dtype=torch.long)
        self.mission_generation = self.latent_generation[self.cur_phi_idx]
        self.new_mission = torch.ones_like(self.cur_phi_idx, dtype=torch.bool)
        self.ep_return = torch.zeros(self.num_agents, device=DEVICE)

        self.wandb_run = None
        self.model_dir = MODEL_DIR
        self.variant = "epo" if self.use_evolution else ("ppo" if self.population_size == 1 else "latent")
        self.history_path: Path | None = None
        self.best_eval = -1.0
        self.best_saved = False
        self.eval_hist: list[tuple[bool, float]] = []   # (final curriculum stage?, eval success)
        self.evolutions = 0
        self.history: list[dict[str, float]] = []
        if self.use_wandb:
            self._init_wandb(wandb_project, wandb_run_name, wandb_entity, wandb_mode, wandb_tags)

    def _draw_phi(self, n: int) -> torch.Tensor:
        """Latent index for n new episodes: the master gets MASTER_PROB of them (it is the only evaluated policy)."""
        K = self.population_size
        if K == 1:
            return torch.zeros(n, dtype=torch.long, device=DEVICE)
        fol = torch.randint(1, K, (n,), device=DEVICE)
        is_master = torch.rand(n, device=DEVICE) < MASTER_PROB
        return torch.where(is_master, torch.zeros_like(fol), fol)

    # ---------- wandb ----------
    def _init_wandb(self, project, name, entity, mode, tags) -> None:
        if wandb is None:
            logger.warning("[wandb] not installed (pip install wandb) -> logging disabled")
            self.use_wandb = False
            return
        runtime = {
            "seed": self.seed,
            "num_envs": self.num_envs,
            "num_drones": self.num_drones,
            "num_agents": self.num_agents,
            "population_size": self.population_size,
            "latent_dim": self.latent_dim,
            "use_styles": self.use_styles,
            "use_evolution": self.use_evolution,
            "pairwise_diversity": self.pairwise_diversity,
            "rollout_steps": self.rollout_steps,
            "step_backend": "process" if self.rollout_workers else "serial",
            "samples_per_iteration": self.rollout_steps * self.num_agents,
            "realism": asdict(self.realism),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "learning_rate": self.lr,
            "policy_parameters": int(sum(p.numel() for p in self.policy.parameters())),
            "device": str(DEVICE),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "maps": [
                {"name": src.name, "n_buildings": len(src.polygons),
                 "height_median_m": float(np.median(src.heights)), "height_max_m": float(src.heights.max())}
                for src in self.envs[0].sources
            ] if self.rollout_workers is None else list(self.envs[0].env_kwargs["geojson_paths"]),
        }
        try:
            self.wandb_run = wandb.init(
                project=project, name=name, entity=entity, mode=mode,
                tags=list(tags if tags is not None else WANDB_TAGS),
                config={"hyper": collect_hyperparameters(), "runtime": runtime},
            )
        except Exception as exc:                      # Continue training if W&B initialization fails.
            logger.warning(f"[wandb] init failed ({exc}); continuing without logging")
            self.use_wandb = False
            return
        if WANDB_WATCH_GRADIENTS:
            try:
                wandb.watch(self.policy, log="all", log_freq=100)
            except Exception as exc:
                logger.warning(f"[wandb] gradient logging unavailable ({exc})")
        try:                                           # store the exact code of this run
            self.wandb_run.log_code(root=str(Path(__file__).resolve().parents[1]), include_fn=lambda f: f.endswith(".py"))
        except Exception as exc:                       # code upload is optional
            logger.warning("[wandb] could not upload the source file (%s)", exc)

    def _log_wandb_iteration(self, log: dict[str, Any], iteration: int,
                             trajectories: list[dict[str, Any]]) -> None:
        if trajectories:
            try:
                images = []
                for traj in trajectories:
                    caption = f"Crop {traj['crop_number']} | {traj['map_name']}"
                    images.append(wandb.Image(plot_eval_topdown(traj), caption=caption))
                wandb.log({**log, "eval/trajectories": images}, step=iteration)
                return
            except Exception as exc:
                logger.warning(f"[wandb] iteration {iteration}: trajectory logging failed ({exc}); retrying metrics only")
        try:
            wandb.log(log, step=iteration)
        except Exception as exc:
            logger.warning(f"[wandb] iteration {iteration}: metrics logging failed ({exc}); continuing training")

    def _log_final(self, final_path: Path) -> None:
        run = wandb.run
        run.summary["final/iteration"] = self.iteration
        run.summary["final/best_eval_success"] = self.best_eval
        run.summary["final/evolutions"] = self.evolutions
        run.summary["final/best_fitness"] = float(self.fitness.max())
        art = wandb.Artifact(
            f"epo-policy-{run.id}", type="model",
            metadata={"iteration": self.iteration, "best_eval_success": self.best_eval,
                      "population_size": self.population_size, "obs_dim": self.obs_dim},
        )
        art.add_file(str(final_path))
        best = final_path.with_name("epo_best.pt")
        if best.exists():
            art.add_file(str(best))
        run.log_artifact(art)

    # ---------- curriculum ----------
    def _refresh_style_table(self) -> None:
        genes = self.style_z.detach().cpu().numpy()
        self.style_table = style_from_z(genes, bounded_risk=self.use_styles)

    def set_curriculum(self, iteration: int) -> None:
        return configure_curriculum(self, iteration)

    def advance_curriculum(self, iteration: int, stats: dict[str, float]) -> bool:
        return advance_mission_curriculum(self, iteration, stats)

    def advance_hazard_curriculum(self, iteration: int) -> bool:
        return advance_hazard_curriculum(self, iteration)

    def _reset_rollout_hazards(self) -> None:
        if self.rollout_workers is not None:
            replies = self.rollout_workers.exchange("reset_hazards", [self.hazard_stage] * self.num_envs)
            obs, self.cur_hazard_obs = zip(*replies)
            for env in self.envs:
                env.hazard_stage = self.hazard_stage
        else:
            for env in self.envs:
                env.hazard_stage = self.hazard_stage
                env._reset_hazards()
            obs = [env._get_obs() for env in self.envs]
        self.cur_obs = torch.as_tensor(np.concatenate(obs), dtype=torch.float32, device=DEVICE)

    def close(self) -> None:
        """Release rollout worker processes, including after interruption."""
        if self.rollout_workers is not None:
            self.rollout_workers.close()

    # ---------- data collection ----------
    def collect_rollout(self) -> tuple[TransitionBatch, dict[str, float]]:
        return collect_rollout(self)

    def _make_hazard_batches(self, data: dict[str, list]) -> dict[str, dict[str, torch.Tensor] | None]:
        return make_hazard_batches(self, data)

    def update_hazards(self) -> dict[str, float]:
        metrics = {}
        for kind, batch in self.hazard_batches.items():
            if batch is None or batch["obs"].shape[0] < 2:
                continue
            adv = batch["advantages"]
            batch["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)
            policy = self.hazard_policies[kind]
            optimizer = self.hazard_optimizers[kind]
            for _ in range(PPO_EPOCHS):
                perm = torch.randperm(batch["obs"].shape[0], device=DEVICE)
                for start in range(0, len(perm), MINIBATCH_SIZE):
                    idx = perm[start:start + MINIBATCH_SIZE]
                    logp, entropy, value = policy.evaluate(batch["obs"][idx], batch["actions"][idx])
                    ratio = (logp - batch["old_log_probs"][idx]).exp()
                    pg = -torch.minimum(ratio * batch["advantages"][idx],
                                        ratio.clamp(1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * batch["advantages"][idx]).mean()
                    loss = pg + VALUE_COEF * F.mse_loss(value, batch["returns"][idx]) - ENTROPY_COEF * entropy.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
                    optimizer.step()
            metrics[f"hazard/{kind}_samples"] = float(batch["obs"].shape[0])
            metrics[f"hazard/{kind}_loss"] = float(loss.detach())
        return metrics

    @torch.no_grad()
    def act_hazards(self, env: MultiDroneBuildingEnv, deterministic: bool = True) -> np.ndarray | None:
        if env.hazard_mode != "ppo":
            return None
        return self._act_hazard_observations(env, env._hazard_observations(), env.hazard_active, deterministic)

    @torch.no_grad()
    def _act_hazard_observations(self, env, obs: np.ndarray, hazard_active: np.ndarray,
                                 deterministic: bool) -> np.ndarray:
        actions = np.zeros((env.max_hazards, 3), dtype=np.float32)
        for kind, indices in (("bird", env.bird_indices), ("pedestrian", env.pedestrian_indices)):
            active = indices[hazard_active[indices]]
            if active.size:
                tensor = torch.as_tensor(obs[active], dtype=torch.float32, device=DEVICE)
                action = self.hazard_policies[kind].inference_action(tensor, deterministic=deterministic)
                actions[active] = action.cpu().numpy()
        return actions

    def _update_fitness(self) -> None:
        return update_fitness(self)

    # ---------- PPO (+ optional EPO off-policy master term, Eq. 4) ----------
    def update(self, batch: TransitionBatch) -> dict[str, float]:
        n = batch.obs.shape[0]
        K = self.population_size
        use_off = USE_OFF_POLICY and K > 1
        if use_off:
            fol = torch.nonzero(batch.phi_idx != 0).squeeze(-1)
            use_off = fol.numel() > 0
        if use_off:
            with torch.no_grad():       # pi_1,old on follower data, frozen before any gradient step
                phi0 = self.phi[0].detach().unsqueeze(0).expand(fol.numel(), -1)
                lp_master_old, _, _ = self.policy.evaluate(batch.obs[fol], phi0, batch.actions[fol])

        logs = defaultdict(list)
        for epoch_i in range(PPO_EPOCHS):
            perm = torch.randperm(n, device=DEVICE)
            epoch_kl = []
            for s in range(0, n, MINIBATCH_SIZE):
                idx = perm[s:s + MINIBATCH_SIZE]
                logp, ent, v = self.policy.evaluate(batch.obs[idx], self.phi[batch.phi_idx[idx]], batch.actions[idx])
                log_ratio = logp - batch.old_log_probs[idx]
                ratio = log_ratio.exp()
                adv = batch.advantages[idx]
                pg = -torch.min(ratio * adv, ratio.clamp(1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * adv).mean()
                vl = F.mse_loss(v, batch.returns[idx])
                ent_m = ent.mean()
                loss = pg + VALUE_COEF * vl - ENTROPY_COEF * ent_m

                if use_off:
                    pos = torch.randint(0, fol.numel(), (min(MINIBATCH_SIZE, fol.numel()),), device=DEVICE)
                    j = fol[pos]
                    phi0 = self.phi[0].unsqueeze(0).expand(len(j), -1)
                    lp_m, _, _ = self.policy.evaluate(batch.obs[j], phi0, batch.actions[j])
                    lp_k = batch.old_log_probs[j]                      # log pi_k(a|s) at collection time
                    r = (lp_m - lp_k).clamp(-5.0, 5.0).exp()
                    mu = (lp_master_old[pos] - lp_k).clamp(-5.0, 5.0).exp()
                    a_off = batch.advantages[j]
                    clipped = torch.max(torch.min(r, mu * (1.0 + PPO_CLIP)), mu * (1.0 - PPO_CLIP))
                    off_loss = -torch.min(r * a_off, clipped * a_off).mean()
                    loss = loss + OFF_POLICY_LAMBDA * off_loss
                    logs["off_loss"].append(off_loss.detach())

                if self.use_diversity and K >= 3:
                    # keep the followers' behaviours apart on identical states (hinge: no pressure above the target)
                    o_s = batch.obs[idx[:DIV_BATCH]]
                    observations = o_s.repeat_interleave(K - 1, dim=0)
                    latents = self.phi[1:].repeat(o_s.shape[0], 1)
                    mus = self.policy.mean_action(observations, latents).reshape(o_s.shape[0], K - 1, -1)
                    pair_distances, _ = self._mean_action_pair_distances(mus)
                    d_mean = pair_distances.mean()
                    diversity_distance = pair_distances if self.pairwise_diversity else d_mean
                    div_loss = F.relu(DIV_TARGET - diversity_distance).mean()
                    loss = loss + DIV_COEF * div_loss
                    logs["div_dist"].append(d_mean.detach())
                    logs["div_loss"].append(div_loss.detach())

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.actor_params, MAX_GRAD_NORM)
                grad_norm_c = nn.utils.clip_grad_norm_(self.critic_params, MAX_GRAD_NORM_CRITIC)
                self.optimizer.step()

                kl = ((ratio - 1.0) - log_ratio).mean().detach()
                epoch_kl.append(kl)
                with torch.no_grad():
                    ret_b = batch.returns[idx]
                    logs["clip_frac"].append(((ratio - 1.0).abs() > PPO_CLIP).float().mean())
                    if ret_b.numel() > 1:
                        logs["expl_var"].append(1.0 - (ret_b - v).var() / (ret_b.var() + 1e-8))
                    logs["value_mean"].append(v.mean())
                    logs["grad_norm"].append(grad_norm.detach())
                    logs["grad_norm_critic"].append(grad_norm_c.detach())
                logs["pg"].append(pg.detach())
                logs["vl"].append(vl.detach())
                logs["ent"].append(ent_m.detach())
                logs["kl"].append(kl)
            if float(torch.stack(epoch_kl).mean()) > 1.5 * TARGET_KL:
                break
        out = {k: float(torch.stack(v).mean()) for k, v in logs.items()}
        stds = self.policy.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().clamp(max=self.policy.std_cap).detach().cpu().tolist()
        out["std"] = float(np.mean(stds))
        for i, sd in enumerate(stds):
            out[f"std_{i}"] = float(sd)
        out["epochs_run"] = epoch_i + 1
        return out

    # ---------- evolution (followers only) ----------
    @torch.no_grad()
    def latent_divergence(self, obs: torch.Tensor, n: int = 512) -> dict[str, float]:
        """
        How much does the latent change the policy on IDENTICAL states? div_master = mean distance of the followers'
        action means to the master's, div_pairwise = mean distance between followers, div_over_std = div_pairwise
        relative to the exploration std (<< 1: the latents are indistinguishable from noise), value_div = spread of the
        critic across latents. All ~0 means the network ignores phi and no population effect can exist.
        """
        K = self.population_size
        if K < 2:
            return {}
        sel = torch.randperm(obs.shape[0], device=DEVICE)[:n]
        o = obs[sel]
        mus = torch.stack([self.policy.mean_action(o, self.phi[k].unsqueeze(0).expand(o.shape[0], -1)) for k in range(K)])   # (K, n, A)
        vals = torch.stack([self.policy.value(o, self.phi[k].unsqueeze(0).expand(o.shape[0], -1)) for k in range(K)])      # (K, n)
        out = {"div_master": float((mus[1:] - mus[0:1]).norm(dim=-1).mean())}
        fol = mus[1:].permute(1, 0, 2)                                                       # (n, K-1, A)
        nf = fol.shape[1]
        if nf >= 2:
            d = torch.cdist(fol, fol)
            out["div_pairwise"] = float(d.sum(dim=(1, 2)).mean() / (nf * (nf - 1)))
        else:
            out["div_pairwise"] = out["div_master"]
        std = float(self.policy.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().clamp(max=self.policy.std_cap).mean())
        out["div_over_std"] = out["div_pairwise"] / max(std, 1e-6)
        out["value_div"] = float(vals.std(dim=0).mean())
        return out

    @staticmethod
    def _mean_action_pair_distances(actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = torch.triu_indices(actions.shape[1], actions.shape[1], offset=1, device=actions.device)
        differences = actions[:, pairs[0]] - actions[:, pairs[1]]
        return differences.norm(dim=-1).mean(dim=0), pairs

    def _fixed_encounter_observations(self) -> torch.Tensor:
        """Build fixed two-drone states for head-on, crossing, and rooftop approaches."""
        if self.encounter_obs is None:
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                random.seed(EVAL_SEED)
                np.random.seed(EVAL_SEED)
                env = MultiDroneBuildingEnv(
                    sources=[make_synthetic_source(seed=EVAL_SEED)], num_drones=2,
                    hazard_mode="scripted" if self.hazard_mode != "off" else "off", hazard_stage=0,
                )
                env.set_ceiling_blend(0.0)
                env.reset()
                xmin, xmax, ymin, ymax, _, _ = env.bounds
                center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, env.map.max_height + 10])
                pad = env.home[0].copy()
                observations = []
                for phase, target, directions in (
                    (0, center, [[1, 0, 0], [-1, 0, 0]]),
                    (0, center, [[1, 0, 0], [0, 1, 0]]),
                    (1, pad, [[1, 0, -0.5], [0, 1, -0.5]]),
                ):
                    approach = np.asarray(directions, dtype=np.float32)
                    env.mission_phase[:] = phase
                    env.goal[:] = target + (30.0 * approach if phase == 0 else 0.0)
                    if phase == 1:
                        env.station_id[:] = env.station_id[0]
                    env.vel[:] = 4.0 * approach
                    for distance in (5.0, 10.0, 20.0, 30.0):
                        env.pos[:] = target - distance * approach
                        observations.append(env._get_obs())
                self.encounter_obs = torch.as_tensor(np.concatenate(observations), device=DEVICE)
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
        return self.encounter_obs

    @torch.no_grad()
    def encounter_divergence(self) -> dict[str, float]:
        if self.population_size < 3:
            return {}
        obs = self._fixed_encounter_observations()
        actions = torch.stack([
            self.policy.mean_action(obs, phi.expand(len(obs), -1)).clamp(-1.0, 1.0)
            for phi in self.phi[1:]
        ], dim=1)
        distances, pairs = self._mean_action_pair_distances(actions)
        closest = int(distances.argmin())
        first, second = pairs[:, closest].tolist()
        return {
            "div_pairwise_min": float(distances[closest]),
            "div_pairwise_min_phi_a": first + 1,
            "div_pairwise_min_phi_b": second + 1,
        }

    @property
    def follower_replacement_frozen(self) -> bool:
        return self.use_evolution and FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM and self.curr_level >= 1.0

    def maybe_evolve(self) -> bool:
        return evolve_followers(self)

    def _reset_latent_evidence(self, idx: int) -> None:
        return reset_latent_evidence(self, idx)

    def best_latent_index(self) -> int:
        return select_best_latent(self)

    def maybe_promote(self) -> bool:
        return promote_follower(self)

    def _check_promotion_fleets(self, idx: int, evaluations: dict, prefix: str) -> bool:
        return check_promotion_fleets(self, idx, evaluations, prefix)

    # ---------- evaluation / checkpoints ----------
    @torch.no_grad()
    def _evaluate_promotion_fleet(self, steps: int, n_crops: int, phi_index: int,
                                  fleet: Literal["mixed", "uniform"]) -> dict[str, Any]:
        if steps < 1:
            raise ValueError("Fleet promotion requires at least one rollout step")
        worker = self.rollout_workers.envs[0] if self.rollout_workers is not None else None
        settings = self.curr_range, self.ceil_blend, self.real_scale, self.hazard_stage
        py_state, np_state = random.getstate(), np.random.get_state()
        sources = None
        crop_near_pad_pairs = []
        successes = 0
        try:
            if worker is None:
                if self.promotion_env is None:
                    self.promotion_env = self.envs[0].make_copy()
                env = self.promotion_env
                sources = env.sources
                _configure_rollout_env(env, *settings)
            else:
                env = worker
            phi = self.phi[phi_index:phi_index + 1]
            for crop in range(n_crops):
                seed = EVAL_SEED + n_crops + crop
                if worker is None:
                    env.sources = [sources[crop % len(sources)]]
                    random.seed(seed)
                    np.random.seed(seed)
                    env.reseed_noise(seed)
                    obs, _ = env.reset()
                else:
                    obs, _, _, hazards = worker.request("promotion_reset", (crop, seed, settings))
                fleet_phi = phi.expand(env.num_drones, -1)
                if fleet == "mixed":
                    slot = (self.iteration // PROMOTE_INTERVAL + crop) % env.num_drones
                    fleet_phi = self.phi[0:1].expand(env.num_drones, -1).clone()
                    fleet_phi[slot] = phi[0]
                near_pad_pairs = 0
                for _ in range(steps):
                    tensor = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                    actions = self.policy.mean_action(tensor, fleet_phi)
                    if worker is None:
                        obs, _, _, _, info = env.step(actions.cpu().numpy(), hazard_actions=self.act_hazards(env))
                        completed = int(np.count_nonzero(info["reached"]))
                        collisions = info["n_drone_collision_pairs_near_pad"]
                    else:
                        hazard_actions = (self._act_hazard_observations(worker, *hazards, deterministic=True)
                                          if hazards is not None else None)
                        obs, completed, collisions, hazards = worker.request(
                            "promotion_step", (actions.cpu().numpy(), hazard_actions))
                    near_pad_pairs += collisions
                    successes += completed
                crop_near_pad_pairs.append(near_pad_pairs)
        finally:
            if sources is not None:
                env.sources = sources
            random.setstate(py_state)
            np.random.set_state(np_state)
        drone_hours = n_crops * steps * env.num_drones * DT / 3600.0
        return {"_crop_near_pad_pairs": np.asarray(crop_near_pad_pairs),
                "near_pad_pairs_per_drone_hour": sum(crop_near_pad_pairs) / drone_hours,
                "completions_per_drone_hour": successes / drone_hours}

    @torch.no_grad()
    def evaluate_master(self, steps: int = EVAL_STEPS, record: bool = False, n_crops: int = EVAL_CROPS,
                        phi_index: int = 0, *, initial_missions_only: bool = False,
                        promotion_fleet: Literal["mixed", "uniform"] | None = None) -> dict[str, Any]:
        """
        Evaluate a deterministic policy on fixed-seed crops, cycling through the evaluation maps.
        The global RNG states are restored afterwards, so evaluating does not change the training randomness.
        With record=True, return the initial map and its trajectories for each seeded rollout.
        Fleet promotion uses fixed-duration rollouts on training maps, with a
        rotating challenger slot in mixed fleets. Initial-mission tests also use training maps.
        """
        n_crops = max(1, int(n_crops))
        if promotion_fleet is not None:
            return self._evaluate_promotion_fleet(steps, n_crops, phi_index, promotion_fleet)
        py_state, np_state = random.getstate(), np.random.get_state()
        phi = self.phi[phi_index:phi_index + 1]
        episodes = successes = collisions = 0
        collision_causes = defaultdict(int)
        trajectories = []
        crop_success = []
        map_stats = defaultdict(Counter)
        sources = None
        try:
            if initial_missions_only:
                if self.promotion_env is None:
                    self.promotion_env = self.envs[0].make_copy()
                env = self.promotion_env
            else:
                if self.eval_env is None:
                    eval_sources = ([get_building_source(path) for path in self.eval_map_paths]
                                    if self.eval_map_paths else None)
                    self.eval_env = self.envs[0].make_copy(sources=eval_sources)
                env = self.eval_env
            sources = env.sources
            env.hazard_stage = self.hazard_stage
            env.set_goal_range(*self.curr_range)
            env.set_mission_limit(self.curr_range[1])
            env.set_ceiling_blend(self.ceil_blend)
            env.set_realism_scale(self.real_scale)
            for c in range(n_crops):
                env.sources = [sources[c % len(sources)]]
                map_name = Path(env.sources[0].name).name
                stats = map_stats[map_name]
                stats["crops"] += 1
                seed = EVAL_SEED + (n_crops if initial_missions_only else 0) + c
                random.seed(seed)
                np.random.seed(seed)
                env.reseed_noise(seed)
                obs, _ = env.reset()
                fleet_phi = phi.expand(env.num_drones, -1)
                if initial_missions_only:
                    pending = np.ones(env.num_drones, dtype=bool)
                    initial_successes = 0
                recording = record and not initial_missions_only
                if recording:
                    buildings = list(env.map.get_building_vertices())
                    track = [env.pos.copy()]
                    goal0 = env.goal.copy()
                    first_done = np.full(env.num_drones, -1, dtype=np.int64)
                    kind = np.zeros(env.num_drones, dtype=np.int64)
                for s_i in range(steps):
                    o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                    a = self.policy.mean_action(o, fleet_phi)
                    obs, _, term, trunc, info = env.step(
                        a.cpu().numpy(), hazard_actions=self.act_hazards(env, deterministic=True))
                    done = term | trunc
                    if initial_missions_only:
                        finished = pending & done
                        initial_successes += int(np.count_nonzero(finished & info["reached"]))
                        collisions += int(np.count_nonzero(finished & info["collided"]))
                        pending &= ~done
                        if not pending.any():
                            break
                        continue
                    scored = term if info["crop_switched"] else done
                    n_done = int(scored.sum())
                    n_reached = int(info["reached"].sum())
                    episodes += n_done
                    successes += n_reached
                    collisions += int(info["collided"].sum())
                    stats["episodes"] += n_done
                    stats["completed"] += n_reached
                    stats["drone_pairs"] += info["n_drone_collision_pairs"]
                    if not info["crop_switched"]:
                        stats["timeouts"] += int(trunc.sum())
                    # Cause counts are per affected UAV episode.  A single
                    # collision can involve two drones or overlap another cause.
                    for key, mask in (
                        ("building", info["building_collision"]),
                        ("small_obstacle", info["small_obstacle_collision"]),
                        ("boundary", info["boundary_hit"]),
                        ("drone", info["drone_hit"]),
                        ("hazard", info["hazard_hit"]),
                        ("bird", info["bird_hit"]),
                        ("pedestrian", info["pedestrian_hit"]),
                    ):
                        collision_causes[key] += int(np.count_nonzero(mask))
                    collision_causes["drone_near_pad"] += int(info["n_drone_collisions_near_pad"])
                    collision_causes["drone_return"] += int(info["n_drone_collisions_return"])
                    if recording:
                        track.append(info["final_pos"].copy())
                        new = done & (first_done < 0)
                        first_done[new] = s_i + 1
                        kind[new & info["reached"]] = 1
                        kind[new & info["collided"]] = 2
                        # A map switch ends these tracks, but the evaluation continues.
                        recording = not info["crop_switched"]
                if initial_missions_only:
                    crop_success.append(initial_successes / env.num_drones)
                    episodes += env.num_drones
                elif record:
                    trajectories.append({
                        "track": np.stack(track), "goal": goal0, "first_done": first_done, "kind": kind,
                        "buildings": buildings, "map_name": map_name, "crop_number": c + 1, "phi_index": phi_index,
                    })
        finally:
            if sources is not None:
                env.sources = sources
            random.setstate(py_state)
            np.random.set_state(np_state)
        if initial_missions_only:
            return {"_crop_success": np.asarray(crop_success), "eval_success": float(np.mean(crop_success)),
                    "eval_collision": collisions / episodes, "eval_episodes": episodes}
        e = max(1, episodes)
        out: dict[str, Any] = {"eval_success": successes / e, "eval_collision": collisions / e,
                               "eval_episodes": episodes, "eval_crops": n_crops}
        for name, stats in map_stats.items():
            prefix = f"map/{name}"
            drone_hours = stats["crops"] * steps * env.num_drones * DT / 3600.0
            out[f"{prefix}/crops"] = stats["crops"]
            out[f"{prefix}/episodes"] = stats["episodes"]
            out[f"{prefix}/success"] = stats["completed"] / max(1, stats["episodes"])
            out[f"{prefix}/timeouts"] = stats["timeouts"]
            out[f"{prefix}/drone_pairs_per_drone_hour"] = stats["drone_pairs"] / max(drone_hours, 1e-12)
        for cause, count in collision_causes.items():
            out[f"eval_collision_{cause}"] = count / e
        if trajectories:
            out["_trajectories"] = trajectories
        return out

    def _restore_fitness(self, checkpoint: dict[str, Any]) -> None:
        return restore_fitness(self, checkpoint)

    def resume_from(self, path: str) -> None:
        return resume_training(self, path)

    def save(self, tag: str = "latest") -> Path:
        return save_checkpoint(self, tag)

    def save_history_csv(self, path: Path | None = None) -> Path | None:
        return save_history_csv(self, path)

    def _evaluate_training_iteration(self, iteration: int, log: dict[str, Any]) -> tuple[str, list]:
        """Record scheduled evaluation metrics and save an improved checkpoint."""
        eval_str = ""
        trajectories = []
        if iteration % EVAL_EVERY == 0 or iteration == 1:
            log.update({f"population/{k}": v for k, v in self.encounter_divergence().items()})
            want_img = self.use_wandb and IMAGE_EVERY > 0 and (iteration % IMAGE_EVERY == 0 or iteration == 1)
            ev = self.evaluate_master(record=want_img)
            trajectories = ev.pop("_trajectories", [])
            log.update({f"eval/{k.replace('eval_', '')}": v for k, v in ev.items()})   # eval/success, eval/collision, eval/episodes
            eval_str = f" | EVAL succ={ev['eval_success']:.2f} coll={ev['eval_collision']:.2f}"
            if ev["eval_episodes"] > 0:
                at_final_distance = self.curr_range[1] >= CURR_END_DIST
                self.eval_hist.append((at_final_distance, ev["eval_success"]))
                log["eval/success_smooth"] = float(np.mean([score for _, score in self.eval_hist[-EVAL_SMOOTH:]]))
                final_scores = [score for is_final, score in self.eval_hist if is_final][-EVAL_SMOOTH:]
                if at_final_distance and final_scores:
                    score = float(np.mean(final_scores))
                    if score > self.best_eval:
                        self.best_eval = score
                        self.best_saved = True
                        self.save("best")
            log["eval/best_success"] = self.best_eval
        return eval_str, trajectories

    # ---------- main loop ----------
    def _iteration_log(self, it: int, stats: dict[str, float], metrics: dict[str, float], *, lr: float,
                       advanced: bool, hazard_advanced: bool, evolved: bool, promotion_due: bool,
                       div_stats: dict[str, float], t_collect: float, t_update: float) -> tuple[dict[str, Any], np.ndarray]:
        """Scalar metrics of one training iteration, and the per-latent fitness they were computed from."""
        K = self.population_size
        eps = max(1.0, stats.get("episodes", 0.0))
        fit = self.fitness.detach().cpu().numpy()
        fit_ok = self.fit_init.detach().cpu().numpy()
        target_birds, target_pedestrians = self.envs[0].hazard_counts_for_stage()
        log: dict[str, Any] = {
            # training outcome
            "train/iteration": it,
            "train/success_rate": stats.get("successes", 0.0) / eps,
            "train/collision_rate": stats.get("collisions", 0.0) / eps,
            "train/episode_return": stats.get("ret_sum", 0.0) / eps,
            "train/episodes": stats.get("episodes", 0.0),
            "train/forced_truncations": stats.get("forced_truncations", 0.0),
            "train/curriculum_level": self.curr_level,
            "train/curriculum_advanced": float(advanced),
            "train/succ_ema": float(self.succ_ema) if self.succ_ema is not None else 0.0,
            "train/goal_max_dist": self.curr_range[1],  # same value as mission_max_dist, kept for existing analysis scripts
            "train/mission_max_dist": self.curr_range[1],
            "train/lr": lr,
            "train/realism_scale": self.real_scale,
            "train/hazard_stage": float(self.hazard_stage),
            "train/hazard_curriculum_advanced": float(hazard_advanced),
            "hazards/mean_active_birds": stats.get("active_birds", 0.0) / max(1, self.rollout_steps),
            "hazards/mean_active_pedestrians": stats.get("active_pedestrians", 0.0) / max(1, self.rollout_steps),
            "hazards/target_birds_per_env": float(target_birds),
            "hazards/target_pedestrians_per_env": float(target_pedestrians),
            # collisions by cause (per finished episode)
            "collisions/building": stats.get("col_building", 0.0) / eps,
            "collisions/small_obstacle": stats.get("col_small_obstacle", 0.0) / eps,
            "collisions/boundary": stats.get("col_boundary", 0.0) / eps,
            "collisions/lateral": stats.get("col_lateral", 0.0) / eps,
            "collisions/ground": stats.get("col_ground", 0.0) / eps,
            "collisions/ceiling": stats.get("col_ceiling", 0.0) / eps,
            "collisions/drone": stats.get("col_drone", 0.0) / eps,
            "collisions/hazard": stats.get("col_hazard", 0.0) / eps,
            "collisions/bird": stats.get("col_bird", 0.0) / eps,
            "collisions/pedestrian": stats.get("col_pedestrian", 0.0) / eps,
            "safety/hazard_near_misses_per_episode": stats.get("near_hazard", 0.0) / eps,
            "safety/bird_near_misses_per_episode": stats.get("near_bird", 0.0) / eps,
            "safety/pedestrian_near_misses_per_episode": stats.get("near_pedestrian", 0.0) / eps,
            "collisions/drone_near_pad": stats.get("col_drone_near_pad", 0.0) / eps,
            "collisions/drone_return_phase": stats.get("col_drone_return", 0.0) / eps,
            "pads/mean_queued_drones": stats.get("pad_queued", 0.0),
            "pads/active_approaches": stats.get("pad_approaches", 0.0),
            "collisions/drone_pairs_per_episode": stats.get("collision_pairs", 0.0) / eps,
            "safety/near_miss_pairs_per_episode": stats.get("near_miss_pairs", 0.0) / eps,
            "safety/well_clear_pairs_per_episode": stats.get("well_clear_pairs", 0.0) / eps,
            # environment
            "uav/mean_speed": stats.get("speed", 0.0),
            "uav/mean_distance_to_goal": stats.get("dist", 0.0),
            "uav/mean_clearance": stats.get("clearance", 0.0),
            "uav/mean_action_abs": stats.get("act_abs", 0.0),
            "uav/mean_altitude": stats.get("alt", 0.0),
            "uav/mean_ceiling": stats.get("ceiling", 0.0),
            "uav/mean_agl": stats.get("agl", 0.0),
            "uav/mean_pos_err": stats.get("pos_err", 0.0),
            "uav/mean_canyon": stats.get("canyon", 0.0),
            "uav/mean_wind": stats.get("wind", 0.0),
            "map/mean_n_tall": stats.get("n_tall", 0.0),
            "map/mean_building_height": stats.get("mean_h", 0.0),
            "uav/frac_above_roofs": stats.get("above_roofs", 0.0),
            "uav/proximity_rate": stats.get("prox_rate", 0.0),
            "uav/well_clear_rate": stats.get("well_clear_rate", 0.0),
            "uav/near_miss_rate": stats.get("near_miss_rate", 0.0),
            "uav/mean_min_drone_dist": stats.get("min_drone_dist", 0.0),
            "map/mean_crop_radius": stats.get("crop_radius", 0.0),
            # PPO
            "loss/policy": metrics.get("pg", 0.0),
            "loss/value": metrics.get("vl", 0.0),
            "loss/entropy": metrics.get("ent", 0.0),
            "ppo/kl": metrics.get("kl", 0.0),
            "ppo/clip_fraction": metrics.get("clip_frac", 0.0),
            "ppo/explained_variance": metrics.get("expl_var", 0.0),
            "ppo/value_mean": metrics.get("value_mean", 0.0) / REWARD_SCALE,      # unscaled units
            "ppo/grad_norm": metrics.get("grad_norm", 0.0),
            "ppo/grad_norm_critic": metrics.get("grad_norm_critic", 0.0),
            "ppo/epochs_run": metrics.get("epochs_run", 0),
            "policy/std": metrics.get("std", 0.0),
            "policy/std_cap": self.policy.std_cap,
            # EPO population
            "train/best_fitness": float(fit.max()),
            "train/mean_fitness": float(fit.mean()),
            "train/evolved": float(evolved),
            "population/evolutions": self.evolutions,
            "population/promotions": float(self.promotions),
            "population/replaced": float(self.last_evo_replaced if evolved else 0),
            "population/spacing_skips": float(self.last_evo_spacing_skips if it % EVOLUTION_INTERVAL == 0 else 0),
            "loss/diversity": metrics.get("div_loss", 0.0),
            "population/div_dist": metrics.get("div_dist", 0.0),
            "population/phi_norm_mean": float(self.phi.detach().norm(dim=1).mean()),
            # speed
            "time/collect_sec": t_collect,
            "time/update_sec": t_update,
        }
        log.update({f"population/{name}": value for name, value in div_stats.items()})
        if self.use_evolution:
            log["population/follower_replacement_frozen"] = float(self.follower_replacement_frozen)
        if promotion_due:
            log.update(self.promotion_metrics)
        log.update({name: value for name, value in metrics.items() if name.startswith("hazard/")})
        for k, v in stats.items():
            if k.startswith("rew/"):
                log[f"reward_terms/{k[4:]}"] = v                  # mean reward per step and agent
        for k, v in metrics.items():
            if k.startswith("std_") or k == "off_loss":
                log[f"policy/{k}" if k.startswith("std_") else "loss/off_policy"] = v
        for k in range(K):
            if fit_ok[k]:
                log[f"fitness/phi_{k}"] = float(fit[k])
        if K > 1:
            log["population/phi_pairwise_dist"] = float(torch.pdist(self.phi.detach()).mean())
        if K > 2 and fit_ok[1:].all():
            log["population/follower_fitness_spread"] = float(fit[1:].max() - fit[1:].min())
        if K > 2:
            log["population/style_spread"] = float(torch.pdist(self.style_z[1:].detach()).mean())
            log["population/window_min_episodes"] = float(self.win_cnt[1:].min())
        if it % HIST_EVERY == 0:                  # reward style (urgency, risk, preferred speed) of every latent
            for k in range(K):
                for name, v in zip(("urgency", "risk", "speed_pref"), self.style_table[k]):
                    log[f"style/phi_{k}/{name}"] = float(v)
        return log, fit

    def train(self, iterations: int = 300, render_best: bool = False) -> None:
        """Run rollout collection, policy updates, evaluation, and checkpointing."""
        self.total_iterations = int(iterations)
        K = self.population_size
        t_start = time.time()
        samples = 0
        try:
            for it in range(self.iteration + 1, iterations + 1):
                t_it = time.time()
                self.iteration = it
                self.set_curriculum(it)
                lr = self.lr * (1.0 - (1.0 - LR_FINAL_FRACTION) * (it - 1) / max(1, iterations - 1))
                for g in self.optimizer.param_groups:
                    g["lr"] = lr * g.get("lr_scale", 1.0)

                t0 = time.time()
                batch, stats = self.collect_rollout()
                t_collect = time.time() - t0
                t0 = time.time()
                metrics = self.update(batch)
                metrics.update(self.update_hazards())
                t_update = time.time() - t0
                div_stats = self.latent_divergence(batch.obs) if (it % HIST_EVERY == 0 or it == 1) else {}
                advanced = self.advance_curriculum(it, stats)       # takes effect at the start of the next iteration
                hazard_advanced = self.advance_hazard_curriculum(it)
                samples += batch.obs.shape[0]

                evolved = it % EVOLUTION_INTERVAL == 0 and self.maybe_evolve()
                self.evolutions += int(evolved)
                promotion_due = USE_PROMOTION and it % PROMOTE_INTERVAL == 0
                promoted = bool(promotion_due and self.maybe_promote())

                log, fit = self._iteration_log(
                    it, stats, metrics, lr=lr, advanced=advanced, hazard_advanced=hazard_advanced, evolved=evolved,
                    promotion_due=promotion_due, div_stats=div_stats, t_collect=t_collect, t_update=t_update)

                if self.use_wandb and it % HIST_EVERY == 0:
                    log["hist/fitness"] = wandb.Histogram(fit)
                    log["hist/phi"] = wandb.Histogram(self.phi.detach().cpu().numpy())
                    log["hist/advantage"] = wandb.Histogram(batch.advantages.detach().cpu().numpy())
                    log["hist/value_target"] = wandb.Histogram(batch.returns.detach().cpu().numpy() / REWARD_SCALE)

                eval_str, trajectories = self._evaluate_training_iteration(it, log)

                elapsed = time.time() - t_start
                log["time/iter_sec"] = time.time() - t_it
                log["time/sps"] = batch.obs.shape[0] / max(1e-9, time.time() - t_it)
                log["time/elapsed_min"] = elapsed / 60.0
                self.history.append({k: float(v) for k, v in log.items()
                                     if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)})
                if self.use_wandb:
                    self._log_wandb_iteration(log, it, trajectories)

                print(
                    f"it {it:04d} | succ={log['train/success_rate']:.2f} coll={log['train/collision_rate']:.2f} "
                    f"ret={log['train/episode_return']:7.2f} |"
                    f" mission<= {self.curr_range[1]:4.0f} m lvl={self.curr_level:.2f} "
                    f"cap={self.policy.std_cap:.2f} | "
                    f"pg={metrics.get('pg', 0):7.4f} vl={metrics.get('vl', 0):7.3f} kl={metrics.get('kl', 0):.4f} "
                    f"std={metrics.get('std', 0):.2f} |"
                    f" fit best/mean={log['train/best_fitness']:6.2f}/{log['train/mean_fitness']:6.2f}"
                    f"{' EVOLVED' if evolved else ''}{' PROMOTED' if promoted else ''}{eval_str} |"
                    f" {samples / elapsed:6.0f} sps | {elapsed / 60:5.1f} min",
                    flush=True,
                )
                self.save("latest")
                if it % 10 == 0:
                    self.save_history_csv()
                if it % SAVE_EVERY == 0:
                    self.save(f"it{it:04d}")
                if render_best:
                    self.render_master(steps=100)

            if self.population_size > 1:               # Evaluate the best follower against the master.
                b = self.best_latent_index()
                try:
                    ev0 = self.evaluate_master(phi_index=0)
                    evb = self.evaluate_master(phi_index=b) if b != 0 else ev0
                    print(f"[final] master phi_0 success {ev0['eval_success']:.3f} | best latent phi_{b} success "
                          f"{evb['eval_success']:.3f} | promotions {self.promotions}", flush=True)
                    if self.use_wandb and _wandb_active():
                        wandb.run.summary["final/master_success"] = ev0["eval_success"]
                        wandb.run.summary["final/best_latent_success"] = evb["eval_success"]
                        wandb.run.summary["final/best_latent"] = b
                except Exception as exc:               # noqa: BLE001 - never lose the model because of a diagnostic
                    print(f"[final] latent comparison failed: {exc}")
            if not self.best_saved:               # curriculum never finished: keep at least the last model as "best"
                self.save("best")
            if not (self.model_dir / "epo_latest.pt").is_file():
                self.save("latest")
            final_path = self.save("final")
            if self.use_wandb:
                try:
                    self._log_final(final_path)
                except Exception as exc:
                    logger.warning(f"[wandb] final upload failed ({exc}); checkpoint saved to {final_path}")
        finally:
            self.save_history_csv()
            if self.use_wandb and _wandb_active():
                try:
                    wandb.finish()
                except Exception as exc:
                    logger.warning(f"[wandb] finish failed ({exc})")

    @torch.no_grad()
    def render_master(self, steps: int = 200) -> None:
        env = self.envs[0].make_copy() if self.eval_env is None else self.eval_env
        env.hazard_stage = self.hazard_stage
        obs, _ = env.reset()
        for _ in range(steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
            a = self.policy.mean_action(o, self.phi[0:1].expand(o.shape[0], -1))
            obs, *_ = env.step(a.cpu().numpy(), hazard_actions=self.act_hazards(env, deterministic=True))
            env.render()

def build_trainer(
    geojson_paths: list[str] | None = None,
    num_envs: int = NUM_ENVS,
    num_drones: int = NUM_DRONES,
    population_size: int = POPULATION_SIZE,
    use_wandb: bool = USE_WANDB,
    seed: int = 0,
    wandb_project: str = WANDB_PROJECT,
    wandb_run_name: str | None = WANDB_RUN_NAME,
    wandb_entity: str | None = WANDB_ENTITY,
    wandb_mode: str | None = WANDB_MODE,
    wandb_tags: list[str] | None = None,
    variant: str = "epo",
    hazard_mode: str = "off",
    pedestrian_hazards: bool = False,
    step_backend: str = "serial",
    rollout_steps: int = ROLLOUT_STEPS,
    pairwise_diversity: bool = False,
    eval_map_paths: list[str] | None = None,
    *,
    rollout_map_store: _RolloutMapStore | None = None,
    realism: Realism | None = None,
    departure_crossing_prob: float = 0.0,
) -> EPOSelfPlayTrainer:
    """Load maps and construct the configured multi-environment trainer.

    ``variant`` selects plain PPO, latent-conditioned PPO, or full EPO. Use
    ``hazard_mode`` to disable hazards or train them jointly with the UAVs.
    """
    variant = variant.lower()
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if step_backend not in ("serial", "process"):
        raise ValueError("step_backend must be 'serial' or 'process'")
    if min(num_envs, num_drones, rollout_steps) < 1:
        raise ValueError("Environment count, UAV count and rollout size must be positive")
    use_styles, use_evolution = variant == "epo", variant == "epo"
    if variant == "ppo":
        population_size = 1
    set_seed(seed)
    paths = normalize_geojson_paths(geojson_paths)
    env_kwargs = dict(num_drones=num_drones, hazard_mode=hazard_mode, pedestrian_hazards=pedestrian_hazards,
                      realism=realism if realism is not None else config.ACTIVE_REALISM,
                      departure_crossing_prob=departure_crossing_prob if use_evolution else 0.0)
    workers = None
    if step_backend == "process":
        workers = _RolloutWorkers(num_envs, seed, dict(env_kwargs, geojson_paths=paths), rollout_map_store)
        envs = workers.envs
    else:
        sources = [get_building_source(p) for p in paths]  # shared by the local environments
        envs = [MultiDroneBuildingEnv(sources=sources, **env_kwargs) for _ in range(num_envs)]
    tags = list(wandb_tags or []) + [f"variant:{variant}"]
    try:
        trainer = EPOSelfPlayTrainer(
            envs, population_size=population_size, rollout_steps=rollout_steps, rollout_workers=workers,
            use_wandb=use_wandb, wandb_project=wandb_project, wandb_run_name=wandb_run_name,
            wandb_entity=wandb_entity, wandb_mode=wandb_mode, wandb_tags=tags, seed=seed,
            use_styles=use_styles, use_evolution=use_evolution, use_diversity=use_evolution,
            pairwise_diversity=pairwise_diversity,
        )
        trainer.variant = variant
        trainer.eval_map_paths = eval_map_paths
        return trainer
    except BaseException:
        if workers is not None:
            workers.close()
        raise

def train_epo_selfplay(
    geojson_paths: list[str] | None = None,
    iterations: int = 300,
    num_envs: int = NUM_ENVS,
    render_best: bool = False,
    use_wandb: bool = USE_WANDB,
    seed: int = 0,
    variant: str | None = None,
    resume: str | None = None,
    hazard_mode: str | None = None,
    pedestrian_hazards: bool | None = None,
    step_backend: str = "serial",
    rollout_steps: int | None = None,
    num_drones: int = NUM_DRONES,
    population_size: int | None = None,
    pairwise_diversity: bool | None = None,
    eval_map_paths: list[str] | None = None,
    realism: Realism | None = None,
    **wandb_kwargs: Any,
) -> EPOSelfPlayTrainer:
    """wandb_kwargs: wandb_project, wandb_run_name, wandb_entity, wandb_mode, wandb_tags."""
    cfg = _torch_load(resume).get("config", {}) if resume else {}
    if variant is None:
        if cfg.get("variant") in VARIANTS:
            variant = cfg["variant"]
        elif cfg.get("use_evolution"):
            variant = "epo"
        elif cfg.get("population_size") == 1:
            variant = "ppo"
        else:
            variant = "latent" if cfg.get("use_styles") is False else "epo"
    if population_size is None:
        population_size = int(cfg.get("population_size", POPULATION_SIZE))
    if rollout_steps is None:
        rollout_steps = int(cfg.get("rollout_steps", ROLLOUT_STEPS))
    if realism is None and cfg.get("realism") is not None:
        realism = _checkpoint_realism(cfg)
    if hazard_mode is None:
        hazard_mode = cfg.get("hazard_mode", "off")
    if pedestrian_hazards is None:
        pedestrian_hazards = checkpoint_pedestrian_hazards(cfg)
    if pairwise_diversity is None:
        pairwise_diversity = cfg.get("pairwise_diversity", False)
    train_paths = normalize_geojson_paths(geojson_paths)
    eval_map_paths = held_out_geojson_paths(train_paths, EVAL_GEOJSON_PATHS, eval_map_paths)
    trainer = build_trainer(train_paths, num_envs=num_envs, num_drones=num_drones, population_size=population_size,
                            use_wandb=use_wandb, seed=seed, variant=variant, hazard_mode=hazard_mode,
                            pedestrian_hazards=pedestrian_hazards, step_backend=step_backend,
                            rollout_steps=rollout_steps, pairwise_diversity=pairwise_diversity,
                            eval_map_paths=eval_map_paths, realism=realism,
                            departure_crossing_prob=EPO_DEPARTURE_CROSSING_PROB, **wandb_kwargs)
    try:
        if resume:
            trainer.resume_from(resume)
            # This continuation has its own best checkpoint and evaluation history.
            trainer.best_eval = -1.0
            trainer.best_saved = False
        run_name = wandb_kwargs.get("wandb_run_name") or getattr(trainer.wandb_run, "name", None) or variant
        label = "".join(char if char.isalnum() or char in "_-" else "-" for char in run_name)
        label = label[:48].strip("-_") or "training"
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        prefix = f"run-{label}-s{seed}-{time.strftime('%Y%m%d-%H%M%S')}-"
        trainer.model_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=MODEL_DIR))
        logger.info(f"[train] checkpoints: {trainer.model_dir.resolve()}")
        trainer.train(iterations=iterations, render_best=render_best)
    finally:
        trainer.close()
    return trainer

def sanity_check_single_drone(
    geojson_paths: list[str] | None = None, iterations: int = 100, use_wandb: bool = False, seed: int = 0,
    **wandb_kwargs: Any,
) -> EPOSelfPlayTrainer:
    """1 drone, 1 latent, no evolution: if this does not reach the goal in empty-ish crops, fix it first."""
    trainer = build_trainer(
        geojson_paths, num_envs=8, num_drones=1, population_size=1, use_wandb=use_wandb, seed=seed, **wandb_kwargs
    )
    trainer.train(iterations=iterations)
    return trainer
