"""Rollout records and process-backed simulator workers."""


from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from typing import NamedTuple
import multiprocessing as mp
import os
import random
import time
import traceback

import numpy as np
import torch

from ..config import DEVICE, FITNESS_PROGRESS_W, GAMMA, REWARD_SCALE, hazard_counts_for_fleet
from ..envs.drone_env import MultiDroneBuildingEnv
from ..maps.sources import BuildingSource, _RolloutMapStore, get_building_source
from .gae import compute_gae

class _HazardStep(NamedTuple):
    """One hazard actor's transition in one environment step."""
    env: int
    hazard: int
    obs: np.ndarray
    action: np.ndarray
    log_prob: float
    value: float
    reward: float
    done: bool
    next_obs: np.ndarray

@dataclass
class TransitionBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    phi_idx: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor

def _configure_rollout_env(env, goal_range, ceiling_blend, realism_scale, hazard_stage) -> None:
    env.set_goal_range(*goal_range)
    env.set_mission_limit(goal_range[1])
    env.set_ceiling_blend(ceiling_blend)
    env.set_realism_scale(realism_scale)
    env.hazard_stage = hazard_stage

def _paper_fitness_step(env, actions):
    obs, rewards, terminated, truncated, info = env.step(actions)
    return obs, rewards, terminated, truncated, info["crop_switched"]


def _rollout_env_worker(conn, seed, env_kwargs, map_files) -> None:
    """Own one simulator and serve ordered rollout requests over a pipe."""
    env = None
    promotion_env = None
    promotion_rng = None
    fitness_env = None
    fitness_rng = None
    try:
        random.seed(seed)
        np.random.seed(seed)
        mapped_sources = {path: _RolloutMapStore.open_source(path, directory) for path, directory in map_files.items()}
        sources = [mapped_sources[path] for path in env_kwargs["geojson_paths"]]
        env = MultiDroneBuildingEnv(sources=sources, **env_kwargs)
        env.reseed_noise(seed)
        fields = ("num_drones", "obs_dim", "action_dim", "hazard_mode", "hazard_stage",
                  "pedestrian_hazards", "hazard_stage1_total",
                  "max_hazards", "bird_indices", "pedestrian_indices", "max_episode_steps")
        conn.send((True, {key: getattr(env, key) for key in fields}))
        learned = env.hazard_mode == "ppo"
        while True:
            command, data = conn.recv()
            if command == "close":
                break
            if command == "curriculum":
                _configure_rollout_env(env, *data)
                result = None
            elif command == "reset":
                obs, _ = env.reset()
                env.desync()
                result = obs, env._hazard_observations() if learned else None
            elif command == "reset_hazards":
                env.hazard_stage = data
                env._reset_hazards()
                result = env._get_obs(), env._hazard_observations() if learned else None
            elif command == "step":
                actions, styles, hazard_actions = data
                obs, rewards, term, trunc, info = env.step(actions, style=styles, hazard_actions=hazard_actions)
                if not (trunc & ~term).any():
                    info.pop("final_obs")
                result = (obs, rewards, term, trunc, info), env._hazard_observations() if learned else None
            elif command == "paper_reset":
                result, _ = env.reset()
            elif command == "paper_step":
                obs, rewards, term, trunc, info = env.step(data)
                result = obs, rewards, term, trunc, {"final_obs": info["final_obs"]}
            elif command in ("paper_fitness_reset", "paper_fitness_step"):
                rollout_rng = random.getstate(), np.random.get_state()
                try:
                    if command == "paper_fitness_reset":
                        if fitness_env is None:
                            fitness_env = env.make_copy()
                        random.seed(data)
                        np.random.seed(data)
                        fitness_env.reseed_noise(data)
                        result, _ = fitness_env.reset(seed=data)
                    else:
                        random.setstate(fitness_rng[0])
                        np.random.set_state(fitness_rng[1])
                        result = _paper_fitness_step(fitness_env, data)
                    fitness_rng = random.getstate(), np.random.get_state()
                finally:
                    random.setstate(rollout_rng[0])
                    np.random.set_state(rollout_rng[1])
            elif command in ("promotion_reset", "promotion_step"):
                rollout_rng = random.getstate(), np.random.get_state()
                try:
                    if command == "promotion_reset":
                        crop_index, crop_seed, settings = data
                        if promotion_env is None:
                            promotion_env = env.make_copy()
                        _configure_rollout_env(promotion_env, *settings)
                        promotion_env.sources = [env.sources[crop_index % len(env.sources)]]
                        random.seed(crop_seed)
                        np.random.seed(crop_seed)
                        promotion_env.reseed_noise(crop_seed)
                        obs, _ = promotion_env.reset()
                        completed = collisions = 0
                    else:
                        random.setstate(promotion_rng[0])
                        np.random.set_state(promotion_rng[1])
                        actions, hazard_actions = data
                        obs, _, _, _, info = promotion_env.step(actions, hazard_actions=hazard_actions)
                        completed = int(np.count_nonzero(info["reached"]))
                        collisions = info["n_drone_collision_pairs_near_pad"]
                    hazards = ((promotion_env._hazard_observations(), promotion_env.hazard_active)
                               if learned else None)
                    promotion_rng = random.getstate(), np.random.get_state()
                    result = obs, completed, collisions, hazards
                finally:
                    random.setstate(rollout_rng[0])
                    np.random.set_state(rollout_rng[1])
            else:
                raise ValueError(f"Unknown rollout worker command {command!r}")
            conn.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            conn.send((False, traceback.format_exc()))
        except (EOFError, OSError):
            pass
    finally:
        if fitness_env is not None:
            fitness_env.close()
        if promotion_env is not None:
            promotion_env.close()
        if env is not None:
            env.close()
        conn.close()

class _ProcessRolloutEnv:
    """Parent-side connection and lightweight metadata for a rollout worker."""

    def __init__(self, context, index, seed, env_kwargs, map_files) -> None:
        self.index, self.env_kwargs = index, env_kwargs
        self.realism = env_kwargs["realism"]
        self.departure_crossing_prob = env_kwargs.get("departure_crossing_prob", 0.0)
        self.conn, child = context.Pipe()
        self.process = context.Process(target=_rollout_env_worker, args=(child, seed, env_kwargs, map_files),
                                       name=f"rollout-{index}", daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.conn.close()
            raise
        finally:
            child.close()

    def receive(self) -> Any:
        try:
            ok, result = self.conn.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Rollout worker {self.index} disconnected") from exc
        if not ok:
            raise RuntimeError(f"Rollout worker {self.index} failed:\n{result}")
        return result

    def request(self, command, data) -> Any:
        self.conn.send((command, data))
        return self.receive()

    @property
    def sources(self) -> list[BuildingSource]:
        return [get_building_source(path) for path in self.env_kwargs["geojson_paths"]]

    def make_copy(self, sources: list[BuildingSource] | None = None) -> MultiDroneBuildingEnv:
        """Build an independent local environment for evaluation on demand."""
        return MultiDroneBuildingEnv(sources=sources, **dict(self.env_kwargs, departure_crossing_prob=0.0))

    def hazard_counts_for_stage(self, stage=None) -> tuple[int, int]:
        if self.hazard_mode == "off":
            return 0, 0
        return hazard_counts_for_fleet(self.num_drones, self.hazard_stage if stage is None else stage,
                                       pedestrian_hazards=self.pedestrian_hazards)

class _RolloutWorkers:
    """Start independent spawn workers and exchange requests in environment order."""

    def __init__(self, num_envs, seed, env_kwargs, map_store: _RolloutMapStore | None = None) -> None:
        self.envs = []
        self._owned_map_store = _RolloutMapStore() if map_store is None else None
        if map_store is None:
            map_store = self._owned_map_store
        context = mp.get_context("spawn")
        seeds = np.random.SeedSequence(seed).generate_state(num_envs)
        settings = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS"), "1")
        settings["EPO_ROLLOUT_WORKER"] = "1"
        previous = {key: os.environ.get(key) for key in settings}
        try:
            map_files = map_store.prepare(env_kwargs["geojson_paths"])
            os.environ.update(settings)
            for i, child_seed in enumerate(seeds):
                self.envs.append(_ProcessRolloutEnv(context, i, int(child_seed) % (2**32 - 1), env_kwargs, map_files))
            for env in self.envs:
                vars(env).update(env.receive())
        except BaseException:
            self.close()
            raise
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def exchange(self, command, payloads, *, envs=None) -> list:
        selected = self.envs if envs is None else envs
        try:
            for env, payload in zip(selected, payloads, strict=True):
                env.conn.send((command, payload))
            return [env.receive() for env in selected]
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        workers, self.envs = self.envs, []
        for env in workers:
            try:
                env.conn.send(("close", None))
            except OSError:
                pass
            finally:
                env.conn.close()
        deadline = time.monotonic() + 3.0
        for env in workers:
            env.process.join(timeout=max(0.0, deadline - time.monotonic()))
            if env.process.is_alive():
                env.process.terminate()
        for env in workers:
            env.process.join()
            env.process.close()
        if self._owned_map_store is not None:
            self._owned_map_store.close()
            self._owned_map_store = None

_ROLLOUT_MEAN_STATS = {                  # averaged over environments
    "act_abs": "mean_action_abs", "clearance": "mean_clearance", "alt": "mean_altitude", "agl": "mean_agl",
    "above_roofs": "frac_above_roofs", "ceiling": "mean_ceiling", "prox_rate": "frac_in_proximity",
    "well_clear_rate": "frac_in_well_clear", "near_miss_rate": "frac_in_near_miss",
    "min_drone_dist": "mean_min_drone_dist", "active_birds": "n_active_birds",
    "active_pedestrians": "n_active_pedestrians", "pad_queued": "n_pad_queued_drones",
    "pad_approaches": "n_pad_approach_owners", "pos_err": "mean_pos_err", "canyon": "mean_canyon",
    "wind": "mean_wind",
}

_ROLLOUT_CROP_STATS = {"crop_radius": "crop_radius", "n_tall": "n_tall", "mean_h": "mean_height"}

_ROLLOUT_COUNT_STATS = {                 # summed over environments
    "collision_pairs": "n_drone_collision_pairs", "near_miss_pairs": "n_drone_near_miss_pairs",
    "well_clear_pairs": "n_well_clear_pairs", "col_building": "n_building_collisions",
    "col_small_obstacle": "n_small_obstacle_collisions", "col_boundary": "n_boundary_exits",
    "col_lateral": "n_lateral_exits", "col_ground": "n_ground_hits", "col_ceiling": "n_ceiling_hits",
    "col_drone": "n_drone_collisions", "col_hazard": "n_hazard_collisions", "near_hazard": "n_hazard_near_misses",
    "col_bird": "n_bird_collisions", "col_pedestrian": "n_pedestrian_collisions",
    "near_bird": "n_bird_near_misses", "near_pedestrian": "n_pedestrian_near_misses",
    "col_drone_near_pad": "n_drone_collisions_near_pad", "col_drone_return": "n_drone_collisions_return",
}

@torch.no_grad()
def collect_rollout(trainer) -> tuple[TransitionBatch, dict[str, float]]:
    """Collect synchronized UAV and hazard transitions for one rollout."""
    T, A = trainer.rollout_steps, trainer.num_agents
    N, E = trainer.num_drones, trainer.num_envs
    obs_buf = torch.zeros(T, A, trainer.obs_dim, device=DEVICE)
    act_buf = torch.zeros(T, A, trainer.action_dim, device=DEVICE)
    logp_buf = torch.zeros(T, A, device=DEVICE)
    val_buf = torch.zeros(T, A, device=DEVICE)
    rew_buf = torch.zeros(T, A, device=DEVICE)
    done_buf = torch.zeros(T, A, device=DEVICE)
    phi_buf = torch.zeros(T, A, dtype=torch.long, device=DEVICE)
    stats = defaultdict(float)
    hazard_data = {kind: [] for kind in ("bird", "pedestrian")}
    # A mission respawned on the last rollout step has yet to fly.
    trainer.mission_generation = torch.where(
        trainer.new_mission, trainer.latent_generation[trainer.cur_phi_idx], trainer.mission_generation)

    serial_hazard_obs = (
        [env._hazard_observations() for env in trainer.envs]
        if trainer.rollout_workers is None and trainer.hazard_mode == "ppo" else None
    )
    for t in range(T):
        obs, phi_idx = trainer.cur_obs, trainer.cur_phi_idx
        phi = trainer.phi[phi_idx]
        action, logp, value = trainer.policy.act(obs, phi)
        act_np = action.cpu().numpy()
        style_np = trainer.style_table[phi_idx.cpu().numpy()]       # reward style owned by each agent's latent

        requests, hazard_transitions = [], []
        for e, env in enumerate(trainer.envs):
            drone_slice = slice(e * N, (e + 1) * N)
            if env.hazard_mode != "ppo":
                requests.append((act_np[drone_slice], style_np[drone_slice], None))
                hazard_transitions.append(None)
                continue
            hazard_obs = (serial_hazard_obs[e] if serial_hazard_obs is not None
                          else trainer.cur_hazard_obs[e])
            hazard_actions = np.zeros((env.max_hazards, 3), dtype=np.float32)
            hazard_log_probs = np.zeros(env.max_hazards, dtype=np.float32)
            hazard_values = np.zeros(env.max_hazards, dtype=np.float32)
            active_by_kind = {
                kind: indices[hazard_obs[indices, 7] > 0]
                for kind, indices in (("bird", env.bird_indices), ("pedestrian", env.pedestrian_indices))
            }
            for kind, active_idx in active_by_kind.items():
                if active_idx.size:
                    policy_obs = torch.as_tensor(hazard_obs[active_idx], dtype=torch.float32, device=DEVICE)
                    actions, log_probs, values = trainer.hazard_policies[kind].act(policy_obs)
                    hazard_actions[active_idx] = actions.cpu().numpy()
                    hazard_log_probs[active_idx] = log_probs.cpu().numpy()
                    hazard_values[active_idx] = values.cpu().numpy()
            requests.append((act_np[drone_slice], style_np[drone_slice], hazard_actions))
            hazard_transitions.append((active_by_kind, hazard_obs, hazard_actions, hazard_log_probs, hazard_values))
        if trainer.rollout_workers is not None:
            outs, trainer.cur_hazard_obs = zip(*trainer.rollout_workers.exchange("step", requests))
        else:
            outs = [env.step(actions, style=styles, hazard_actions=hazard_actions)
                    for env, (actions, styles, hazard_actions) in zip(trainer.envs, requests, strict=True)]
        observations, rewards, terminations, truncations, step_infos = zip(*outs, strict=True)
        for e, (info, transition) in enumerate(zip(step_infos, hazard_transitions, strict=True)):
            if transition is None:
                continue
            active_by_kind, hazard_obs, hazard_actions, hazard_log_probs, hazard_values = transition
            if serial_hazard_obs is None:
                next_hazard_obs = trainer.cur_hazard_obs[e]
            else:
                next_hazard_obs = trainer.envs[e]._hazard_observations()
                serial_hazard_obs[e] = next_hazard_obs
            for kind, active_idx in active_by_kind.items():
                for hazard in active_idx:
                    hazard_data[kind].append(_HazardStep(
                        env=e, hazard=int(hazard), obs=hazard_obs[hazard].copy(),
                        action=hazard_actions[hazard].copy(), log_prob=hazard_log_probs[hazard],
                        value=hazard_values[hazard], reward=info["hazard_rewards"][hazard],
                        done=info["hazard_done"][hazard], next_obs=next_hazard_obs[hazard].copy(),
                    ))
        next_obs = np.concatenate(observations)
        rew = torch.as_tensor(np.concatenate(rewards), dtype=torch.float32, device=DEVICE)
        terminated = np.concatenate(terminations)
        truncated = np.concatenate(truncations)
        bootstrap_rows = truncated & ~terminated
        reached = np.concatenate([info["reached"] for info in step_infos])
        collided = np.concatenate([info["collided"] for info in step_infos])
        progress = np.concatenate([info["progress_frac"] for info in step_infos])
        crop_switched = np.array([info["crop_switched"] for info in step_infos], dtype=bool)
        forced_np = np.repeat(crop_switched, N) & bootstrap_rows
        stats["speed"] += float(np.mean([info["mean_speed"] for info in step_infos]))
        stats["dist"] += float(np.mean([info["mean_distance_to_goal"] for info in step_infos]))
        for info in step_infos:
            for name, v in info["reward_terms"].items():
                stats[f"rew/{name}"] += v / E
            for name, key in _ROLLOUT_MEAN_STATS.items():
                stats[name] += info[key] / E
            for name, key in _ROLLOUT_CROP_STATS.items():
                stats[name] += info["crop"][key] / E
            for name, key in _ROLLOUT_COUNT_STATS.items():
                stats[name] += info[key]

        # rewards are scaled before GAE (returns O(1-3)); fitness / logs use the unscaled rewards
        rew_store = rew * REWARD_SCALE
        if bootstrap_rows.any():
            final_obs = np.concatenate([
                info["final_obs"][rows] for info, rows in zip(step_infos, bootstrap_rows.reshape(E, N), strict=True)
                if rows.any()
            ])
            final_states = torch.as_tensor(final_obs, dtype=torch.float32, device=DEVICE)
            bootstrap_mask = torch.as_tensor(bootstrap_rows, device=DEVICE)
            rew_store[bootstrap_mask] += GAMMA * trainer.policy.value(final_states, phi[bootstrap_mask])
        done = torch.as_tensor(terminated | truncated, device=DEVICE)
        forced_t = torch.as_tensor(forced_np, device=DEVICE)

        obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
        rew_buf[t], done_buf[t], phi_buf[t] = rew_store, done.float(), phi_idx

        trainer.ep_return += rew
        if bool(done.any()):
            nat = done & ~forced_t                # natural endings only: goal, collision, own time limit
            if bool(nat.any()):
                nat_np = nat.cpu().numpy()
                stats["episodes"] += float(nat_np.sum())
                stats["successes"] += float(reached[nat_np].sum())
                stats["collisions"] += float(collided[nat_np].sum())
                stats["ret_sum"] += float(trainer.ep_return[nat].sum().item())
                fitness_done = nat & (trainer.mission_generation == trainer.latent_generation[phi_idx])
                k = phi_idx[fitness_done]
                # +1 goal, -1 collision, plus mission progress (less noisy than a pure +-1 outcome)
                score = (torch.as_tensor(reached, device=DEVICE).float()
                         - torch.as_tensor(collided, device=DEVICE).float()
                         + FITNESS_PROGRESS_W * torch.as_tensor(progress, device=DEVICE).float())[fitness_done]
                ones = torch.ones_like(score)
                trainer.fit_sum.index_add_(0, k, score)
                trainer.fit_cnt.index_add_(0, k, ones)
                trainer.win_sum.index_add_(0, k, score)
                trainer.win_cnt.index_add_(0, k, ones)
                trainer.win_sq.index_add_(0, k, score * score)
                trainer.pro_sum.index_add_(0, k, score)
                trainer.pro_sq.index_add_(0, k, score * score)
                trainer.pro_cnt.index_add_(0, k, ones)
            stats["forced_truncations"] += float(forced_t.sum().item())
            trainer.ep_return[done] = 0.0
            trainer.cur_phi_idx[done] = trainer._draw_phi(int(done.sum().item()))
            trainer.mission_generation[done] = trainer.latent_generation[trainer.cur_phi_idx[done]]
        trainer.new_mission = done
        trainer.cur_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=DEVICE)

    last_values = trainer.policy.value(trainer.cur_obs, trainer.phi[trainer.cur_phi_idx])
    returns, adv = compute_gae(rew_buf, done_buf, val_buf, last_values)
    # Use the sample standard deviation when the rollout contains multiple transitions.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8) if adv.numel() > 1 else torch.zeros_like(adv)

    batch = TransitionBatch(
        obs=obs_buf.reshape(T * A, -1),
        actions=act_buf.reshape(T * A, -1),
        old_log_probs=logp_buf.reshape(-1),
        phi_idx=phi_buf.reshape(-1),
        returns=returns.reshape(-1),
        advantages=adv.reshape(-1),
    )
    mean_keys = ("speed", "dist", "act_abs", "crop_radius", "clearance", "alt", "above_roofs", "ceiling",
                 "prox_rate", "well_clear_rate", "near_miss_rate", "min_drone_dist", "agl", "n_tall", "mean_h",
                  "pos_err", "canyon", "wind", "pad_queued", "pad_approaches")
    for name in list(stats.keys()):
        if name in mean_keys or name.startswith("rew/"):
            stats[name] /= T
    trainer._update_fitness()
    trainer.hazard_batches = trainer._make_hazard_batches(hazard_data)
    return batch, dict(stats)

def make_hazard_batches(trainer, data: dict[str, list]) -> dict[str, dict[str, torch.Tensor] | None]:
    batches = {"bird": None, "pedestrian": None}
    for kind, samples in data.items():
        if not samples:
            continue
        grouped = defaultdict(list)
        for sample in samples:
            grouped[(sample.env, sample.hazard)].append(sample)
        obs, actions, old_logp, returns_list, advantages_list = [], [], [], [], []
        for trajectory in grouped.values():
            (_, _, traj_obs, traj_actions, traj_logp, traj_values, traj_rewards,
             traj_dones, traj_next_obs) = zip(*trajectory)       # field order of _HazardStep
            obs_t = torch.as_tensor(np.asarray(traj_obs), dtype=torch.float32, device=DEVICE)
            rewards_t = torch.as_tensor(traj_rewards, dtype=torch.float32, device=DEVICE)
            values_t = torch.as_tensor(traj_values, dtype=torch.float32, device=DEVICE)
            dones_t = torch.as_tensor(traj_dones, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                next_obs_t = torch.as_tensor(np.asarray(traj_next_obs[-1]), dtype=torch.float32,
                                              device=DEVICE)[None]
                last_value = (torch.zeros(1, device=DEVICE) if traj_dones[-1]
                              else trainer.hazard_policies[kind].critic(next_obs_t).squeeze(-1))
                returns, advantages = compute_gae(rewards_t[:, None], dones_t[:, None], values_t[:, None], last_value)
            obs.extend(traj_obs)
            actions.extend(traj_actions)
            old_logp.extend(traj_logp)
            returns_list.extend(returns.squeeze(-1).cpu().tolist())
            advantages_list.extend(advantages.squeeze(-1).cpu().tolist())
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=DEVICE)
        batches[kind] = {
            "obs": obs_t,
            "actions": torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=DEVICE),
            "old_log_probs": torch.as_tensor(old_logp, dtype=torch.float32, device=DEVICE),
            "returns": torch.as_tensor(returns_list, dtype=torch.float32, device=DEVICE),
            "advantages": torch.as_tensor(advantages_list, dtype=torch.float32, device=DEVICE),
        }
    return batches
