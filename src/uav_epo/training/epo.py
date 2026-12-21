"""Wang et al.'s Evolutionary Policy Optimization on the modular UAV simulator.

Algorithm: https://arxiv.org/html/2503.19037v3#S4
Each gene controls a group of fleets with the simulator's neutral rewards.
"""

import argparse
import random
from contextlib import ExitStack, contextmanager
from datetime import datetime
from itertools import count
from multiprocessing import freeze_support
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .. import config
from ..envs.drone_env import MultiDroneBuildingEnv
from ..evaluation.policy_test import run_policy_test
from ..maps.sources import get_building_source
from .checkpoints import atomic_torch_save
from .rollout import _RolloutWorkers, _paper_fitness_step


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DISCOUNT = 0.99
PPO_CLIP = 0.1
OFF_POLICY_WEIGHT = 1.0
GENE_SIZE = 8


def _map_path(path):
    return path if path == "synthetic" else str(PROJECT_ROOT / path)


def map_sources(paths):
    return [get_building_source(_map_path(path)) for path in paths]


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, population):
        super().__init__()
        self.genes = nn.Parameter(0.5 * torch.randn(population, GENE_SIZE))
        self.actor = self.network(obs_dim, action_dim)
        self.critic = self.network(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.65))
        nn.init.uniform_(self.actor[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    @staticmethod
    def network(obs_dim, output_size):
        return nn.Sequential(
            nn.Linear(obs_dim + GENE_SIZE, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(), nn.Linear(64, output_size),
        )

    def policy(self, obs, gene_ids):
        return self.distribution(obs, self.genes[gene_ids])

    def distribution(self, obs, genes):
        inputs = torch.cat((obs, genes), dim=-1)
        return Normal(self.actor(inputs), self.log_std.clamp(-4, 1).exp())

    def inference_action(self, obs, genes, *, deterministic=True):
        policy = self.distribution(obs.to(genes.device), genes)
        return (policy.mean if deterministic else policy.sample()).tanh()

    def value(self, obs, gene_ids):
        inputs = torch.cat((obs, self.genes[gene_ids]), dim=-1)
        return self.critic(inputs).squeeze(-1)


@torch.no_grad()
def evaluate_fitness(model, envs, envs_per_gene, rng, *, max_attempts=3, workers=None):
    """Score each follower on the same initial fleets using full mission returns."""
    drones = envs[0].num_drones
    followers = len(model.genes) - 1
    gene_ids = torch.arange(1, followers + 1).repeat_interleave(envs_per_gene * drones)
    horizon = max(env.max_episode_steps for env in envs)
    transitions = 0
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            for _ in range(max_attempts):
                seeds = rng.integers(0, 2**32 - 1, size=envs_per_gene).tolist()
                torch.random.default_generator.manual_seed(seeds[0])
                fleet_seeds = seeds * followers
                if workers is None:
                    observations = []
                    for env, seed in zip(envs, fleet_seeds, strict=True):
                        random.seed(seed)
                        np.random.seed(seed)
                        env.reseed_noise(seed)
                        observations.append(env.reset(seed=seed)[0])
                else:
                    observations = workers.exchange("paper_fitness_reset", fleet_seeds, envs=envs)
                active = np.ones((len(envs), drones), dtype=bool)
                returns = np.zeros_like(active, dtype=np.float64)
                for _ in range(horizon):
                    policy = model.policy(torch.from_numpy(np.concatenate(observations)), gene_ids)
                    actions = policy.sample().tanh().numpy().reshape(len(envs), drones, -1)
                    interrupted = False
                    indices = np.flatnonzero(active.any(axis=1))
                    if workers is None:
                        outcomes = (_paper_fitness_step(envs[i], actions[i]) for i in indices)
                    else:
                        outcomes = workers.exchange(
                            "paper_fitness_step", actions[indices], envs=[envs[i] for i in indices]
                        )
                    for i, (obs, reward, terminated, truncated, crop_switched) in zip(indices, outcomes):
                        observations[i] = obs
                        returns[i] += np.where(active[i], reward, 0)
                        transitions += drones
                        interrupted |= bool(crop_switched and (active[i] & ~terminated).any())
                        active[i] &= ~(terminated | truncated)
                        # Process steps in flight still count when one fleet switches crops.
                        if interrupted and workers is None:
                            break
                    if interrupted:
                        break
                    if not active.any():
                        return returns.reshape(followers, -1).mean(axis=1), transitions
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return None, transitions


@torch.no_grad()
def evolve(model, optimizer, fitness, rng):
    if np.ptp(fitness) <= 0.5 * abs(np.median(fitness)):
        return False
    ranked = np.argsort(-fitness, kind="stable") + 1
    elites = ranked[:-1]
    child = ranked[-1]
    parents = rng.choice(elites, 2, replace=False)
    model.genes[child] = model.genes[parents].mean(dim=0) + 0.1 * torch.randn(GENE_SIZE)
    for moment in optimizer.state.get(model.genes, {}).values():
        if moment.shape == model.genes.shape:
            moment[child].zero_()
    return True


def three_step_targets(reward, terminated, truncated, next_value):
    horizon = len(reward) - 2
    target = next_value[2:]
    for offset in (2, 1, 0):
        window = slice(offset, offset + horizon)
        successor = torch.where(truncated[window], next_value[window], target)
        target = reward[window] + DISCOUNT * (~terminated[window]) * successor
    return target


class RolloutBuffer(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    successors: torch.Tensor

    @classmethod
    def allocate(cls, steps, population, agents_per_gene, observations, action_dim):
        shape = (steps, population, agents_per_gene)
        states = (*shape, observations.shape[-1])
        return cls(
            observations.new_empty(states),
            observations.new_empty((*shape, action_dim)),
            observations.new_empty(shape),
            observations.new_empty(shape),
            torch.empty(shape, dtype=torch.bool, device=observations.device),
            torch.empty(shape, dtype=torch.bool, device=observations.device),
            observations.new_empty(states),
        )


@torch.no_grad()
def collect(model, envs, initial_obs, gene_ids, horizon, *, workers=None):
    obs = torch.from_numpy(initial_obs)
    population = len(model.genes)
    agents_per_gene = len(gene_ids) // population
    # Keep two extra steps for the last three-step target.
    buffer = RolloutBuffer.allocate(
        horizon + 2, population, agents_per_gene, obs, model.log_std.numel()
    )
    for step in range(horizon + 2):
        policy = model.policy(obs, gene_ids)
        action = policy.sample()
        commands = action.tanh().numpy().reshape(len(envs), envs[0].num_drones, -1)
        outcomes = (
            [env.step(cmd) for env, cmd in zip(envs, commands, strict=True)]
            if workers is None else workers.exchange("paper_step", commands)
        )
        next_obs, rewards, terminated, truncated, infos = zip(*outcomes)
        transition = (
            obs,
            action,
            policy.log_prob(action).sum(dim=-1),
            torch.from_numpy(np.concatenate(rewards)) * config.REWARD_SCALE,
            torch.from_numpy(np.concatenate(terminated)),
            torch.from_numpy(np.concatenate(truncated)),
            torch.from_numpy(np.concatenate([info["final_obs"] for info in infos])),
        )
        for field, value in zip(buffer, transition, strict=True):
            field[step].copy_(value.reshape_as(field[step]))
        obs = torch.from_numpy(np.concatenate(next_obs))
    rollout_end = obs.numpy()

    observations, actions, log_probs, rewards, terminated, truncated, successors = (
        field.flatten(1, 2) for field in buffer
    )
    targets = three_step_targets(
        rewards, terminated, truncated, model.value(successors, gene_ids.expand_as(rewards))
    )
    obs, action, behavior_logp, next_obs = (
        field[:horizon].flatten(0, 1)
        for field in (observations, actions, log_probs, successors)
    )
    batch_gene_ids = gene_ids.repeat(horizon)
    targets = targets.flatten()
    advantage = targets - model.value(obs, batch_gene_ids)

    master_count = horizon * agents_per_gene
    followers = torch.where(batch_gene_ids != 0)[0]
    shared = followers[torch.randperm(len(followers))[:master_count]]
    shared_obs = obs[shared]
    shared_actions = action[shared]
    master_ids = torch.zeros(master_count, dtype=torch.long)
    master_logp = model.policy(shared_obs, master_ids).log_prob(shared_actions).sum(dim=-1)
    off_target = rewards[:horizon].flatten()[shared] + (
        DISCOUNT * (~terminated[:horizon].flatten()[shared]) * model.value(next_obs[shared], master_ids)
    )
    off_advantage = off_target - model.value(shared_obs, master_ids)
    on_policy = (obs, action, batch_gene_ids, behavior_logp, behavior_logp, targets, advantage)
    off_policy = (shared_obs, shared_actions, master_ids, behavior_logp[shared],
                  master_logp, off_target, off_advantage)
    return on_policy, off_policy, rollout_end


def losses(model, batch):
    obs, action, batch_gene_ids, behavior_logp, old_target_logp, value_target, advantage = batch
    logp = model.policy(obs, batch_gene_ids).log_prob(action).sum(dim=-1)
    # The tanh Jacobian cancels in ratios evaluated at the same sampled action.
    ratio = (logp - behavior_logp).exp()
    correction = (old_target_logp - behavior_logp).exp()
    clipped = torch.clamp(ratio, correction * (1 - PPO_CLIP), correction * (1 + PPO_CLIP))
    actor_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    critic_loss = (model.value(obs, batch_gene_ids) - value_target).square().mean()
    return actor_loss + 0.5 * critic_loss


@contextmanager
def _wandb_run(args, metadata):
    run = None
    if getattr(args, "wandb", False):
        if config.wandb is None:
            config.logger.warning("[wandb] unavailable; continuing without logging")
        else:
            tags = [tag.strip() for tag in args.tags.split(",") if tag.strip()]
            try:
                run = config.wandb.init(
                    project=args.wandb_project, entity=args.wandb_entity,
                    name=args.run_name, mode=args.wandb_mode, job_type=args.mode,
                    tags=["variant:paper-epo", *tags],
                    config={"variant": "paper-epo", **metadata},
                )
            except Exception as exc:
                config.logger.warning("[wandb] init failed (%s); continuing without logging", exc)
    try:
        yield run
    finally:
        if run is not None:
            try:
                run.finish()
            except Exception as exc:
                config.logger.warning("[wandb] finish failed (%s)", exc)


def _log_wandb(run, metrics, *, step=None):
    try:
        run.log(metrics, step=step)
    except Exception as exc:
        config.logger.warning("[wandb] metrics logging failed (%s); continuing", exc)


def _paper_model_dir():
    return PROJECT_ROOT / config.MODEL_DIR / "paper-epo"


def _new_run_dir(seed):
    root = _paper_model_dir()
    root.mkdir(parents=True, exist_ok=True)
    label = f"seed-{seed}-{datetime.now():%Y%m%d-%H%M%S}"
    for duplicate in count():
        path = root / (f"{label}-{duplicate}" if duplicate else label)
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def _latest_paper_checkpoint():
    candidates = _paper_model_dir().glob("seed-*/epo_latest.pt")
    return max(
        candidates, key=lambda path: path.stat().st_mtime_ns,
        default=PROJECT_ROOT / "epo_paper_uav.pt",
    )


def train(args, maps, env_options, resume=None):
    backend = getattr(args, "step_backend", "serial")
    save_every = getattr(args, "save_every", config.SAVE_EVERY)
    previous = resume if resume is not None else {}
    first_iteration = previous.get("iteration", 0) + 1
    last_iteration = first_iteration + args.iters - 1
    saved_env_options = {**env_options, "realism": args.realism}
    run_dir = _new_run_dir(args.seed) if args.ckpt is None else None
    output = run_dir if run_dir is not None else args.ckpt
    print(f"Paper EPO checkpoints: {output.resolve()}", flush=True)
    metadata = {
        "checkpoint_output": str(output.resolve()),
        **saved_env_options, "maps": maps, "seed": args.seed,
        "num_envs": args.num_envs, "population_size": args.population_size,
        "rollout_steps": args.rollout_steps, "iterations": args.iters,
        "fitness_metric": "mean_mission_return", "step_backend": backend,
        "start_iteration": first_iteration - 1,
    }
    if resume is not None:
        metadata["resume_checkpoint"] = str(args.resume)
    with _wandb_run(args, metadata) as run, ExitStack() as stack:
        config.set_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        fitness_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
        envs_per_gene = args.num_envs // args.population_size
        workers = None
        if backend == "process":
            worker_options = {**env_options, "geojson_paths": [_map_path(path) for path in maps]}
            workers = _RolloutWorkers(args.num_envs, args.seed, worker_options)
            stack.callback(workers.close)
            envs = workers.envs
            fitness_envs = envs[envs_per_gene:]
            observations = workers.exchange("paper_reset", [None] * len(envs))
        else:
            sources = map_sources(maps)
            fleets = []
            for _ in range(2 * args.num_envs - envs_per_gene):
                env = MultiDroneBuildingEnv(sources=sources, **env_options)
                stack.callback(env.close)
                fleets.append(env)
            envs, fitness_envs = fleets[:args.num_envs], fleets[args.num_envs:]
            observations = [env.reset()[0] for env in envs]
        obs = np.concatenate(observations)
        model = ActorCritic(envs[0].obs_dim, envs[0].action_dim, args.population_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        if resume is not None:
            dimensions = (envs[0].obs_dim, envs[0].action_dim, args.population_size)
            if dimensions != (resume["obs_dim"], resume["action_dim"], resume["population"]):
                raise ValueError("Paper EPO checkpoint does not match observation, action, or population sizes")
            model.load_state_dict(resume["model"])
            if "optimizer" in resume:
                optimizer.load_state_dict(resume["optimizer"])
            else:
                print("Warm-starting from model weights and genes with a new optimizer.", flush=True)
            if "learner_rng" in resume and args.seed == resume.get("training_seed"):
                rng_state = resume["learner_rng"]
                torch.set_rng_state(rng_state["torch"])
                rng.bit_generator.state = rng_state["evolution"]
                fitness_rng.bit_generator.state = rng_state["fitness"]
        gene_ids = torch.arange(args.population_size).repeat_interleave(
            envs_per_gene * args.num_drones
        )
        evolved_count = previous.get("genetic_updates", 0)
        fitness_steps = previous.get("fitness_transitions", 0)
        rollout_steps = previous.get("rollout_transitions", 0)
        skipped_fitness = previous.get("skipped_fitness_checks", 0)
        print(f"Training maps={maps} | fleets={args.num_envs} | drones/fleet={args.num_drones} "
              f"| genes={args.population_size} | backend={backend}", flush=True)
        for iteration in range(first_iteration, last_iteration + 1):
            fitness, transitions = evaluate_fitness(
                model, fitness_envs, envs_per_gene, fitness_rng, workers=workers
            )
            fitness_steps += transitions
            if fitness is not None:
                evolved_count += evolve(model, optimizer, fitness, rng)
            else:
                skipped_fitness += 1
            on_policy, off_policy, obs = collect(
                model, envs, obs, gene_ids, args.rollout_steps, workers=workers
            )
            for _ in range(2):
                # Multiply by the population size to sum the equal-sized gene groups' mean losses.
                loss = (
                    args.population_size * losses(model, on_policy)
                    + OFF_POLICY_WEIGHT * losses(model, off_policy)
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at iteration {iteration}")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            rollout_steps += (args.rollout_steps + 2) * len(gene_ids)
            periodic = iteration % save_every == 0
            finished = iteration == last_iteration
            if periodic or finished:
                checkpoint = {
                    "format": "paper-epo-uav",
                    "iteration": iteration,
                    "obs_dim": envs[0].obs_dim,
                    "action_dim": envs[0].action_dim,
                    "population": args.population_size,
                    "num_envs": args.num_envs,
                    "rollout_steps": args.rollout_steps,
                    "training_maps": maps,
                    "training_seed": args.seed,
                    "step_backend": backend,
                    "rollout_transitions": rollout_steps,
                    "fitness_transitions": fitness_steps,
                    "fitness_metric": "mean_mission_return",
                    "skipped_fitness_checks": skipped_fitness,
                    "genetic_updates": evolved_count,
                    "env_options": saved_env_options,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "learner_rng": {
                        "torch": torch.get_rng_state(),
                        "evolution": rng.bit_generator.state,
                        "fitness": fitness_rng.bit_generator.state,
                    },
                }
                paths = [args.ckpt]
                if run_dir is not None:
                    paths = [run_dir / "epo_latest.pt"]
                    if periodic:
                        paths.append(run_dir / f"epo_it{iteration:04d}.pt")
                    if finished:
                        paths.append(run_dir / "epo_final.pt")
                for path in paths:
                    atomic_torch_save(checkpoint, path)
                    print(f"Saved {path} at update {iteration}", flush=True)
            if run is not None:
                metrics = {
                    "train/loss": loss.item(),
                    "train/rollout_transitions": rollout_steps,
                    "train/fitness_transitions": fitness_steps,
                    "train/total_transitions": rollout_steps + fitness_steps,
                    "population/genetic_updates": evolved_count,
                    "population/skipped_fitness_checks": skipped_fitness,
                }
                if fitness is not None:
                    metrics.update({
                        f"fitness/phi_{i}": float(value)
                        for i, value in enumerate(fitness, start=1)
                    })
                _log_wandb(run, metrics, step=iteration)
            if iteration == first_iteration or iteration % 25 == 0 or iteration == last_iteration:
                fitness_label = "incomplete" if fitness is None else np.array2string(fitness, precision=2)
                print(f"Iteration {iteration:4d} | loss={loss.item():.4f} | "
                      f"genetic updates={evolved_count} | UAV transitions={rollout_steps + fitness_steps} "
                      f"(fitness={fitness_steps}) | follower returns={fitness_label} "
                      f"| skipped fitness checks={skipped_fitness}", flush=True)


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "paper-epo-uav":
        raise ValueError("Expected an epo.py checkpoint trained with the modular UAV simulator")
    return checkpoint


def evaluate_checkpoint(args):
    checkpoint = _load_checkpoint(args.ckpt)
    model = ActorCritic(checkpoint["obs_dim"], checkpoint["action_dim"], checkpoint["population"])
    model.load_state_dict(checkpoint["model"])
    paths = config.held_out_geojson_paths(
        checkpoint["training_maps"], config.TEST_GEOJSON_PATHS, args.test_maps
    )
    env_options = checkpoint["env_options"]
    metadata = {
        **env_options, "maps": paths, "seed": args.seed, "episodes": args.episodes,
        "population_size": checkpoint["population"], "checkpoint": str(args.ckpt),
        "training_seed": checkpoint.get("training_seed"), "training_maps": checkpoint["training_maps"],
    }
    env_options = {**env_options, "realism": config.make_realism(env_options["realism"])}
    with _wandb_run(args, metadata) as run, ExitStack() as stack:
        env = MultiDroneBuildingEnv(sources=map_sources(paths), **env_options)
        stack.callback(env.close)
        comparison_policy = SimpleNamespace(
            policy=model, phi=model.genes, hazard_stage=env.hazard_stage,
            act_hazards=lambda env, deterministic: None,
        )
        print(f"Evaluation maps={paths}", flush=True)
        results = run_policy_test(comparison_policy, n_episodes=args.episodes, seed=args.seed, env=env)
        if run is not None:
            _log_wandb(run, {f"eval/{key}": value for key, value in results.items() if np.isfinite(value)})


def _st_fitness():
    class Fleet:
        num_drones = max_episode_steps = 2

        def __init__(self, interrupted=False):
            self.interrupted = interrupted
            self.starts = []

        def reseed_noise(self, seed):
            pass

        def reset(self, seed=None):
            self.starts.append((seed, random.random(), np.random.random()))
            self.step_number = 0
            return np.zeros((2, 2), dtype=np.float32), {}

        def step(self, actions):
            self.step_number += 1
            first = self.step_number == 1
            switched = self.interrupted and len(self.starts) == 1
            return (
                np.zeros((2, 2), dtype=np.float32),
                np.array([3, -2] if first else [100, 1], dtype=np.float32),
                np.array([first, False]),
                np.array([False, not first or switched]),
                {"crop_switched": switched, "reached": np.array([first, False])},
            )

    model = ActorCritic(2, 1, 4)
    fleets = [Fleet(), Fleet(interrupted=True), Fleet()]
    state = torch.get_rng_state()
    python_state, numpy_state = random.getstate(), np.random.get_state()
    np.testing.assert_allclose(evaluate_fitness(model, fleets, 1, np.random.default_rng(42))[0], [1, 1, 1])
    assert fleets[0].starts == fleets[1].starts == fleets[2].starts
    assert len(fleets[0].starts) == 2
    assert torch.equal(torch.get_rng_state(), state)
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    failed = [Fleet(), Fleet(interrupted=True), Fleet()]
    scores, transitions = evaluate_fitness(model, failed, 1, np.random.default_rng(42), max_attempts=1)
    assert scores is None and transitions > 0
    optimizer = torch.optim.Adam(model.parameters())
    assert not evolve(model, optimizer, np.full(3, -2.0), np.random.default_rng(42))
    assert evolve(model, optimizer, np.array([-1.0, -2.0, -4.0]), np.random.default_rng(42))


def _st_rollout_buffer():
    class Fleet:
        num_drones = 2

        def __init__(self, value):
            self.value = value

        def step(self, actions):
            next_obs = np.full((2, 1), self.value, dtype=np.float32)
            return (
                next_obs, np.ones(2, dtype=np.float32),
                np.zeros(2, dtype=bool), np.ones(2, dtype=bool),
                {"final_obs": next_obs + 10},
            )

    model = ActorCritic(1, 1, 4)
    model.value = lambda obs, gene_ids: obs.squeeze(-1) + gene_ids
    observations = torch.zeros(8, 1)
    buffer = RolloutBuffer.allocate(4, 4, 2, observations, 1)
    assert buffer.observations.shape == (4, 4, 2, 1)
    gene_ids = torch.arange(4).repeat_interleave(2)
    initial = np.repeat(np.arange(4, dtype=np.float32), 2).reshape(-1, 1)
    on, off, end = collect(model, [Fleet(i) for i in range(4)], initial, gene_ids, 2)
    torch.testing.assert_close(on[0].squeeze(-1).long(), on[2])
    torch.testing.assert_close(on[5], config.REWARD_SCALE + DISCOUNT * (on[0].squeeze(-1) + 10 + on[2]))
    assert len(off[0]) == 4 and bool((off[0] > 0).all()) and not bool(off[2].any())
    torch.testing.assert_close(off[5], config.REWARD_SCALE + DISCOUNT * (off[0].squeeze(-1) + 10))
    torch.testing.assert_close(off[4], model.policy(off[0], off[2]).log_prob(off[1]).sum(dim=-1))
    np.testing.assert_array_equal(end, initial)


def selftest():
    _st_fitness()
    _st_rollout_buffer()
    reward = torch.tensor([[1.0, 1.0], [2.0, 2.0], [10.0, 10.0], [20.0, 20.0]])
    terminated = torch.tensor([[False, False], [True, False], [False, False], [False, False]])
    truncated = torch.tensor([[False, False], [False, True], [False, False], [False, False]])
    target = three_step_targets(reward, terminated, truncated, torch.full_like(reward, 5))
    partial = torch.tensor([2.0, 2.0 + 5 * DISCOUNT])
    torch.testing.assert_close(target, torch.stack((1 + DISCOUNT * partial, partial)))
    model = ActorCritic(2, 1, 4)
    before = model.genes.detach().clone()
    optimizer = torch.optim.Adam(model.parameters())
    rng = np.random.default_rng(42)
    assert not evolve(model, optimizer, np.zeros(3), rng)
    assert evolve(model, optimizer, np.array([1.0, 0.9, 0.2]), rng)
    torch.testing.assert_close(model.genes[:3], before[:3])
    assert not torch.equal(model.genes[3], before[3])
    print("Matched fitness, rollout buffers, return targets, and elite preservation passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "eval", "selftest"), default="train")
    parser.add_argument("--iters", type=int, default=250, help="number of additional training updates")
    parser.add_argument("--maps", help="maps for the selected mode (comma-separated)")
    parser.add_argument("--test-maps", help="evaluation maps (comma-separated)")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--num-drones", type=int)
    parser.add_argument("--population-size", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--step-backend", choices=("serial", "process"),
                        help="simulator backend for training and fitness (new runs default to serial)")
    parser.add_argument("--hazards", choices=("off", "scripted"))
    parser.add_argument("--pedestrians", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--realism", choices=("off", "on"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ckpt", type=Path, help="override training output file or evaluation checkpoint")
    parser.add_argument("--resume", type=Path, help="paper EPO checkpoint to continue training")
    parser.add_argument("--save-every", type=int, default=config.SAVE_EVERY,
                        help="checkpoint interval in updates (default: %(default)s)")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--wandb-project", default=config.WANDB_PROJECT)
    parser.add_argument("--wandb-entity", default=config.WANDB_ENTITY)
    parser.add_argument("--wandb-mode", default=config.WANDB_MODE, choices=("online", "offline", "disabled"))
    parser.add_argument("--run-name", default=config.WANDB_RUN_NAME)
    parser.add_argument("--tags", default=",".join(config.WANDB_TAGS), help="comma-separated W&B tags")
    args = parser.parse_args()
    if args.resume is not None and args.mode != "train":
        parser.error("--resume is only available in train mode")
    resume = _load_checkpoint(args.resume) if args.resume is not None else None
    saved = resume if resume is not None else {}
    if args.mode == "eval" and args.ckpt is None:
        args.ckpt = _latest_paper_checkpoint()
    if args.seed is None:
        args.seed = 1000 if args.mode == "eval" else saved.get("training_seed", 0)
    if min(args.iters, args.episodes, args.save_every) < 1:
        parser.error("counts must be positive")
    if not 0 <= args.seed < 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967294")
    maps = [path.strip() for path in (args.maps or "").split(",") if path.strip()]
    torch.set_num_threads(1)
    if args.mode == "train":
        env = saved.get("env_options", {})
        defaults = {
            "population_size": saved.get("population", config.POPULATION_SIZE),
            "num_envs": saved.get("num_envs", config.NUM_ENVS),
            "num_drones": env.get("num_drones", config.NUM_DRONES),
            "rollout_steps": saved.get("rollout_steps", config.ROLLOUT_STEPS),
            "step_backend": saved.get("step_backend", "serial"),
            "hazards": env.get("hazard_mode", "off"),
            "pedestrians": env.get("pedestrian_hazards", False),
            "realism": env.get("realism", "off"),
        }
        if resume is not None and "num_envs" not in saved and defaults["num_envs"] % saved["population"]:
            defaults["num_envs"] = saved["population"]
        for name, value in defaults.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        if min(args.num_envs, args.num_drones, args.rollout_steps) < 1:
            parser.error("counts must be positive")
        if args.population_size < 4 or args.num_envs % args.population_size:
            parser.error("--population-size must be at least 4 and divide --num-envs")
        if resume is not None and args.population_size != resume["population"]:
            parser.error("--population-size must match the resumed checkpoint")
        train(args, config.normalize_geojson_paths(maps or saved.get("training_maps")), dict(
            num_drones=args.num_drones, hazard_mode=args.hazards,
            pedestrian_hazards=args.pedestrians, realism=config.make_realism(args.realism),
        ), resume=resume)
    elif args.mode == "eval":
        args.test_maps = [
            path.strip() for path in (args.test_maps or "").split(",") if path.strip()
        ] or maps or None
        evaluate_checkpoint(args)
    else:
        selftest()


if __name__ == "__main__":
    freeze_support()
    main()
