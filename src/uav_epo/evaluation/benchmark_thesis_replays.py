"""Evaluate saved checkpoints on matched initial missions and save per-mission CSVs."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch

from ..agents.hazard_policy import HazardActorCritic
from ..agents.policy import LatentActorCritic
from ..baselines.apf import APFPlanner
from ..baselines.common import PlannerResult
from ..config import (
    ACTION_DIM,
    checkpoint_pedestrian_hazards,
    CURR_END_DIST,
    DRONE_COLLISION_DISTANCE,
    DT,
    HAZARD_OBS_DIM,
    LOCAL_DRONE_FEATURES,
    MAX_HAZARD_STAGE,
    MAX_LOCAL_DRONES,
    MIN_GOAL_DIST,
    MODEL_DIR,
    OBS_DIM,
    PAD_ZONE_RADIUS,
    Realism,
    set_seed,
    TEST_GEOJSON_PATHS,
    WELL_CLEAR_DISTANCE,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..envs.geometry import swept_pair_distances
from ..envs.rewards import style_from_z
from ..maps.sources import get_building_source
from ..visualization.fleet_replays import plot_benchmark_encounter, plot_benchmark_paths


FLEET_SIZE = 12
CITY_OFFSET = {"vancouver": 0, "helsinki": 1, "barcelona": 2}
NEIGHBORS = slice(17, 17 + MAX_LOCAL_DRONES * LOCAL_DRONE_FEATURES)
METHODS = ("ppo", "latent", "epo")
METHOD_LABELS = {"ppo": "PPO", "latent": "Latent PPO", "epo": "EPO"}
COUNTS = ("delivery", "landing", "collision", "drone_collision", "near_pad_drone_collision",
          "building_collision", "boundary_collision", "timeout")


@dataclass
class Policy:
    path: Path
    iteration: int
    actor: LatentActorCritic
    latents: torch.Tensor
    styles: np.ndarray
    realism: Realism
    obs_dim: int
    hazard_mode: str
    hazard_stage: int
    pedestrian_hazards: bool
    hazard_policies: dict


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["config"]
    mode = config.get("hazard_mode", "off")
    obs_dim = OBS_DIM + (HAZARD_OBS_DIM if mode != "off" else 0)
    if config["obs_dim"] != obs_dim:
        raise ValueError(f"Incompatible observation size in {path}")
    actor = LatentActorCritic(config["obs_dim"], config["action_dim"], config["latent_dim"]).eval()
    actor.load_state_dict(saved["policy_state_dict"])
    realism = Realism(**{k: v for k, v in (config.get("realism") or {}).items()
                             if k in Realism.__dataclass_fields__})
    styles = (style_from_z(saved["style_z"].numpy()) if "style_z" in saved
              else np.ones((len(saved["phi"]), 3), dtype=np.float32))
    pedestrian = checkpoint_pedestrian_hazards(config)
    stage = (int(np.clip(saved.get("curriculum", {}).get("hazard_stage", 1), 1, MAX_HAZARD_STAGE))
             if mode != "off" else 0)
    hazard_policies = {}
    if mode == "ppo":
        weights = saved.get("hazard_policy_state_dict") or {}
        for kind in ("bird", "pedestrian") if pedestrian else ("bird",):
            hazard = HazardActorCritic().eval()
            hazard.load_state_dict({k.removeprefix(kind + "."): v for k, v in weights.items()
                                    if k.startswith(kind + ".")})
            hazard_policies[kind] = hazard
    return Policy(path, int(saved["iteration"]), actor, saved["phi"], styles, realism,
                  obs_dim, mode, stage, pedestrian, hazard_policies)


def run_folder(root, run_name):
    folders = list(root.glob(f"run-{run_name}-*"))
    if len(folders) != 1:
        raise ValueError(f"Expected one directory for {run_name}, found {len(folders)}")
    return folders[0]


def mixed_traffic(models, slot, rotation, follower_styles):
    peers = np.flatnonzero(np.arange(FLEET_SIZE) != slot)
    styles = None
    if follower_styles:
        model = models[0]
        ids = 1 + (np.arange(len(peers)) + rotation) % (len(model.latents) - 1)
        styles = np.ones((FLEET_SIZE, 3), dtype=np.float32)
        styles[peers] = model.styles[ids]
        return [(model, peers, model.latents[ids])], styles
    groups = []
    for side, model in enumerate(models):
        indices = peers[side::2]
        ids = (np.arange(len(indices)) + rotation) % len(model.latents)
        groups.append((model, indices, model.latents[ids]))
    return groups, styles


def apf_actions(env, slot, planner, controllers):
    preferred = env.vel.copy()
    empty = np.empty((0, 3))
    for i in range(FLEET_SIZE):
        if i == slot:
            continue
        phase = int(env.mission_phase[i])
        if i not in controllers or env.agent_steps[i] == 0 or controllers[i][0] != phase:
            view = SimpleNamespace(map=env.map, home=env.home[i:i + 1],
                                   mission_phase=env.mission_phase[i:i + 1], vmax=env.vmax)
            controllers[i] = phase, planner.velocity_controller(view, env.pos[i], env.goal[i])
        nearby = np.linalg.norm(env.pos - env.pos[i], axis=1) < planner.influence_radius
        nearby[i] = False
        preferred[i] = controllers[i][1](env.pos[i], env.goal[i], (env.pos[nearby], empty))
    acceleration = (preferred - env.vel) / DT - env.drag_accel(env.vel)
    return torch.from_numpy(env.world_to_local(env.acc_to_action(acceleration)))


class TrajectoryLog:
    """Record the initial assignment of each UAV until the focal mission ends."""

    def __init__(self, state, slot, background, groups, gif=False):
        self.order = list(range(FLEET_SIZE))
        self.labels = [f"UAV {i}" for i in self.order]
        if slot is not None:
            self.order.remove(slot)
            self.order.insert(0, slot)
            self.labels = [f"{background.title()} UAV {i}" for i in range(FLEET_SIZE)]
            self.labels[slot] = "Focal UAV"
        if background == "learned":
            for policy, indices, _ in groups:
                prefix = "Latent PPO" if policy.path.parent.name.startswith("latent-") else "PPO"
                for i in indices:
                    self.labels[i] = f"{prefix} UAV {i}"
        self.paths = [[position.copy()] for position in state["pos"]]
        self.home = state["home"]
        self.delivery_steps = [None] * FLEET_SIZE
        self.landed = np.zeros(FLEET_SIZE, dtype=bool)
        self.collided = np.zeros(FLEET_SIZE, dtype=bool)
        self.done = np.zeros(FLEET_SIZE, dtype=bool)
        self.positions = [state["pos"][self.order]] if gif else None
        self.collisions = [np.zeros(FLEET_SIZE, dtype=bool)] if gif else None

    def step(self, info, terminated, truncated):
        if self.positions is not None:
            self.positions.append(info["final_pos"][self.order])
            self.collisions.append(info["collided"][self.order])
        for i in np.flatnonzero(~self.done):
            self.paths[i].append(info["final_pos"][i].copy())
            if info["delivery_reached"][i]:
                self.delivery_steps[i] = len(self.paths[i]) - 1
            self.landed[i] = info["reached"][i]
            self.collided[i] = info["collided"][i]
        self.done |= terminated | truncated

    def plot(self, env, state, out, title):
        results = []
        for i in self.order:
            path = np.asarray(self.paths[i])
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            results.append(PlannerResult(
                self.labels[i], bool(self.landed[i]), path, length, 0.0, len(path) - 1,
                float(np.linalg.norm(path[-1] - self.home[i])), not bool(self.collided[i]),
                {"delivery_index": self.delivery_steps[i]},
            ))
        # Use the initial focal targets. The live environment may have respawned
        # the focal UAV at a new pad by the time the renderer is called.
        focal = self.order[0]
        view = SimpleNamespace(
            bounds=env.bounds, map=env.map, ceiling=env.ceiling, geojson_path=env.geojson_path,
            stations=state["stations"], home=state["home"][focal:focal + 1],
            delivery_goal=state["delivery_goal"][focal:focal + 1],
        )
        plot_benchmark_paths(view, results, str(out), fleet_title=title,
                             duration_s=env.max_episode_steps * DT,
                             replay_positions=None if self.positions is None else np.asarray(self.positions),
                             replay_collisions=None if self.collisions is None else np.asarray(self.collisions))


@dataclass
class Encounter:
    pair: tuple
    assignments: tuple
    first: int
    last: int
    closest_step: int
    fraction: float
    minimum: float


class InteractionLog:
    """Group adjacent swept contacts by UAV pair and assignment."""

    def __init__(self):
        self.encounters = []
        self.latest = {}
        self.frames = []
        self.assignments = np.ones(FLEET_SIZE, dtype=int)

    def step(self, before, after, done):
        tick = len(self.frames)
        self.frames.append((before.copy(), after.copy(), self.assignments.copy()))
        distances = swept_pair_distances(before, after)
        for i, j in np.argwhere(np.triu(distances < WELL_CLEAR_DISTANCE, 1)):
            pair = int(i), int(j)
            assignments = tuple(int(self.assignments[uav]) for uav in pair)
            key = pair, assignments
            event = self.latest.get(key)
            if event is None or event.last != tick - 1:
                event = Encounter(pair, assignments, tick, tick, tick, 0.0, float("inf"))
                self.latest[key] = event
                self.encounters.append(event)
            event.last = tick
            distance = float(distances[i, j])
            if distance < event.minimum:
                delta = before[i].astype(float) - before[j]
                motion = (after[i].astype(float) - after[j]) - delta
                squared = np.dot(motion, motion)
                fraction = np.clip(-np.dot(delta, motion) / squared, 0, 1) if squared > 1e-12 else 0.0
                event.minimum = distance
                event.closest_step = tick
                event.fraction = float(fraction)
        self.assignments += done

    def clip(self, event):
        lead = max(0, event.first - round(4 / DT))
        tail = min(len(self.frames) - 1, event.last + round(2 / DT))
        agents = list(event.pair)
        assignments = np.asarray(event.assignments)
        while (self.frames[lead][2][agents] != assignments).any():
            lead += 1

        before, after, _ = self.frames[lead]
        samples = [before]
        mission_ids = [self.frames[lead][2][agents]]
        times = [lead * DT]
        closest_time = (event.closest_step + event.fraction) * DT
        for step in range(lead, tail + 1):
            before, after, active = self.frames[step]
            if step == event.closest_step and 1e-8 < event.fraction < 1 - 1e-8:
                samples.append(before + event.fraction * (after - before))
                mission_ids.append(active[agents])
                times.append(closest_time)
            samples.append(after)
            mission_ids.append(active[agents])
            times.append((step + 1) * DT)

        positions = np.asarray(samples, dtype=float)
        closest = int(np.argmin(np.abs(np.asarray(times) - closest_time)))
        # At a step boundary the position at the start of a step may be a
        # replacement, not the previous step's terminal position.
        before, after, active = self.frames[event.closest_step]
        positions[closest] = before + event.fraction * (after - before)
        mission_ids[closest] = active[agents]
        involved = positions[:, agents].copy()
        involved[np.asarray(mission_ids) != assignments] = np.nan
        return involved, np.delete(positions, agents, axis=1), times, closest

    def export(self, env, folder, identity, title, metadata):

        common = dict(metadata, event_count=len(self.encounters))
        if not self.encounters:
            return [common]
        rows = []
        for number, event in enumerate(self.encounters, 1):
            involved, traffic, times, closest = self.clip(event)
            labels = [f"UAV {uav} · mission {mission}" for uav, mission in zip(event.pair, event.assignments)]
            outcome = "collision" if event.minimum < DRONE_COLLISION_DISTANCE else "close pass"
            one_title = (f"{title}\nUAVs {event.pair[0]} and {event.pair[1]} · "
                         f"{outcome} · minimum separation {event.minimum:.2f} m")
            paths = plot_benchmark_encounter(
                env, involved, traffic, times, closest, labels, one_title,
                folder / f"{identity}-encounter-{number:02}",
            )
            rows.append(dict(common, event=number, uav_a=event.pair[0], uav_b=event.pair[1],
                             mission_a=event.assignments[0], mission_b=event.assignments[1],
                             entry_s=round(event.first * DT, 6), exit_s=round((event.last + 1) * DT, 6),
                             closest_s=round((event.closest_step + event.fraction) * DT, 6),
                             minimum_m=event.minimum, outcome=outcome,
                             **{key: path.name for key, path in paths.items()}))
        return rows


def hazard_actions(env, model):
    if not model.hazard_policies:
        return None
    observations = env._hazard_observations()
    actions = np.zeros((env.max_hazards, ACTION_DIM), dtype=np.float32)
    for kind, policy in model.hazard_policies.items():
        indices = env.bird_indices if kind == "bird" else env.pedestrian_indices
        active = indices[env.hazard_active[indices]]
        if active.size:
            actions[active] = policy.actor(torch.from_numpy(observations[active])).numpy()
    return actions


@torch.inference_mode()
def replay(env, model, state, rng, seed, slot=None, masked=False,
           groups=(), styles=None, scripted=False, trajectory=None, interactions=None):
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    env.set_state(state)
    env.steps = 0
    env.reseed_noise(seed)
    obs = env._get_obs()
    pending = np.ones(FLEET_SIZE, dtype=bool) if slot is None else np.arange(FLEET_SIZE) == slot
    scored = np.flatnonzero(pending)
    flags = {key: np.zeros(FLEET_SIZE, dtype=bool) for key in COUNTS}
    steps = np.zeros(FLEET_SIZE, dtype=int)
    lengths = np.zeros(FLEET_SIZE)
    visible_steps = background_landings = background_collisions = 0
    peers = np.flatnonzero(np.arange(FLEET_SIZE) != slot) if slot is not None else []
    planner = APFPlanner(seed=seed) if scripted else None
    controllers = {}
    for _ in range(env.max_episode_steps):
        before = env.pos.copy()
        inputs = torch.from_numpy(obs)
        if slot is None:
            actions = model.actor.mean_action(inputs, model.latents[:1].expand(FLEET_SIZE, -1))
        else:
            if scripted:
                actions = apf_actions(env, slot, planner, controllers)
            else:
                actions = torch.zeros((FLEET_SIZE, ACTION_DIM))
                for policy, indices, latents in groups:
                    actions[indices] = policy.actor.mean_action(inputs[indices, :policy.obs_dim], latents)
            ego = inputs[slot:slot + 1].clone()
            visible_steps += bool(ego[:, NEIGHBORS].any())
            if masked:
                ego[:, NEIGHBORS] = 0
            actions[slot] = model.actor.mean_action(ego, model.latents[:1])[0]
        obs, _, term, trunc, info = env.step(actions.numpy(), style=styles,
                                              hazard_actions=hazard_actions(env, model))
        if info["crop_switched"]:
            raise RuntimeError(f"Unexpected crop switch in scenario seed {seed}")
        if trajectory is not None:
            trajectory.step(info, term, trunc)
        if interactions is not None:
            interactions.step(before, info["final_pos"], term | trunc)
        near = np.linalg.norm(info["final_pos"] - state["home"], axis=1) < PAD_ZONE_RADIUS
        for key, values in zip(COUNTS, (
            info["delivery_reached"], info["reached"], info["collided"], info["drone_hit"],
            info["drone_hit"] & near, info["building_collision"], info["boundary_hit"], trunc,
        )):
            flags[key] |= pending & values
        lengths[pending] += np.linalg.norm((info["final_pos"] - before)[pending], axis=1)
        steps += pending
        background_landings += int(info["reached"][peers].sum())
        background_collisions += int(info["collided"][peers].sum())
        pending &= ~(term | trunc)
        if not pending.any():
            break
    assert not pending.any()
    for i in scored:
        assert sum(int(flags[k][i]) for k in ("landing", "collision", "timeout")) == 1
        yield dict(drone=int(i), steps=int(steps[i]), path_m=float(lengths[i]), visible_steps=int(visible_steps),
                   background_landings=background_landings, background_collisions=background_collisions,
                   **{key: int(mask[i]) for key, mask in flags.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("fleet", "mask", "crossplay", "realism"))
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--ckpt", type=Path, help="Replay one checkpoint in place of the ablation checkpoint set")
    parser.add_argument("--maps", nargs="+", default=TEST_GEOJSON_PATHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[23, 14, 1000], help="Training seeds")
    parser.add_argument("--checkpoint", choices=("best", "final"), default="best")
    parser.add_argument("--backgrounds", nargs="+", choices=("learned", "apf"), default=["learned", "apf"])
    parser.add_argument("--cases", type=int, default=3, help="Starting scenarios per map")
    parser.add_argument("--scenario-seed", type=int, default=42420)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plot-trajectories", nargs="*", type=int, metavar="SCENARIO_SEED",
                        help="Export trajectory PNGs for all cases or the listed scenario seeds")
    parser.add_argument("--gif", action="store_true", help="Animate the same top-down trajectory plots")
    parser.add_argument("--interaction-closeups", action="store_true",
                        help="Export per-encounter top-down and 3D PNGs and GIFs")
    args = parser.parse_args()
    if args.cases < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least one case and unique training seeds")
    if args.ckpt is not None and args.suite == "realism":
        parser.error("The realism suite uses its own checkpoint pair. Use fleet or crossplay with --ckpt.")
    if args.interaction_closeups and args.suite not in ("fleet", "crossplay"):
        parser.error("Interaction close-ups use the fleet or crossplay suite")
    if args.gif and args.plot_trajectories is None:
        args.plot_trajectories = []
    if args.plot_trajectories and not set(args.plot_trajectories).issubset(
        range(args.scenario_seed, args.scenario_seed + args.cases)
    ):
        parser.error("Plot seeds must be within the selected scenario range")
    torch.set_num_threads(1)
    root = args.model_dir
    tag = args.checkpoint
    if args.ckpt is not None:
        models = {("custom", None, args.ckpt.stem): load(args.ckpt)}
    elif args.suite == "realism":
        folder = run_folder(root, "misunderstood-terrain-59")
        models = {("epo", 0, k): load(folder / f"epo_{k}.pt") for k in ("best", "latest")}
    else:
        models = {}
        for method in METHODS:
            for seed in args.seeds:
                folder = (root / f"{method}-s{seed}")
                models[method, seed, tag] = load(folder / f"epo_{tag}.pt")
    reference = next(iter(models.values()))
    realism = reference.realism
    env_settings = ("realism", "hazard_mode", "hazard_stage", "pedestrian_hazards")
    if any(getattr(model, key) != getattr(reference, key) for model in models.values() for key in env_settings):
        raise ValueError("Focal checkpoints must use the same environment settings")
    traffic = []
    if args.suite == "mask":
        background = root / "epo-s1000" / "epo_best.pt"
        if not background.is_file():
            background = run_folder(root, "sunny-pine-62") / "epo_best.pt"
        traffic = [load(background)]
    elif args.suite in ("crossplay", "realism"):
        traffic = [load(root / f"{method}-s7" / "epo_best.pt") for method in ("ppo", "latent")]
    args.out.mkdir(parents=True, exist_ok=True)
    encounter_folder = args.out / "interaction-closeups"
    index_path = encounter_folder / "index.csv"
    index_fields = ("map", "scenario_seed", "focal_uav", "checkpoint", "iteration", "background", "masked",
                    "event_count", "event", "uav_a", "uav_b", "mission_a", "mission_b", "entry_s", "exit_s",
                    "closest_s", "minimum_m", "outcome", "topdown_png", "topdown_gif", "3d_png", "3d_gif")
    if args.interaction_closeups:
        encounter_folder.mkdir(exist_ok=True)
        with index_path.open("w", newline="", encoding="utf-8") as index:
            csv.DictWriter(index, fieldnames=index_fields).writeheader()
    for map_path in args.maps:
        city = Path(map_path).stem.removesuffix("_urban")
        offset = CITY_OFFSET.get(city, 0)
        env = MultiDroneBuildingEnv(sources=[get_building_source(map_path)], num_drones=FLEET_SIZE,
                                        hazard_mode=reference.hazard_mode, hazard_stage=reference.hazard_stage,
                                        pedestrian_hazards=reference.pedestrian_hazards,
                                        realism=realism)
        env.set_goal_range(MIN_GOAL_DIST, CURR_END_DIST)
        env.set_mission_limit(CURR_END_DIST)
        env.set_ceiling_blend(1.0)
        try:
            with (args.out / f"{city}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = None
                for case in range(args.cases):
                    seed = args.scenario_seed + case
                    plot_case = args.plot_trajectories is not None and (
                        not args.plot_trajectories or seed in args.plot_trajectories)
                    set_seed(seed)
                    env.reseed_noise(seed)
                    env.reset(seed=seed)
                    env.crop_life_cur = env.max_episode_steps + 1
                    state = env.get_state()
                    rng = random.getstate(), np.random.get_state()
                    direct = (np.linalg.norm(state["pos"] - state["delivery_goal"], axis=1)
                              + np.linalg.norm(state["delivery_goal"] - state["home"], axis=1))
                    primary = (2 * case + offset) % FLEET_SIZE
                    setups = []
                    if args.suite in ("fleet", "realism"):
                        setups.append(("uniform", None, False))
                    if args.suite in ("mask", "crossplay", "realism"):
                        backgrounds = args.backgrounds if args.suite == "crossplay" else [
                            "followers" if args.suite == "mask" else "learned"]
                        slots = [primary] if args.suite == "crossplay" else [primary, (primary + 6) % FLEET_SIZE]
                        setups.extend((background, slot, masked) for background in backgrounds
                                      for slot in slots for masked in (False, True))
                    for background, slot, masked in setups:
                        groups, styles = (mixed_traffic(traffic, slot, case + offset, background == "followers")
                                          if background in ("learned", "followers") else ((), None))
                        for (method, training_seed, selection), model in models.items():
                            trajectory = TrajectoryLog(state, slot, background, groups, args.gif) if plot_case else None
                            interactions = InteractionLog() if args.interaction_closeups else None
                            for flight in replay(env, model, state, rng, seed, slot, masked, groups, styles,
                                                 scripted=background == "apf", trajectory=trajectory,
                                                 interactions=interactions):
                                row = dict(map=city, scenario=case, scenario_seed=seed, variant=method,
                                           training_seed=training_seed, selection=selection,
                                           checkpoint=str(model.path), iteration=model.iteration,
                                           background=background, masked=int(masked), realism=int(realism.enabled),
                                           mission_direct_m=float(direct[flight["drone"]]), **flight)
                                if writer is None:
                                    writer = csv.DictWriter(stream, fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                            if trajectory is not None or interactions is not None:
                                view = "masked" if masked else "full"
                                model_label = (model.path.parent.name if method == "custom"
                                               else f"{METHOD_LABELS[method]} s{training_seed}")
                                slot_label = f"slot{slot}-" if slot is not None else ""
                                model_id = model.path.parent.name if method == "custom" else f"{method}-s{training_seed}"
                                identity = f"{city}-{seed}-{slot_label}{model_id}-{selection}-{background}-{view}"
                                title = (f"{city.title()} {seed} · {model_label} "
                                         f"it {model.iteration} · {background} traffic · {view} observations")
                                if trajectory is not None:
                                    trajectory.plot(env, state, args.out / "plots" / f"{identity}.png", title)
                                if interactions is not None:
                                    metadata = dict(map=city, scenario_seed=seed, focal_uav=slot,
                                                    checkpoint=str(model.path), iteration=model.iteration,
                                                    background=background, masked=int(masked))
                                    rows = interactions.export(env, encounter_folder, identity, title, metadata)
                                    with index_path.open("a", newline="", encoding="utf-8") as index:
                                        csv.DictWriter(index, fieldnames=index_fields).writerows(rows)
                    stream.flush()
                    print(f"{city} seed {seed} finished", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
