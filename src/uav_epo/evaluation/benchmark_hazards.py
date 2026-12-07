"""Compare saved EPO masters on matched 12-drone fleets.

From the project root, run .\venv\Scripts\python.exe -m src.uav_epo.evaluation.benchmark_hazards.
Use --plot-only --out DIRECTORY to regenerate figures from saved benchmark CSVs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch

from ..agents.hazard_policy import HazardActorCritic
from ..agents.policy import LatentActorCritic
from ..config import (
    CURR_END_DIST,
    DRONE_COLLISION_DISTANCE,
    HAZARD_OBS_DIM,
    MAX_HAZARD_STAGE,
    MIN_GOAL_DIST,
    MODEL_DIR,
    OBS_DIM,
    PAD_ZONE_RADIUS,
    TEST_GEOJSON_PATHS,
    WELL_CLEAR_DISTANCE,
    make_realism,
    set_seed,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..maps.sources import get_building_source


RUNS = {
    "epo-hazards-ppo": ("run-effortless-meadow-63-*", "ppo"),
    "epo-hazards-scripted": ("run-bright-fire-64-*", "scripted"),
    "fearless-cloud-49": ("run-fearless-cloud-49-*", "off"),
}
CONDITIONS = {"clear": "No birds", "scripted": "Scripted birds", "learned": "Learned birds"}
CHECKPOINTS = ("best", "latest")
FLEET_SIZE = 12
MISSION_METRICS = (
    "landings", "collision_missions", "bird_collision_missions", "drone_collision_missions",
    "near_pad_drone_collision_missions", "building_collision_missions", "timeouts", "interrupts",
)


@dataclass
class Checkpoint:
    path: Path
    iteration: int
    actor: LatentActorCritic
    fleet_phi: torch.Tensor
    obs_dim: int


def load_models(root: Path):
    models = {}
    bird_policy = HazardActorCritic().eval()
    for name, (pattern, mode) in RUNS.items():
        folders = sorted(root.glob(pattern))
        if len(folders) != 1:
            raise ValueError(f"Expected one checkpoint folder matching {root / pattern}; found {len(folders)}")
        for tag in CHECKPOINTS:
            path = folders[0] / f"epo_{tag}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=False)
            cfg = saved["config"]
            obs_dim = OBS_DIM + (HAZARD_OBS_DIM if mode != "off" else 0)
            realism = cfg.get("realism") or {}
            if cfg.get("hazard_mode", "off") != mode or cfg["obs_dim"] != obs_dim or realism.get("enabled"):
                raise ValueError(f"{path} has incompatible hazard or realism settings")
            actor = LatentActorCritic(obs_dim, cfg["action_dim"], cfg["latent_dim"]).eval()
            actor.load_state_dict(saved["policy_state_dict"])
            models[name, tag] = Checkpoint(path, saved["iteration"], actor,
                                           saved["phi"][0:1].expand(FLEET_SIZE, -1), obs_dim)
            if mode == "ppo" and tag == "latest":
                bird_policy.load_state_dict({
                    key.removeprefix("bird."): value
                    for key, value in saved["hazard_policy_state_dict"].items()
                    if key.startswith("bird.")
                })
    return models, bird_policy


@torch.inference_mode()
def replay(env, model, bird_policy, condition, state, rng, seed, bird_stage):
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    env.set_state(state)
    env.steps = 0
    env.reseed_noise(seed)
    env.hazard_mode = "ppo" if condition == "learned" else "scripted"
    env.hazard_stage = 0 if condition == "clear" else bird_stage
    if condition == "clear":
        env.hazard_active[:] = False
    initial_birds = int(env.hazard_active[env.bird_indices].sum())
    obs = env._get_obs()
    pending = np.ones(env.num_drones, dtype=bool)
    encounters_active = np.zeros((env.num_drones, env.max_hazards), dtype=bool)
    had_encounter = np.zeros(env.num_drones, dtype=bool)
    encounters = bird_pairs = 0
    counts = dict.fromkeys(MISSION_METRICS, 0)
    for _ in range(env.max_episode_steps):
        actions = model.actor.mean_action(torch.from_numpy(obs[:, :model.obs_dim]), model.fleet_phi)
        hazard_actions = None
        if condition == "learned":
            active_birds = env.bird_indices[env.hazard_active[env.bird_indices]]
            hazard_actions = np.zeros((env.max_hazards, 3), dtype=np.float32)
            if active_birds.size:
                hazard_obs = torch.from_numpy(env._hazard_observations()[active_birds])
                hazard_actions[active_birds] = bird_policy.actor(hazard_obs).numpy()
        obs, _, terminated, truncated, info = env.step(actions.numpy(), hazard_actions=hazard_actions)
        distances = np.where(pending[:, None], info["swept_hazard_distances"], np.inf)
        entered = (distances < WELL_CLEAR_DISTANCE) & ~encounters_active
        had_encounter |= entered.any(axis=1)
        encounters += int(entered.sum())
        bird_pairs += int((distances < DRONE_COLLISION_DISTANCE).sum())
        encounters_active = (encounters_active | entered) & (distances < 1.25 * WELL_CLEAR_DISTANCE)
        near_pad = np.linalg.norm(info["final_pos"] - state["home"], axis=1) < PAD_ZONE_RADIUS
        for name, mask in zip(MISSION_METRICS, (
            info["reached"], info["collided"], info["bird_hit"], info["drone_hit"],
            info["drone_hit"] & near_pad, info["building_collision"],
            truncated & (not info["crop_switched"]), truncated & info["crop_switched"],
        ), strict=True):
            counts[name] += int(np.count_nonzero(pending & mask))
        pending &= ~(terminated | truncated)
        if not pending.any():
            break
    scored = sum(counts[k] for k in ("landings", "collision_missions", "timeouts", "interrupts"))
    if pending.any() or counts["interrupts"] or scored != env.num_drones:
        raise RuntimeError(f"Incomplete matched scenario on {env.geojson_path}, seed {seed}, {condition}")
    return dict(initial_birds=initial_birds, bird_encounters=encounters, bird_pair_collisions=bird_pairs,
                missions_with_encounter=int(had_encounter.sum()), **counts)


def benchmark(args):
    torch.set_num_threads(1)
    models, bird_policy = load_models(args.model_dir)
    metadata = {
        "checkpoints": {
            f"{run}/{tag}": {"path": str(model.path.resolve()), "iteration": model.iteration}
            for (run, tag), model in models.items()
        },
        "maps": args.maps, "scenarios_per_map": args.problems, "first_seed": args.seed,
        "bird_stage": args.bird_stage, "fleet_size": FLEET_SIZE,
    }
    (args.out / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    with (args.out / "missions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for path in args.maps:
            source = get_building_source(path)
            env = MultiDroneBuildingEnv(sources=[source], num_drones=FLEET_SIZE,
                                            realism=make_realism("off"), hazard_mode="scripted",
                                            hazard_stage=args.bird_stage, pedestrian_hazards=False)
            try:
                env.set_goal_range(MIN_GOAL_DIST, CURR_END_DIST)
                env.set_mission_limit(CURR_END_DIST)
                for seed in range(args.seed, args.seed + args.problems):
                    set_seed(seed)
                    env.hazard_mode = "scripted"
                    env.hazard_stage = args.bird_stage
                    env.reseed_noise(seed)
                    env.reset(seed=seed)
                    env.crop_life_cur = env.max_episode_steps + 1
                    state = env.get_state()
                    rng = random.getstate(), np.random.get_state()
                    scenario = []
                    for condition in CONDITIONS:
                        for (run, tag), model in models.items():
                            stats = replay(env, model, bird_policy, condition, state, rng, seed, args.bird_stage)
                            scenario.append(dict(map=Path(path).stem.removesuffix("_urban"), scenario_seed=seed,
                                                 condition=condition, run=run, checkpoint=tag,
                                                 iteration=model.iteration, missions=env.num_drones, **stats))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(scenario[0]))
                        writer.writeheader()
                    writer.writerows(scenario)
                    stream.flush()
                    rows.extend(scenario)
                    print(f"{Path(path).stem} seed {seed}: all checkpoints and conditions complete", flush=True)
            finally:
                env.close()
    return rows


def read_results(directory: Path):
    combined = directory / "missions.csv"
    sources = [combined] if combined.is_file() else [
        directory / f"{city}.csv" for city in ("vancouver", "helsinki", "barcelona")
    ]
    rows = []
    for path in sources:
        with path.open(newline="", encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    return rows


def summarize(rows):
    totals = {}
    coverage = {}
    fields = ("missions", "landings", "bird_pair_collisions", "bird_encounters")
    for row in rows:
        scenario = row["map"], int(row["scenario_seed"])
        key = row["run"], row["checkpoint"], row["condition"]
        coverage.setdefault(scenario, Counter())[key] += 1
        totals.setdefault(key, Counter()).update({field: int(row[field]) for field in fields})
    expected = {(run, tag, condition) for run in RUNS for tag in CHECKPOINTS for condition in CONDITIONS}
    if not coverage or any(set(keys) != expected or set(keys.values()) != {1} for keys in coverage.values()):
        raise ValueError("Results must contain one row per scenario, checkpoint and condition")
    return totals


def plot_results(totals, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    order = ("fearless-cloud-49", "epo-hazards-ppo", "epo-hazards-scripted")
    series = (("best", -.14, "o", "white"), ("latest", .14, "s", "black"))
    legend = [Line2D([], [], marker=marker, markerfacecolor=face, color="black",
                     linestyle="none", label=tag.capitalize())
              for tag, _, marker, face in series]
    for bird_metric, filename, title, xlabel in (
        (False, "mission-success", "Mission success by bird condition", "Successful landings (%)"),
        (True, "bird-collisions", "Bird collisions by traffic type", "Collisions per 100 close bird encounters"),
    ):
        conditions = ("scripted", "learned") if bird_metric else tuple(CONDITIONS)
        fig, axes = plt.subplots(1, len(conditions), sharey=True, sharex=True,
                                 figsize=(7.2, 3.0) if bird_metric else (8.8, 3.0), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, .77), wspace=.12, h_pad=.04)
        fig.suptitle(title, y=.985, fontsize=12, fontweight="semibold")
        for ax, condition in zip(axes, conditions, strict=True):
            ax.set(title=CONDITIONS[condition], yticks=range(len(order)), yticklabels=order)
            ax.grid(axis="x", color="0.86", linewidth=.55)
            ax.set_axisbelow(True)
            for y, run in enumerate(order):
                for tag, shift, marker, face in series:
                    counts = totals[run, tag, condition]
                    numerator = counts["bird_pair_collisions" if bird_metric else "landings"]
                    denominator = counts["bird_encounters" if bird_metric else "missions"]
                    if denominator:
                        rate = 100 * numerator / denominator
                        ax.plot(rate, y + shift, marker=marker, markerfacecolor=face, color="black",
                                markersize=4.5, clip_on=False, zorder=4)
                        ax.annotate(f"{numerator}/{denominator}", (rate, y + shift),
                                    xytext=(5 if bird_metric else -5, 0), textcoords="offset points",
                                    ha="left" if bird_metric else "right", va="center", fontsize=7)
                    else:
                        ax.text(0, y + shift, "0 encounters", va="center", fontsize=7, color="0.4")
        highest = max((100 * v["bird_pair_collisions"] / v["bird_encounters"]
                       for v in totals.values() if v["bird_encounters"]), default=0)
        right = max(15, highest * 1.3 + 4) if bird_metric else 100
        for ax in axes:
            ax.set_xlim(0, right)
        axes[0].set_ylim(len(order) - .53, -.6)
        fig.supxlabel(xlabel, fontsize=9)
        key = fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .901), ncol=2,
                         frameon=True, fancybox=False, framealpha=1, facecolor="white",
                         edgecolor="0.25", fontsize=8, borderpad=.35, handletextpad=.45)
        key.get_frame().set_linewidth(.65)
        fig.savefig(output / f"{filename}.png", dpi=300, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--maps", nargs="+", default=TEST_GEOJSON_PATHS)
    parser.add_argument("--problems", type=int, default=2, help="Matched scenarios per map")
    parser.add_argument("--seed", type=int, default=42420)
    parser.add_argument("--bird-stage", type=int, choices=range(1, MAX_HAZARD_STAGE + 1), default=2)
    parser.add_argument("--out", type=Path, default=Path("logs/benchmark-hazards"))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.problems < 1 or not 0 <= args.seed <= 2**32 - 1 - args.problems:
        parser.error("Use a positive problem count and a seed range supported by NumPy")
    if len({Path(path).stem.removesuffix("_urban") for path in args.maps}) != len(args.maps):
        parser.error("Use distinct map names")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_results(args.out) if args.plot_only else benchmark(args)
    totals = summarize(rows)
    for (run, tag, condition), counts in totals.items():
        print(f"{run}/{tag} | {CONDITIONS[condition]} | "
              f"landings {counts['landings']}/{counts['missions']} | "
              f"bird collisions {counts['bird_pair_collisions']}/{counts['bird_encounters']} encounters")
    plot_results(totals, args.out)


if __name__ == "__main__":
    main()
