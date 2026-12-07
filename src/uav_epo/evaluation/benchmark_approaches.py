"""Replay held-out pad approaches with ideal sensing, no wind and no hazards."""
from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np
import torch

from ..agents.policy import LatentActorCritic
from ..config import (
    CURR_END_DIST,
    DT,
    OBS_DIM,
    PAD_ZONE_RADIUS,
    TEST_GEOJSON_PATHS,
    make_realism,
    set_seed,
)
from ..envs.drone_env import MultiDroneBuildingEnv
from ..envs.geometry import segment_is_free, swept_pair_distances
from ..maps.sources import get_building_source


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    if cfg["obs_dim"] != OBS_DIM or cfg.get("hazard_mode", "off") != "off":
        raise ValueError(f"{path} requires a hazard-enabled observation format")
    model = LatentActorCritic(cfg["obs_dim"], cfg["action_dim"], cfg["latent_dim"]).eval()
    model.load_state_dict(saved["policy_state_dict"])
    return model, saved["phi"], int(saved["iteration"])


def setup_case(env, seed, contested):
    """Make a clear straight approach and optionally an intersecting second approach."""
    rng = np.random.default_rng(seed)
    for attempt in range(12):
        set_seed(seed + attempt)
        env.reseed_noise(seed)
        env.reset(seed=seed + attempt)
        for station, pad in enumerate(env.stations):
            for angle in rng.permutation(np.arange(12)) * (math.pi / 6):
                angles = np.array([angle, angle + rng.choice((math.pi / 2, -math.pi / 2, math.pi))])
                radii = np.array([38.0, 38.0 + rng.choice((-5.0, 0.0, 5.0))])[:env.num_drones]
                directions = np.column_stack((np.cos(angles), np.sin(angles)))[:env.num_drones]
                start = np.tile(pad, (env.num_drones, 1))
                start[:, :2] += radii[:, None] * directions
                start[:, 2] += 8.0
                if not all(segment_is_free(env.map, pos, pad) for pos in start):
                    continue
                env.station_id[:] = station
                env.home[:] = env.goal[:] = pad
                env.mission_phase[:] = 1
                env.pos[:] = start
                env.vel[:, :2] = -3.0 * directions
                env.vel[:, 2] = 0
                env.prev_dist[:] = np.linalg.norm(start - pad, axis=1)
                env.agent_steps[:] = 0
                return env.get_state()
    raise RuntimeError(f"No clear {'contested' if contested else 'solo'} approach for seed {seed}")


def gate_metrics(path, pad, radius):
    distances = np.linalg.norm(path - pad, axis=1)
    crossings = np.flatnonzero((distances[:-1] > radius) & (distances[1:] <= radius))
    if not len(crossings):
        return math.nan, math.nan
    k = crossings[0]
    fraction = (distances[k] - radius) / (distances[k] - distances[k + 1])
    z = path[k, 2] + fraction * (path[k + 1, 2] - path[k, 2])
    return float(np.linalg.norm(path[k + 1, :2] - path[k, :2]) / DT), float(z - pad[2])


@torch.inference_mode()
def replay(env, state, seed, policy, phi, peer):
    set_seed(seed)
    env.set_state(state)
    env.steps = 0
    env.crop_life_cur = env.max_episode_steps + 1
    env.reseed_noise(seed)
    obs = env._get_obs()
    pad = state["home"][0]
    path = [state["pos"][0].copy()]
    delivery_step = 0 if state["mission_phase"][0] == 1 else None
    other_path = [state["pos"][1].copy()] if peer else []
    peer_active = bool(peer)
    first = ""
    separation = math.inf
    queue_steps = slow_steps = overlap_steps = 0
    release_step = None
    station = int(state["station_id"][0])
    for _ in range(env.max_episode_steps):
        before = env.pos.copy()
        before_distance = np.linalg.norm(before - pad, axis=1)
        queued = bool(env.pad_queued[0])
        if queue_steps and not queued and release_step is None:
            owner = env.pad_approach_owner[station]
            if owner == 0 or (owner < 0 and env.pad_busy_until[station] <= env.steps):
                release_step = env.steps
        tensor = torch.from_numpy(obs)
        actions = policy.mean_action(tensor[:1], phi)
        if peer:
            model, latents, _ = peer
            actions = torch.cat((actions, model.mean_action(tensor[1:], latents[:1])))
        obs, _, term, trunc, info = env.step(actions.numpy())
        final = info["final_pos"]
        path.append(final[0].copy())
        if delivery_step is None and info["delivery_reached"][0]:
            delivery_step = len(path) - 1
        queue_steps += queued
        if peer_active:
            other_path.append(final[1].copy())
            separation = min(separation, float(swept_pair_distances(before, final)[0, 1]))
            if np.max(before_distance) <= PAD_ZONE_RADIUS:
                overlap_steps += 1
                closing = (before_distance[0] - np.linalg.norm(final[0] - pad)) / DT
                slow_steps += not queued and closing < 0.5
            peer_active = not (term[1] or trunc[1])
            if not first and info["reached"][1]:
                first = "peer"
        if term[0] or trunc[0]:
            if not first and info["reached"][0]:
                first = "focal"
            break
    if info["crop_switched"]:
        raise RuntimeError(f"Crop switched during replay for seed {seed}")
    path = np.asarray(path)
    approach = path[delivery_step:] if delivery_step is not None else path[:0]
    speed30, height30 = gate_metrics(approach, pad, 30)
    speed10, height10 = gate_metrics(approach, pad, 10)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    direct_m = float(np.linalg.norm(pad - path[0]))
    if state["mission_phase"][0] == 0:
        goal = state["delivery_goal"][0]
        direct_m = float(np.linalg.norm(goal - path[0]) + np.linalg.norm(pad - goal))
    max_sideways = math.nan
    if len(approach):
        direct = pad[:2] - approach[0, :2]
        displacement = approach[:, :2] - approach[0, :2]
        span = np.linalg.norm(direct)
        if span > 0:
            max_sideways = float(np.max(np.abs(displacement[:, 0] * direct[1] -
                                                displacement[:, 1] * direct[0])) / span)
    result = dict(
        delivery_step=delivery_step,
        speed_30_mps=speed30, speed_10_mps=speed10, slowdown_mps=speed30 - speed10,
        height_30_m=height30, height_10_m=height10,
        unqueued_slow_s=slow_steps * DT if peer else math.nan,
        shared_approach_s=overlap_steps * DT if peer else math.nan,
        queue_s=queue_steps * DT,
        release_to_landing_s=(env.steps - release_step) * DT
        if release_step is not None and info["reached"][0] else math.nan,
        first_landing=first,
        max_sideways_m=max_sideways,
        path_m=length, extra_path_m=length - direct_m if info["reached"][0] else math.nan,
        min_separation_m=separation if peer else math.nan,
        landing=int(info["reached"][0]), collision=int(info["collided"][0]),
        drone_collision=int(info["drone_hit"][0]), building_collision=int(info["building_collision"][0]),
        near_pad_drone_collision=int(info["drone_hit"][0] and np.linalg.norm(path[-1] - pad) < PAD_ZONE_RADIUS),
        boundary_collision=int(info["boundary_hit"][0]), timeout=int(trunc[0]),
        finish_s=(len(path) - 1) * DT,
    )
    return result, path - pad, np.asarray(other_path).reshape(-1, 3) - pad


def path_distance(a, b):
    """Mean 3D separation over the arc length traveled by both flights."""
    arc = [np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] for p in (a, b)]
    common = min(x[-1] for x in arc)
    if common <= 0:
        return math.nan
    grid = np.linspace(0, common, 64)
    positions = [np.column_stack([np.interp(grid, x, col) for col in p.T])
                 for p, x in zip((a, b), arc)]
    return float(np.linalg.norm(positions[0] - positions[1], axis=1).mean())


def summarize(flights):
    followers = [(row, path) for row, path, _ in flights if row["latent"] > 0]
    pairs = list(itertools.combinations(followers, 2))
    summary = dict(followers=len(followers), pairs=len(pairs),
                   follower_landings=sum(row["landing"] for row, _ in followers),
                   follower_collisions=sum(row["collision"] for row, _ in followers),
                   follower_first_landings=sum(row["first_landing"] == "focal" for row, _ in followers),
                   peer_first_landings=sum(row["first_landing"] == "peer" for row, _ in followers))
    fields = ("speed_30_mps", "speed_10_mps", "slowdown_mps", "unqueued_slow_s", "queue_s",
              "max_sideways_m", "height_10_m", "extra_path_m", "release_to_landing_s")
    for field in (*fields, "path_distance_m"):
        if field == "path_distance_m":
            values = [path_distance(a[1], b[1]) for a, b in pairs]
        else:
            values = [abs(a[0][field] - b[0][field]) for a, b in pairs]
        valid = [v for v in values if math.isfinite(v)]
        summary[f"median_pair_{field}"] = float(np.median(valid)) if valid else math.nan
        summary[f"valid_pairs_{field}"] = len(valid)
    return summary


def plot_flights(flights, path, delivery=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    columns = min(4, len(flights))
    count = math.ceil(len(flights) / columns)
    fig = Figure(figsize=(3.45 * columns, 3.4 * count), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(count, columns, squeeze=False, sharex=True, sharey=True)
    for ax, (row, track, peer_track) in zip(axes.flat, flights):
        for radius in (10, 30):
            ax.add_patch(Circle((0, 0), radius, fill=False, color="0.78", linestyle=":"))
        if delivery is None:
            ax.plot(*track[:, :2].T, color="#137c80", linewidth=1.8, label="Focal path")
        else:
            split = row["delivery_step"]
            outbound = track if split is None else track[:split + 1]
            ax.plot(*outbound[:, :2].T, "--", color="#386cb0", linewidth=1.5, zorder=3, label="Outbound")
            if split is not None:
                ax.plot(*track[split:, :2].T, color="#137c80", linewidth=1.8, label="Return")
            ax.scatter(*delivery[:2], marker="D", color="#386cb0", s=32, label="Delivery goal")
        if len(peer_track):
            ax.plot(*peer_track[:, :2].T, "--", color="#b05a2a", linewidth=1.25, label="Peer path")
        ax.scatter(*track[0, :2], marker="o", color="#137c80" if delivery is None else "#386cb0",
                   s=18, label="Start")
        ax.scatter(*track[-1, :2], marker="x", color="#137c80", s=26, label="End")
        ax.scatter(0, 0, marker="*", color="black", s=42, label="Home pad")
        outcome = "Landed" if row["landing"] else ("Collision" if row["collision"] else "Timeout")
        speed = row["speed_10_mps"]
        speed_label = f"{speed:.1f} m/s at 10 m" if math.isfinite(speed) else "10 m gate unreached"
        if delivery is not None and row["delivery_step"] is None:
            speed_label = "Delivery unreached"
        label = "Master" if row["latent"] == 0 else f"Follower {row['latent']}"
        ax.set_title(f"{label}  |  {outcome}\n{speed_label}", fontsize=9)
        ax.legend(loc="best", fontsize=7, framealpha=0.95, ncol=2)
        ax.set_aspect("equal", adjustable="box")
    for ax in list(axes.flat)[len(flights):]:
        ax.set_visible(False)
    context = flights[0][0]
    condition = context["condition"] if delivery is None else "full mission"
    fig.suptitle(f"{context['checkpoint']}  |  {context['map']}  |  {condition}  |  seed {context['seed']}")
    fig.supxlabel("East relative to pad (m)")
    fig.supylabel("North relative to pad (m)")
    fig.savefig(path, dpi=160)
    fig.clear()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--peer-ckpt", required=True, help="Fixed independent peer policy")
    parser.add_argument("--maps", nargs="+", default=TEST_GEOJSON_PATHS)
    parser.add_argument("--problems", type=int, default=3, help="Cases per map in each approach condition")
    parser.add_argument("--seed", type=int, default=42420, help="First evaluation seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot-cases", type=int, default=1,
                        help="Cases to plot per map and condition, including full solo missions")
    args = parser.parse_args()
    if args.problems < 1 or args.plot_cases < 0:
        parser.error("--problems must be positive and --plot-cases non-negative")
    torch.set_num_threads(1)
    checkpoints = {}
    for spec in args.checkpoint:
        label, separator, path = spec.partition("=")
        if not separator or not label or not all(c.isalnum() or c in "_-" for c in label) or label in checkpoints:
            parser.error("Use unique checkpoint labels containing letters, numbers, hyphens or underscores")
        checkpoints[label] = load_policy(path)
    peer = load_policy(args.peer_ckpt)
    args.out.mkdir(parents=True, exist_ok=True)
    records, summaries, missions = [], [], []
    for map_index, path in enumerate(args.maps):
        map_name = Path(path).stem
        source = get_building_source(path)
        for contested in (False, True):
            condition = "contested" if contested else "clear"
            env = MultiDroneBuildingEnv(sources=[source], num_drones=2 if contested else 1,
                                            realism=make_realism("off"))
            try:
                for case in range(args.problems):
                    seed = args.seed + map_index * args.problems + case
                    state = setup_case(env, seed, contested)
                    for label, (model, latents, iteration) in checkpoints.items():
                        base = dict(map=map_name, scenario=case, seed=seed, condition=condition,
                                    checkpoint=label, iteration=iteration)
                        flights = []
                        for index, phi in enumerate(latents):
                            row, track, other = replay(env, state, seed, model, phi[None],
                                                       peer if contested else None)
                            row = dict(base, latent=index, **row)
                            records.append(row)
                            flights.append((row, track, other))
                        summaries.append(dict(base, **summarize(flights)))
                        if case < args.plot_cases:
                            plot_flights(flights, args.out / f"{map_index}-{map_name}-{condition}-{case}-{label}.png")
                    print(f"{map_name} {condition} case {case + 1}/{args.problems}", flush=True)
                if not contested:
                    env.set_mission_limit(CURR_END_DIST)
                    for case in range(min(args.plot_cases, args.problems)):
                        seed = args.seed + map_index * args.problems + case
                        set_seed(seed)
                        env.reseed_noise(seed)
                        env.reset(seed=seed)
                        state = env.get_state()
                        delivery = state["delivery_goal"][0] - state["home"][0]
                        for label, (model, latents, iteration) in checkpoints.items():
                            flights = []
                            for index, phi in enumerate(latents):
                                result, track, other = replay(env, state, seed, model, phi[None], None)
                                row = dict(map=map_name, scenario=case, seed=seed, checkpoint=label,
                                           iteration=iteration, latent=index, **result)
                                missions.append(row)
                                flights.append((row, track, other))
                            plot_flights(flights, args.out / f"{map_index}-{map_name}-full-mission-{case}-{label}.png",
                                         delivery=delivery)
                        print(f"{map_name} full mission {case + 1} complete", flush=True)
            finally:
                env.close()
    write_csv(args.out / "flights.csv", records)
    write_csv(args.out / "diversity.csv", summaries)
    if missions:
        write_csv(args.out / "full_missions.csv", missions)
    print(f"{len(records)} flights and {len(summaries)} scenario summaries in {args.out}")


if __name__ == "__main__":
    main()
