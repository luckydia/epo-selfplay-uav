"""Measure crop and route generalization with frozen EPO master checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..agents.policy import LatentActorCritic
from ..baselines.common import PlannerResult
from ..config import (
    BENCHMARK_EPISODE_STEPS,
    DT,
    GRID_RES,
    make_realism,
    MAX_SMALL_OBSTACLES,
    MODEL_DIR,
    MIN_GOAL_DIST,
    OBS_DIM,
    PAD_ZONE_RADIUS,
    set_seed,
    TEST_GEOJSON_PATHS,
    WELL_CLEAR_DISTANCE,
)
from ..envs.drone_env import CropFailure, MultiDroneBuildingEnv
from ..envs.geometry import swept_pair_distances
from ..maps.building_map import BuildingMap
from ..maps.sources import get_building_source, make_synthetic_source
from ..visualization.fleet_replays import plot_benchmark_paths


CROP_WIDTHS = (2000, 5000, 10000)
FLEET_SIZES = (1, 12)
REFERENCE_WIDTH = 1500
REFERENCE_CENTERS = 32
MAX_CANDIDATES = 100
DENSITY_FRACTION = 0.65
SECONDS_PER_METRE = BENCHMARK_EPISODE_STEPS * DT / 1600
DEFAULT_CHECKPOINT = "run-fearless-cloud-49-*/epo_latest.pt"


def route_conditions(width):
    yield "fixed", (1000.0, 1600.0)
    if width != 2000:
        yield "scaled", (0.5 * width, 0.8 * width)


def crop_bounds(source):
    bounds = np.array([polygon.bounds for polygon in source.polygons])
    return bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)


def count_buildings(source, center, width):
    return int(np.count_nonzero((np.abs(source.centroids - center) <= width / 2).all(axis=1)))


def reference_density(source, lower, upper, rng):
    half = REFERENCE_WIDTH / 2
    indices = rng.choice(len(source.centroids), min(REFERENCE_CENTERS, len(source.centroids)), replace=False)
    centers = np.clip(source.centroids[indices], lower + half, upper - half)
    counts = [count_buildings(source, center, REFERENCE_WIDTH) for center in centers]
    return float(np.median(counts) / (REFERENCE_WIDTH / 1000) ** 2)


def corridor_coverage(bmap, state):
    """Raster occupancy along the direct outbound and return corridors, +/- 40 m."""
    occupancy = []
    for start, goal, home in zip(state["pos"], state["delivery_goal"], state["home"], strict=True):
        legs = []
        for a, b in ((start[:2], goal[:2]), (goal[:2], home[:2])):
            delta = b - a
            length = np.linalg.norm(delta)
            normal = np.array([-delta[1], delta[0]]) / max(length, 1.0)
            xy = np.linspace(a, b, max(2, math.ceil(length / 10)))[:, None, :]
            xy = (xy + np.linspace(-40, 40, 9)[None, :, None] * normal).reshape(-1, 2)
            ij = np.floor((xy - [bmap.xmin, bmap.ymin]) / bmap.res).astype(int)
            valid = ((ij >= 0) & (ij < bmap.H.shape)).all(axis=1)
            legs.append(bmap.H[tuple(ij[valid].T)] > 0)
        values = np.concatenate(legs)
        occupancy.append(float(values.mean()) if values.size else 0.0)
    return occupancy


def focal_state(fleet_state, solo_template):
    state = {}
    for key, values in fleet_state.items():
        shape = solo_template[key].shape
        if shape == values.shape:
            state[key] = values
        elif key.startswith("rx_"):
            state[key] = values[:1, :1]
        elif key in ("bc_pos", "bc_vel", "bc_phase"):
            state[key] = values[:, :1]
        else:
            state[key] = values[:1]
        if state[key].shape != shape:
            raise ValueError(f"Cannot project fleet state field {key} to a single UAV")
    return state


def prepare_fleet(env, bmap, band):
    env.map = bmap
    env._apply_ceiling()
    env.steps = env.crop_steps = 0
    env.set_mission_range(*band)
    env.set_goal_range(MIN_GOAL_DIST, band[1])
    env.active[:] = False
    env._sample_wind()
    if not env._sample_stations():
        return None
    try:
        for i in range(env.num_drones):
            env._respawn_retry(i)
    except CropFailure:
        return None
    env._reset_hazards()
    return env.get_state()


@torch.inference_mode()
def replay(env, state, seed, policy, latent, steps):
    set_seed(seed)
    env.set_state(state)
    env.steps = 0
    env.max_episode_steps = steps
    env.crop_life_cur = steps + 1
    env.reseed_noise(seed)
    obs = env._get_obs()
    count = env.num_drones
    pending = np.ones(count, dtype=bool)
    fields = ("landing", "collision", "uav_collision", "near_pad_uav_collision", "building_collision",
              "small_obstacle", "boundary", "ceiling", "ground", "lateral", "timeout", "interrupted")
    events = [dict.fromkeys(fields, 0) for _ in range(count)]
    paths = np.empty((steps + 1, count, 3), dtype=np.float32)
    paths[0] = env.pos
    delivery = np.full(count, -1, dtype=int)
    finish = np.zeros(count, dtype=int)
    collision_pairs = near_pad_pairs = 0
    zoom = None
    phi = latent.expand(count, -1)
    for step in range(1, steps + 1):
        old_pos = env.pos.copy()
        homes = env.home.copy()
        act = policy.mean_action(torch.from_numpy(obs), phi).numpy()
        obs, _, terminated, truncated, info = env.step(act)
        final = info["final_pos"]
        paths[step] = final
        near_pad = np.linalg.norm(final - homes, axis=1) < PAD_ZONE_RADIUS
        collision_pairs += info["n_drone_collision_pairs"]
        near_pad_pairs += info["n_drone_collision_pairs_near_pad"]
        if zoom is None:
            close = info["collided"].copy()
            if count > 1 and info["n_drone_near_miss_pairs"]:
                close |= (swept_pair_distances(old_pos, final) < WELL_CLEAR_DISTANCE).any(axis=1)
            relevant = np.flatnonzero(pending & near_pad & close)
            if relevant.size:
                zoom = homes[relevant[0]].copy()
        delivery[pending & info["delivery_reached"]] = step
        done = terminated | truncated
        interrupted = info["crop_switched"]
        for i in np.flatnonzero(pending & done):
            finish[i] = step
            boundary = info["boundary_hit"][i]
            small = info["small_obstacle_collision"][i]
            events[i] = dict(zip(fields, map(int, (
                info["reached"][i], info["collided"][i], info["drone_hit"][i],
                info["drone_hit"][i] and near_pad[i], info["building_collision"][i] and not small, small,
                boundary, info["ceiling_hit"][i], final[i, 2] < env.map.bounds[4],
                boundary and (final[i, 0] < env.bounds[0] or final[i, 0] > env.bounds[1] or
                              final[i, 1] < env.bounds[2] or final[i, 1] > env.bounds[3]),
                truncated[i] and not interrupted, truncated[i] and interrupted,
            )), strict=True))
        pending &= ~done
        if not pending.any():
            break
    if pending.any():
        raise RuntimeError("Rollout ended with initial missions still pending")

    missions, results = [], []
    for i, event in enumerate(events):
        path = paths[:finish[i] + 1, i].copy()
        direct = float(np.linalg.norm(state["delivery_goal"][i] - path[0]) +
                       np.linalg.norm(state["delivery_goal"][i] - state["home"][i]))
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        delivery_index = None if delivery[i] < 0 else int(delivery[i])
        missions.append(dict(uav=i, focal=int(i == 0), direct_m=direct, path_m=length,
                             path_ratio=length / direct if event["landing"] else None,
                             flight_seconds=int(finish[i]) * DT,
                             delivered=int(delivery_index is not None), **event))
        label = "Focal UAV" if i == 0 else f"UAV {i + 1}"
        results.append(PlannerResult(
            label, bool(event["landing"]), path, length, 0.0, int(finish[i]),
            float(np.linalg.norm(path[-1] - state["home"][i])), not bool(event["collision"]),
            {"delivery_index": delivery_index},
        ))
    # Finished UAVs are replaced by the normal simulator. Pair counts and
    # exposure include all active traffic, while mission outcomes score initial jobs only.
    hours = step * count * DT / 3600
    stats = dict(traffic_drone_hours=hours, initial_mission_drone_hours=float(finish.sum()) * DT / 3600,
                 uav_collision_pairs=collision_pairs, near_pad_collision_pairs=near_pad_pairs,
                 pairs_per_drone_hour=collision_pairs / hours,
                 near_pad_pairs_per_drone_hour=near_pad_pairs / hours)
    return missions, results, stats, zoom


def append_rows(path, rows):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def run(args, checkpoint, policy, latent):
    # The templates allocate only small maps. Both fleets share each selected
    # raster, so the 10 km height field is built only once per accepted start.
    template = make_synthetic_source()
    envs = {n: MultiDroneBuildingEnv(sources=[template], num_drones=n,
                                         realism=make_realism("off"), hazard_mode="off")
            for n in FLEET_SIZES}
    solo_template = envs[1].get_state()
    totals = defaultdict(lambda: [0, 0])
    incomplete = False
    for map_path in args.maps:
        if map_path == "synthetic":
            source = make_synthetic_source(blocks=math.ceil(max(args.crop_widths) / 40) + 6)
        else:
            source = get_building_source(map_path)
        city = Path(map_path).stem.removesuffix("_urban")
        lower, upper = crop_bounds(source)
        reference = reference_density(source, lower, upper, np.random.default_rng(args.seed))
        for width in args.crop_widths:
            for condition, band in route_conditions(width):
                qualified = 0
                attempted = rejected_density = rejected_placement = rejected_corridor = 0
                area = (width / 1000) ** 2
                minimum = math.ceil(reference * args.density_fraction * area)
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, width, condition == "scaled"]))
                visited = set()
                fits = bool(np.all(upper - lower >= width))
                for _ in range(MAX_CANDIDATES if fits else 0):
                    center = np.clip(source.centroids[rng.integers(len(source.centroids))],
                                     lower + width / 2, upper - width / 2)
                    if tuple(center) in visited:
                        continue
                    visited.add(tuple(center))
                    attempted += 1
                    actual = count_buildings(source, center, width)
                    if actual < minimum:
                        rejected_density += 1
                        continue
                    seed = int(rng.integers(2**31))
                    set_seed(seed)
                    bmap = BuildingMap(source, crop_width=width, crop_center=center)
                    state = prepare_fleet(envs[12], bmap, band)
                    if state is None:
                        rejected_placement += 1
                        continue
                    coverage = corridor_coverage(bmap, state)
                    if coverage[0] < args.min_corridor_coverage or np.mean(coverage) < args.min_corridor_coverage:
                        rejected_corridor += 1
                        continue
                    qualified += 1
                    occupancy = np.count_nonzero(bmap.H) / bmap.H.size
                    steps = math.ceil(SECONDS_PER_METRE * band[1] / DT)
                    direct = state["leg_out"] + state["leg_back"]
                    if np.any((direct < band[0] - .001) | (direct >= band[1] + .001)):
                        raise RuntimeError(f"{city} seed {seed} has a route outside its assigned band")
                    prefix = dict(map=city, crop_m=width, condition=condition, scenario=qualified, seed=seed,
                                  center_x_m=center[0], center_y_m=center[1], building_count=actual,
                                  buildings_per_km2=actual / area, reference_buildings_per_km2=reference,
                                  raster_building_coverage=occupancy, time_limit_s=steps * DT,
                                  distance_min_m=band[0], distance_max_m=band[1], iteration=checkpoint)
                    for count, env in envs.items():
                        base_state = state if count == 12 else focal_state(state, solo_template)
                        env.map = copy(bmap)
                        env.sources = [source]
                        env._apply_ceiling()
                        env.set_mission_range(*band)
                        env.set_goal_range(MIN_GOAL_DIST, band[1])
                        missions, results, stats, zoom = replay(env, base_state, seed, policy, latent, steps)
                        row = dict(prefix, fleet=count)
                        append_rows(args.out / "missions.csv", [
                            dict(row, route_corridor_coverage=coverage[m["uav"]], **m) for m in missions
                        ])
                        complete = sum(m["landing"] for m in missions)
                        append_rows(args.out / "rollouts.csv",
                                    [dict(row, missions=len(missions), landings=complete, **stats)])
                        totals[width, condition, count][0] += complete
                        totals[width, condition, count][1] += len(missions)
                        if not args.no_plots:
                            env.map = bmap
                            env.set_state(base_state)
                            slug = f"{city}-{width}m-{condition}-{count}uav-{seed}"
                            title = f"{city.title()} · {width:,} m crop · {condition} routes · {count} UAV · seed {seed}"
                            plot_benchmark_paths(env, results, str(args.out / "plots" / f"{slug}.png"),
                                                     fleet_title=title, duration_s=steps * DT,
                                                     landing_zoom=zoom if width >= 5000 else None)
                    print(f"{city} | {width} m | {condition} | matched start {qualified}/{args.problems}", flush=True)
                    if qualified == args.problems:
                        break
                append_rows(args.out / "coverage.csv", [dict(
                    map=city, crop_m=width, condition=condition, requested=args.problems,
                    qualified=qualified, fits_map_extent=int(fits), attempted=attempted,
                    minimum_buildings=minimum, rejected_density=rejected_density,
                    rejected_placement=rejected_placement, rejected_corridor=rejected_corridor,
                )])
                if qualified < args.problems:
                    incomplete = True
                    print(f"{city} | {width} m | {condition}: only {qualified}/{args.problems} qualified starts",
                          flush=True)
    for env in envs.values():
        env.close()
    for (width, condition, count), (success, total) in totals.items():
        print(f"{width} m | {condition} | {count} UAV: {success}/{total} landings")
    return incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--maps", nargs="+", default=TEST_GEOJSON_PATHS)
    parser.add_argument("--crop-widths", nargs="+", type=int, choices=CROP_WIDTHS, default=CROP_WIDTHS)
    parser.add_argument("--problems", type=int, default=1, help="Matched starts per city, crop and distance condition")
    parser.add_argument("--seed", type=int, default=42420)
    parser.add_argument("--density-fraction", type=float, default=DENSITY_FRACTION,
                        help="Minimum fraction of the city’s median 1.5 km reference crop building density")
    parser.add_argument("--min-corridor-coverage", type=float, default=0.02,
                        help="Minimum occupied raster fraction for the focal and fleet-mean direct route corridors")
    parser.add_argument("--out", type=Path, default=Path("logs/benchmark-crop-generalization"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.problems < 1 or not 0 <= args.seed < 2**32 or not 0 < args.density_fraction <= 1:
        parser.error("Use a positive problem count, a NumPy seed, and a density fraction in (0, 1]")
    if not 0 <= args.min_corridor_coverage <= 1:
        parser.error("Corridor coverage must be in [0, 1]")
    names = {Path(p).stem.removesuffix("_urban") for p in args.maps}
    if len(set(args.crop_widths)) != len(args.crop_widths) or len(names) != len(args.maps):
        parser.error("Crop widths and map names must be distinct")
    if args.ckpt is None:
        matches = sorted(MODEL_DIR.glob(DEFAULT_CHECKPOINT))
        if len(matches) != 1:
            parser.error("Could not identify a single fearless-cloud-49 checkpoint. Supply --ckpt.")
        args.ckpt = matches[0]
    torch.set_num_threads(1)
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    if cfg["obs_dim"] != OBS_DIM or cfg.get("hazard_mode", "off") != "off" or cfg["realism"]["enabled"]:
        parser.error("Use a checkpoint trained with hazards and realism off")
    policy = LatentActorCritic(cfg["obs_dim"], cfg["action_dim"], cfg["latent_dim"]).eval()
    policy.load_state_dict(saved["policy_state_dict"])
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / file).exists() for file in ("settings.json", "coverage.csv", "missions.csv", "rollouts.csv")):
        parser.error("Output already contains benchmark results. Choose a new --out directory.")
    settings = dict(vars(args), out=str(args.out), ckpt=str(args.ckpt.resolve()), iteration=saved["iteration"],
                    fleet_sizes=FLEET_SIZES, reference_width_m=REFERENCE_WIDTH,
                    reference_centers=REFERENCE_CENTERS, max_candidates=MAX_CANDIDATES,
                    seconds_per_metre_of_band_upper_edge=SECONDS_PER_METRE, grid_m=GRID_RES,
                    small_obstacle_cap=MAX_SMALL_OBSTACLES, respawn_after_terminal=True,
                    simulated_coverage="building footprint bounding extent")
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if run(args, saved["iteration"], policy, saved["phi"][0:1]):
        raise SystemExit(f"Some cells fell short of the requested starts. See {args.out / 'coverage.csv'}.")


if __name__ == "__main__":
    main()
