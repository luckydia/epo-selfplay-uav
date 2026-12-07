"""Fleet interaction metrics and counterfactual steering replay."""


from collections import Counter
from collections import defaultdict
from collections import deque
from dataclasses import dataclass
import copy
import math
import random

import numpy as np
import torch

from ..config import (
    BENCHMARK_EPISODE_STEPS,
    CPA_HORIZON,
    DEVICE,
    DRONE_COLLISION_DISTANCE,
    DT,
    ENCOUNTER_RELEASE_DISTANCE,
    LOCAL_OBS_RADIUS,
    MAX_ACC,
    MAX_LOCAL_DRONES,
    NUM_DRONES,
    PAD_ZONE_RADIUS,
    STEERING_HARM_TOLERANCE_M,
    STEERING_RECOVERY_STEPS,
    STEERING_REPLAY_REASONS,
    STEERING_REPLAY_STEPS,
    WELL_CLEAR_DISTANCE,
)
from ..envs.drone_env import MultiDroneBuildingEnv, make_benchmark_env
from ..envs.dynamics import point_mass_step
from ..envs.geometry import swept_pair_distances
from ..training.epo_trainer import EPOSelfPlayTrainer
from .metrics import benchmark_scenario_schedule

def update_safety_encounters(active: np.ndarray, distances: np.ndarray,
                             threshold: float, release_distance: float,
                             ended: np.ndarray) -> tuple[np.ndarray, int]:
    """Count threshold entries once per pair; require hysteretic exit to re-arm.

    ended agents are detached from old pair identities after this step, so a
    respawn never inherits the previous drone's encounter history.
    """
    if release_distance <= threshold:
        raise ValueError("Encounter release distance must exceed the entry threshold")
    entered = (distances < threshold) & ~active
    np.fill_diagonal(entered, False)
    count = int(np.count_nonzero(np.triu(entered, 1)))
    updated = (active | entered) & (distances < release_distance)
    np.fill_diagonal(updated, False)
    updated[ended, :] = False
    updated[:, ended] = False
    return updated, count

def _copy_steering_env(env: MultiDroneBuildingEnv) -> MultiDroneBuildingEnv:
    """Copy mutable flight state and RNGs while sharing read-only crop geometry."""
    clone = copy.copy(env)
    clone.map = copy.copy(env.map)
    for name, value in vars(env).items():
        if isinstance(value, (np.ndarray, np.random.RandomState)):
            setattr(clone, name, copy.copy(value))
    return clone

@dataclass
class SteeringReplayFrame:
    env: MultiDroneBuildingEnv
    python_rng: tuple
    numpy_rng: tuple
    actions: np.ndarray
    hazard_actions: np.ndarray | None
    final_pos: np.ndarray | None = None
    ended: np.ndarray | None = None

    @classmethod
    def capture(cls, env: MultiDroneBuildingEnv, actions: np.ndarray,
                hazard_actions: np.ndarray | None) -> "SteeringReplayFrame":
        return cls(_copy_steering_env(env), random.getstate(), np.random.get_state(), actions, hazard_actions)

def _observes_steering_conflict(env: MultiDroneBuildingEnv, drone: int, peer: int) -> bool:
    if env.realism.enabled:
        relative = (env.rx_pos[drone] + env.rx_vel[drone] * (env.rx_age[drone] * DT)[:, None]
                    - env.est_pos()[drone])
        velocity = env.rx_vel[drone] - env.est_vel()[drone]
        distances = np.where(env.rx_valid[drone], np.linalg.norm(relative, axis=1), np.inf)
    else:
        relative = env.pos - env.pos[drone]
        velocity = env.vel - env.vel[drone]
        distances = np.linalg.norm(relative, axis=1)
    distances[drone] = np.inf
    if distances[peer] > LOCAL_OBS_RADIUS or peer not in np.argsort(distances)[:MAX_LOCAL_DRONES]:
        return False
    rel, vel = relative[peer], velocity[peer]
    speed_sq = float(vel @ vel)
    closest_time = np.clip(-float(rel @ vel) / speed_sq, 0.0, CPA_HORIZON) if speed_sq > 1e-8 else 0.0
    return bool(np.linalg.norm(rel + closest_time * vel) < WELL_CLEAR_DISTANCE)

def _predicted_steering_separation(env: MultiDroneBuildingEnv, pair: tuple[int, int],
                                   world_commands: np.ndarray) -> float:
    """Apply one command step, then project closest approach at constant velocity."""
    slots = list(pair)
    before = env.pos[slots]
    if env.realism.enabled:
        # Every branch starts with identical lag state and gust draws.
        branch = copy.copy(env)
        branch.noise_rng = copy.copy(env.noise_rng)
        after, velocity = branch._realistic_step(world_commands)
        after, velocity = after[slots], velocity[slots]
    else:
        after, velocity = point_mass_step(before, env.vel[slots], world_commands[slots])
    projected = after + velocity * max(0.0, CPA_HORIZON - DT)
    return float(min(swept_pair_distances(before, after)[0, 1], swept_pair_distances(after, projected)[0, 1]))

def _steering_harm_shares(frames, pair: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Sum clearance lost and gained per drone for previous-command and coast references."""
    slots = list(pair)
    start = max((i + 1 for i, frame in enumerate(frames[:-1]) if frame.ended[slots].any()), default=0)
    harm = np.zeros((2, 2))
    avoidance = np.zeros_like(harm)
    for frame in frames[start:]:
        env = frame.env
        visible = [_observes_steering_conflict(env, drone, peer) for drone, peer in (pair, pair[::-1])]
        if not any(visible):
            continue
        actual = env.local_to_world(np.clip(frame.actions, -1.0, 1.0))
        actual_separation = _predicted_steering_separation(env, pair, actual)
        for i, drone in enumerate(pair):
            if not visible[i]:
                continue
            alternative = actual.copy()
            for ref, command in enumerate((env.prev_cmd[drone], 0.0)):
                alternative[drone] = command
                change = _predicted_steering_separation(env, pair, alternative) - actual_separation
                if change > STEERING_HARM_TOLERANCE_M:
                    harm[ref, i] += change
                elif change < -STEERING_HARM_TOLERANCE_M:
                    avoidance[ref, i] -= change
    totals = harm.sum(axis=1, keepdims=True)
    shares = np.divide(harm, totals, out=np.full_like(harm, 0.5), where=totals > 0.0)
    fallback = totals[:, 0] == 0.0
    margin = shares[:, 0] - shares[:, 1]
    leaders = np.where(np.abs(margin) <= 1e-6, 0.0, np.sign(margin))
    sensitive = bool(fallback[0] != fallback[1] or leaders[0] != leaders[1])
    return harm, avoidance, shares, fallback, sensitive

def _steering_replay(frames, pair, policy_actions, drone=None, maneuver=0) -> str | bool | tuple[float, int]:
    """Replay logged commands through impact, then check recovery with the policy."""
    first = frames[0]
    env = _copy_steering_env(first.env)
    random.setstate(first.python_rng)
    np.random.set_state(first.numpy_rng)
    peer = pair[1] if drone == pair[0] else pair[0]
    pair_slots = list(pair)
    landed = np.zeros(env.num_drones, dtype=bool)
    pair_landed = False
    unchanged = np.ones(env.num_drones, dtype=bool)
    unchanged[pair_slots] = False
    steps = len(frames) + (STEERING_RECOVERY_STEPS if drone is not None else 0)
    minimum_separation = math.inf
    for step in range(steps):
        before = env.pos.copy()
        if step < len(frames):
            frame = frames[step]
            actions, hazard_actions = frame.actions, frame.hazard_actions
            if drone is not None:
                actions = actions.copy()
                if pair_landed:
                    # These slots now belong to new missions with different goals.
                    new_actions, _ = policy_actions(env, obs)
                    actions[landed] = new_actions[landed]
                if not landed[drone]:
                    velocity = env.world_to_local(env.est_vel())[drone]
                    actions[drone] = -np.clip(velocity / (MAX_ACC * DT), -1.0, 1.0)
                    if maneuver:
                        actions[drone, 1] = maneuver
        else:
            actions, hazard_actions = policy_actions(env, obs)
        obs, _, term, trunc, info = env.step(actions, hazard_actions=hazard_actions)
        ended = term | trunc
        final_pos = info["final_pos"]
        if drone is None:
            if not np.array_equal(final_pos, frame.final_pos) or not np.array_equal(ended, frame.ended):
                return "baseline_mismatch"
            continue
        if info["collided"].any():
            return False
        if info["crop_switched"]:
            return "crop_switch"
        flying_pair = [slot for slot in pair if not landed[slot]]
        if trunc[flying_pair].any():
            return "pair_mission_timeout"
        if step < len(frames) and not np.array_equal(ended[unchanged], frame.ended[unchanged]):
            return "other_mission_end_changed"
        if not pair_landed:
            minimum_separation = min(minimum_separation, float(swept_pair_distances(before, final_pos)[drone, peer]))
        landed[flying_pair] = info["reached"][flying_pair]
        pair_landed = bool(landed[pair_slots].any())
        if landed[pair_slots].all():
            break
    if drone is None:
        return True
    if not pair_landed and np.linalg.norm(env.pos[drone] - env.pos[peer]) < WELL_CLEAR_DISTANCE:
        return False
    return minimum_separation, int(landed.sum())

def _counterfactual_steering(frames, pair, policy_actions) -> tuple[dict, set[str]]:
    """Return each drone's earliest successful intervention and any unresolved replay reasons."""
    if len(frames) < round(1.0 / DT):
        return {}, {"short_history"}
    live_python_rng, live_numpy_rng = random.getstate(), np.random.get_state()
    try:
        if _steering_replay(frames, pair, policy_actions) is not True:
            return {}, {"baseline_mismatch"}
        results = {}
        reasons = set()
        for drone, peer in (pair, pair[::-1]):
            interrupted = set()
            full_window = False
            for lead in (STEERING_REPLAY_STEPS, round(2.0 / DT), round(1.0 / DT)):
                if len(frames) < lead or any(frame.ended[list(pair)].any() for frame in frames[-lead:-1]):
                    continue
                full_window = True
                tail = frames[-lead:]
                if not _observes_steering_conflict(tail[0].env, drone, peer):
                    continue
                for maneuver in (0, -1, 1):
                    replay = _steering_replay(tail, pair, policy_actions, drone, maneuver)
                    if isinstance(replay, str):
                        interrupted.add(replay)
                    elif replay is not False:
                        separation, landed = replay
                        start = tail[0].env
                        owners = tuple(int(start.pad_approach_owner[start.station_id[i]]) for i in pair)
                        results[drone] = (lead * DT, separation, owners, landed)
                        break
                if drone in results:
                    break
            if drone not in results:
                reasons.update(interrupted if full_window else {"short_history"})
        return results, reasons
    finally:
        random.setstate(live_python_rng)
        np.random.set_state(live_numpy_rng)

@torch.no_grad()
def evaluate_multidrone_safety(trainer: EPOSelfPlayTrainer, geojson_paths: list[str],
                               n_scenarios: int = 10, steps: int = 2 * BENCHMARK_EPISODE_STEPS,
                               num_drones: int = NUM_DRONES) -> dict[str, float]:
    """Deterministic multi-UAV full-horizon safety and mission evaluation.

    Pair-steps indicate exposure; encounters count threshold entries separated
    by recovery above 1.25*WELL_CLEAR_DISTANCE or by respawn. An encounter is
    not an independent collision event or a statistically independent episode.
    """
    if n_scenarios <= 0 or steps <= 0:
        return {}
    if num_drones < 1:
        raise ValueError("num_drones must be >= 1")
    schedule = benchmark_scenario_schedule(len(geojson_paths), n_scenarios, "safety scenarios")
    env = make_benchmark_env(geojson_paths, num_drones=num_drones, realism=trainer.realism,
                               hazard_mode=trainer.envs[0].hazard_mode, hazard_stage=trainer.hazard_stage,
                               pedestrian_hazards=trainer.envs[0].pedestrian_hazards)
    counters = defaultdict(float)
    sources = tuple(env.sources)
    phi = trainer.phi[trainer.eval_phi:trainer.eval_phi + 1]
    release = ENCOUNTER_RELEASE_DISTANCE
    steering = Counter()

    def policy_actions(sim, observation):
        o = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE)
        a = trainer.policy.mean_action(o, phi.expand(o.shape[0], -1))
        return a.cpu().numpy(), trainer.act_hazards(sim, deterministic=True)

    for scenario, (map_index, mission_range) in enumerate(schedule, start=1):
        env.sources = [sources[map_index]]
        env.set_mission_range(*mission_range)
        obs, _ = env.reset()
        near_active = np.zeros((num_drones, num_drones), dtype=bool)
        well_active = np.zeros_like(near_active)
        replay = deque(maxlen=STEERING_REPLAY_STEPS)
        for step in range(1, steps + 1):
            before = env.pos.copy()
            actions, hazard_actions = policy_actions(env, obs)
            if num_drones > 1:
                frame = SteeringReplayFrame.capture(env, actions, hazard_actions)
                replay.append(frame)
            obs, _, terminated, truncated, info = env.step(actions, hazard_actions=hazard_actions)
            distances = swept_pair_distances(before, info["final_pos"])
            ended = terminated | truncated
            if num_drones > 1:
                frame.final_pos = info["final_pos"]
                frame.ended = ended
                if info["n_drone_collision_pairs"]:
                    frames = list(replay)
                    for i, j in zip(*np.nonzero(np.triu(distances < DRONE_COLLISION_DISTANCE, 1))):
                        pair = (int(i), int(j))
                        homes = frame.env.home[list(pair)]
                        near_pad = (np.linalg.norm(frame.final_pos[list(pair)] - homes, axis=1) < PAD_ZONE_RADIUS).any()
                        location = "near_pad" if near_pad else "open_air"
                        if info["crop_switched"]:
                            result, reasons = {}, {"crop_switch"}
                        else:
                            result, reasons = _counterfactual_steering(frames, pair, policy_actions)
                        category = "inconclusive" if reasons else ("neither", "one", "both")[len(result)]
                        steering[location, category] += 1
                        event = f"[steering] scenario {scenario} step {step} pair {pair} {location}"
                        harm, avoidance, shares, fallback, sensitive = _steering_harm_shares(frames, pair)
                        steering[location, "harm_reference_sensitive"] += int(sensitive)
                        steering[location, "harm_reference_agrees"] += int(not sensitive and not fallback[0])
                        for ref, name in enumerate(("previous_command", "coast")):
                            steering[location, f"harm_{name}_fallback"] += int(fallback[ref])
                            print(f"{event} {name} | harm {np.round(harm[ref], 2).tolist()} m | "
                                  f"avoidance {np.round(avoidance[ref], 2).tolist()} m | "
                                  f"shares {np.round(shares[ref], 3).tolist()} | "
                                  f"fallback {bool(fallback[ref])} | reference sensitive {sensitive}")
                        if reasons:
                            print(f"{event} inconclusive ({', '.join(sorted(reasons))})")
                            for reason in reasons:
                                steering[location, reason] += 1
                        for drone, (lead, separation, owners, landed) in result.items():
                            counters["steering_successes"] += 1
                            counters["steering_opportunities_with_landing"] += int(landed > 0)
                            counters["steering_lead_seconds"] += lead
                            counters["steering_min_separation_m"] += separation
                            i = pair.index(drone)
                            if owners[i] == drone:
                                counters["steering_pad_owner_opportunities"] += 1
                            if owners[i] == pair[1 - i]:
                                counters["steering_peer_pad_owner_opportunities"] += 1
                            print(f"{event} drone {drone} avoided collision in replay starting {lead:.1f}s before impact | "
                                  f"min separation {separation:.2f} m | assigned pad owners {owners} | "
                                  f"original missions landed {landed}")
                if info["crop_switched"]:
                    replay.clear()
            if info["crop_switched"]:
                ended = np.ones(num_drones, dtype=bool)
            # A new non-collision near miss is counted at first entry into [2, 6) m.
            near_entries = (distances >= DRONE_COLLISION_DISTANCE) & (distances < WELL_CLEAR_DISTANCE) & ~near_active
            np.fill_diagonal(near_entries, False)
            counters["near_miss_encounters"] += int(np.count_nonzero(np.triu(near_entries, 1)))
            near_active = (near_active | near_entries) & (distances < release)
            np.fill_diagonal(near_active, False)
            near_active[ended, :] = False
            near_active[:, ended] = False
            well_active, n_well = update_safety_encounters(
                well_active, distances, WELL_CLEAR_DISTANCE, release, ended)
                    # Near-misses exclude hard collisions; well-clear includes both.
            counters["well_clear_encounters"] += n_well
            counters["near_miss_pair_steps"] += info["n_drone_near_miss_pairs"]
            counters["collision_pair_steps"] += info["n_drone_collision_pairs"]
            counters["well_clear_pair_steps"] += info["n_well_clear_pairs"]
            counters["affected_collision_drone_steps"] += float(np.count_nonzero(info["drone_hit"]))
            counters["affected_near_miss_drone_steps"] += float(np.count_nonzero(info["drone_near_miss"]))
            counters["deliveries"] += float(np.count_nonzero(info["delivery_reached"]))
            counters["completed_missions"] += float(np.count_nonzero(info["reached"]))
            counters["all_collisions"] += float(np.count_nonzero(info["collided"]))
            counters["small_obstacle_collisions"] += info["n_small_obstacle_collisions"]
            counters["flight_distance_m"] += float(np.linalg.norm(info["final_pos"] - before, axis=1).sum())
            natural = terminated | (truncated & ~bool(info["crop_switched"]))
            counters["finished_missions"] += float(np.count_nonzero(natural))
            counters["timeouts"] += float(np.count_nonzero(truncated & natural))
            counters["forced_crop_interruptions"] += float(num_drones if info["crop_switched"] else 0)
        # All drones still flying at the end of a scenario are right-censored,
        # not scored as failures (the environment respawns after completion).
        counters["censored_at_horizon"] += float(num_drones)  # every active slot has a mission, even if just respawned
    total = float(n_scenarios * steps)
    drone_steps = total * num_drones
    drone_hours = drone_steps * DT / 3600.0
    flight_km = counters["flight_distance_m"] / 1000.0
    out = {"scenarios": n_scenarios, "steps_per_scenario": steps, "drones": num_drones,
           "simulated_drone_hours": drone_hours, "flight_distance_km": flight_km,
           "collision_pair_steps": counters["collision_pair_steps"],
           "near_miss_pair_steps": counters["near_miss_pair_steps"],
           "well_clear_pair_steps": counters["well_clear_pair_steps"],
           "well_clear_encounters": counters["well_clear_encounters"],
           "near_miss_encounters": counters["near_miss_encounters"],
           "collision_pair_steps_per_1000_steps": 1000 * counters["collision_pair_steps"] / total,
           "near_miss_pair_steps_per_1000_steps": 1000 * counters["near_miss_pair_steps"] / total,
           "well_clear_pair_steps_per_1000_steps": 1000 * counters["well_clear_pair_steps"] / total,
           "well_clear_encounters_per_drone_hour": counters["well_clear_encounters"] / max(drone_hours, 1e-12),
           "near_miss_encounters_per_drone_hour": counters["near_miss_encounters"] / max(drone_hours, 1e-12),
           "well_clear_encounters_per_1000_drone_km": (
               1000 * counters["well_clear_encounters"] / flight_km if flight_km > 0 else float("nan")),
           "near_miss_encounters_per_1000_drone_km": 1000 * counters["near_miss_encounters"] / flight_km if flight_km > 0 else float("nan"),
           "collision_drone_step_rate": counters["affected_collision_drone_steps"] / drone_steps,
           "near_miss_drone_step_rate": counters["affected_near_miss_drone_steps"] / drone_steps,
           "deliveries": counters["deliveries"], "completed_missions": counters["completed_missions"],
           "finished_missions": counters["finished_missions"],
           "censored_at_horizon": counters["censored_at_horizon"],
           "full_initial_mission_horizon": bool(steps >= env.max_episode_steps),
           "mission_time_limit_steps": env.max_episode_steps,
           "mission_success_rate": (counters["completed_missions"] / counters["finished_missions"]
                                    if counters["finished_missions"] else float("nan")),
           "timeouts": counters["timeouts"], "forced_crop_interruptions": counters["forced_crop_interruptions"],
           "all_collisions": counters["all_collisions"],
           "small_obstacle_collisions": counters["small_obstacle_collisions"],
           "steering_eval_latent": int(trainer.eval_phi),
           "steering_opportunities_with_landing": counters["steering_opportunities_with_landing"],
           "steering_pad_owner_opportunities": counters["steering_pad_owner_opportunities"],
           "steering_peer_pad_owner_opportunities": counters["steering_peer_pad_owner_opportunities"]}
    for location in ("near_pad", "open_air"):
        for category in ("neither", "one", "both", "inconclusive"):
            out[f"steering_{location}_{category}_pairs"] = steering[location, category]
        for reason in STEERING_REPLAY_REASONS:
            out[f"steering_{location}_inconclusive_{reason}_pairs"] = steering[location, reason]
        for outcome in ("reference_sensitive", "reference_agrees", "previous_command_fallback", "coast_fallback"):
            out[f"steering_{location}_harm_{outcome}_pairs"] = steering[location, f"harm_{outcome}"]
        pairs = sum(steering[location, category] for category in ("neither", "one", "both", "inconclusive"))
        for reference in ("previous_command", "coast"):
            out[f"steering_{location}_harm_{reference}_fallback_rate"] = (
                steering[location, f"harm_{reference}_fallback"] / pairs if pairs else float("nan"))
    if counters["steering_successes"]:
        for key in ("steering_lead_seconds", "steering_min_separation_m"):
            out[f"mean_{key}"] = counters[key] / counters["steering_successes"]
    return out
