"""Rooftop station sampling, holding positions, and landing access."""


import math

import numpy as np

from ..config import (
    LANDING_MAX_SPEED,
    NUM_STATIONS,
    PAD_OCCUPANCY_STEPS,
    PAD_QUEUE_TRIGGER_RADIUS,
    PAD_RADIUS,
    ROOF_CLEARANCE,
    SPAWN_CLEARANCE,
    STATION_MIN_SEPARATION,
    STATION_POINT_ATTEMPTS,
    WELL_CLEAR_DISTANCE,
)
from ..maps.sources import _sample_point_in_polygon

def sample_stations(env) -> bool:
    """Try multiple points per roof; fixed pad layout for each successful crop."""
    pads = []
    buildings = list(env.map.buildings)
    np.random.shuffle(buildings)
    for b in buildings:
        if len(pads) == NUM_STATIONS:
            break
        z = float(b["height"] + ROOF_CLEARANCE)
        if z + 8.0 >= env.map.z_limit:
            continue
        for _ in range(STATION_POINT_ATTEMPTS):
            xy = _sample_point_in_polygon(b["polygon"])
            pad = np.array([xy[0], xy[1], z], dtype=np.float32)
            if not env._valid_station(pad):
                continue
            if any(np.linalg.norm(pad[:2] - q[:2]) < STATION_MIN_SEPARATION for q in pads):
                continue
            pads.append(pad)
            break
    if len(pads) != NUM_STATIONS:
        return False
    env.stations = np.stack(pads)
    env.pad_busy_until = np.zeros(NUM_STATIONS, dtype=np.int64)
    env.pad_approach_owner = np.full(NUM_STATIONS, -1, dtype=np.int32)
    return True

def pad_queue_position(env, i: int, sid: int) -> tuple[int, np.ndarray] | None:
    """Find a clear, separated holding slot above the shared return pad."""
    nslots = max(env.num_drones, 2)
    radius = max(12.0, (WELL_CLEAR_DISTANCE + 2.0) /
                 max(2.0 * math.sin(math.pi / nslots), 1e-6))
    pad = env.stations[sid]
    hold_z = min(float(pad[2] + 8.0), float(env.ceiling - 2.0))
    if hold_z <= float(pad[2] + 2.0):
        return None
    lo, hi, bot, top, zlo, zhi = env.map.bounds
    reserved = [env.pad_hold_slot[j] for j in range(env.num_drones)
                if j != i and env.pad_queued[j] and env.station_id[j] == sid]
    for slot in range(nslots):
        if slot in reserved:
            continue
        angle = 2.0 * math.pi * slot / nslots
        target = np.array([pad[0] + radius * math.cos(angle),
                           pad[1] + radius * math.sin(angle), hold_z], dtype=np.float32)
        if (target[0] <= lo or target[0] >= hi or target[1] <= bot or target[1] >= top
                or target[2] <= zlo or target[2] >= zhi
                or env.map.collides_many(target[None])[0]):
            continue
        if env.map.clearance_many(target[None])[0] < SPAWN_CLEARANCE:
            continue
        others = [j for j in range(env.num_drones) if j != i and env.active[j]]
        if others and np.min(np.linalg.norm(env.pos[others] - target, axis=1)) < WELL_CLEAR_DISTANCE + 2.0:
            continue
        return slot, target
    return None

def schedule_landings(env, home_dist: np.ndarray,
                       collided: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finish eligible landings and assign holding slots to waiting aircraft."""
    # A completed landing reserves the pad for the service cooldown.
    landing_candidate = ((env.mission_phase == 1) & (home_dist < PAD_RADIUS)
                         & ~collided & (np.linalg.norm(env.vel, axis=1) <= LANDING_MAX_SPEED))
    if env.fixed_missions:
        landing_candidate &= env.active
    reached = np.zeros(env.num_drones, dtype=bool)    # complete mission, not intermediate delivery
    queue_needed = np.zeros(env.num_drones, dtype=bool)
    for sid in range(NUM_STATIONS):
        candidates = np.flatnonzero(landing_candidate & (env.station_id == sid))
        owner = int(env.pad_approach_owner[sid])
        owner_candidate = candidates[candidates == owner] if owner >= 0 else np.empty(0, dtype=int)
        pad_open = env.steps >= env.pad_busy_until[sid] and owner < 0
        if candidates.size and (owner_candidate.size or pad_open):
            winner = (owner if owner_candidate.size else
                      int(candidates[np.argmin(home_dist[candidates])]))
            reached[winner] = True
            env.pad_busy_until[sid] = env.steps + PAD_OCCUPANCY_STEPS
            env.pad_approach_owner[sid] = -1
            queue_needed[candidates[candidates != winner]] = True
        elif candidates.size:
            queue_needed[candidates] = True

    # Reroute returners into separated aerial holding slots while the shared
    # pad is occupied.  The FIFO owner token releases one aircraft at a time.
    approach_owner = env.pad_approach_owner[env.station_id]
    pad_blocked = ((env.steps < env.pad_busy_until[env.station_id])
                   | ((approach_owner >= 0) & (approach_owner != np.arange(env.num_drones))))
    queue_needed |= ((env.mission_phase == 1) & (home_dist < PAD_QUEUE_TRIGGER_RADIUS)
                     & pad_blocked & ~reached & ~collided)
    if env.fixed_missions:
        queue_needed &= env.active
    newly_queued = np.zeros(env.num_drones, dtype=bool)
    for i in np.flatnonzero(queue_needed & ~env.pad_queued):
        sid = int(env.station_id[i])
        hold = env._pad_queue_position(int(i), sid)
        if hold is None:
            continue
        slot, target = hold
        env.pad_queued[i] = True
        env.pad_queue_since[i] = env.steps
        env.pad_hold_slot[i] = slot
        env.pad_hold_pos[i] = target
        env.goal[i] = target
        newly_queued[i] = True
    return reached, newly_queued
