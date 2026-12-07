"""Swept separation and route geometry."""


import numpy as np

from ..config import DT
from ..maps.building_map import BuildingMap

def swept_pair_distances(old_pos: np.ndarray, new_pos: np.ndarray) -> np.ndarray:
    """Closest synchronized 3D pair separation during a single simulation step.

    Agents move linearly from old_pos to new_pos over common normalized time t in
    [0, 1]. The pair minimum is ||r0 + t*dr|| with t clamped to [0, 1].
    Diagonal distances are infinite; both halves of the matrix are symmetric.
    """
    p0 = np.asarray(old_pos, dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(new_pos, dtype=np.float64).reshape(-1, 3)
    if p0.shape != p1.shape:
        raise ValueError("old_pos and new_pos must have identical (N, 3) shape")
    r0 = p0[:, None, :] - p0[None, :, :]
    motion = p1 - p0
    dr = motion[:, None, :] - motion[None, :, :]
    denom = np.sum(dr * dr, axis=-1)
    numer = -np.sum(r0 * dr, axis=-1)
    t = np.clip(np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-12), 0.0, 1.0)
    d = np.linalg.norm(r0 + t[..., None] * dr, axis=-1)
    np.fill_diagonal(d, np.inf)
    return d

def swept_distances_to_actors(old_pos: np.ndarray, new_pos: np.ndarray,
                              actors_old: np.ndarray, actors_new: np.ndarray) -> np.ndarray:
    """Synchronized closest 3D approach between N moving agents and H moving actors, as an (N, H) array."""
    p0 = np.asarray(old_pos, dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(new_pos, dtype=np.float64).reshape(-1, 3)
    a0 = np.asarray(actors_old, dtype=np.float64).reshape(-1, 3)
    a1 = np.asarray(actors_new, dtype=np.float64).reshape(-1, 3)
    r0 = p0[:, None, :] - a0[None, :, :]
    dr = (p1 - p0)[:, None, :] - (a1 - a0)[None, :, :]
    denom = np.sum(dr * dr, axis=-1)
    tau = np.clip(np.divide(-np.sum(r0 * dr, axis=-1), denom,
                            out=np.zeros_like(denom), where=denom > 1e-12), 0.0, 1.0)
    return np.linalg.norm(r0 + tau[..., None] * dr, axis=-1)

def route_encounter_distance(p1, q1, P2: np.ndarray, Q2: np.ndarray, n: int = 24) -> float:
    """
    Time-aware version: both drones fly their straight route at the same speed, how close do they get at the same
    moment? (Routes that cross in space but are passed at different times do not count.)
    """
    p1, q1 = np.asarray(p1, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    P2, Q2 = np.asarray(P2, dtype=np.float64).reshape(-1, 3), np.asarray(Q2, dtype=np.float64).reshape(-1, 3)
    d1 = q1 - p1
    L1 = max(float(np.linalg.norm(d1)), 1e-6)
    D2 = Q2 - P2
    L2 = np.maximum(np.linalg.norm(D2, axis=1), 1e-6)
    tau = np.linspace(0.0, max(L1, float(L2.max())), n)                       # distance flown at a common speed
    A = p1[None, :] + (d1 / L1)[None, :] * np.minimum(tau, L1)[:, None]                         # (n, 3)
    B = P2[:, None, :] + (D2 / L2[:, None])[:, None, :] * np.minimum(tau[None, :], L2[:, None])[:, :, None]   # (J, n, 3)
    return float(np.linalg.norm(A[None] - B, axis=-1).min())

def _departure_track(start: np.ndarray, goal: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Positions of a drone flying straight to `goal`, one row per cumulative flight distance in `distances`."""
    direction = goal - start
    length = np.linalg.norm(direction)
    return start + np.minimum(distances, length)[:, None] * direction / max(length, 1e-8)

def _closest_approach(route_a: np.ndarray, route_b: np.ndarray) -> tuple[float, float]:
    """Smallest gap between two time-aligned routes and the time in seconds at which it occurs."""
    relative = route_b - route_a
    change = np.diff(relative, axis=0)
    fraction = np.clip(-np.sum(relative[:-1] * change, axis=1) /
                       np.maximum(np.sum(change * change, axis=1), 1e-8), 0, 1)
    gaps = np.linalg.norm(relative[:-1] + fraction[:, None] * change, axis=1)
    index = int(gaps.argmin())
    return gaps[index], (index + fraction[index]) * DT

def segment_is_free(bmap: BuildingMap, p0: np.ndarray, p1: np.ndarray) -> bool:
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    n = max(2, int(np.linalg.norm(p1 - p0) / (0.5 * bmap.res)) + 2)
    pts = p0[None] + np.linspace(0.0, 1.0, n)[:, None] * (p1 - p0)[None]
    return not (bmap.out_of_bounds_many(pts).any() or bmap.collides_many(pts).any())
