"""Rasterized urban crops and static obstacle queries."""


from collections.abc import Iterator
from typing import Any
import math

import numpy as np

from ..config import (
    CEILING_FIXED,
    CLEARANCE_RADIUS,
    CROP_MARGIN,
    GOAL_ROOF_PROB,
    GOAL_SAMPLE_ATTEMPTS,
    GRID_RES,
    HOVER_ALT_MAX,
    HOVER_ALT_MIN,
    MAX_CROP_ATTEMPTS,
    MAX_CROP_RADIUS,
    MAX_RAY_OBSTACLES,
    MAX_SMALL_OBSTACLES,
    MAX_WIRE_SEGMENTS,
    RAY_RANGE,
    RAY_STEP,
    ROOF_CLEARANCE,
    SMALL_OBS_MARGIN,
    SMALL_OBS_TOP_MARGIN,
    SPAWN_CEILING_MARGIN,
    SPAWN_CLEARANCE,
    TALL_CROP_PROB,
    TALL_HEIGHT,
    TARGET_CROP_BUILDINGS,
    WIRE_BAND,
    WIRE_MISS_PROB,
    WIRE_RADIUS,
    WIRE_SENSE_RANGE,
)
from .sources import BuildingSource, _contains_xy, _sample_point_in_polygon, affinity

try:
    from scipy.ndimage import binary_dilation
except ImportError:  # pragma: no cover
    binary_dilation = None

def _ray_cylinders(p: np.ndarray, d: np.ndarray, cx, cy, cr, ch, valid: np.ndarray, tmax: float) -> np.ndarray:
    """Distance along each ray to vertical cylinders (axis cx, cy; radius cr; z in 0..ch).

    p is (N, 3), d is (N, R, 3) unit vectors, the cylinder arrays are (N, M) and valid (N, M) marks real
    entries among the padding. Returns (N, R, M), infinite where a ray misses.
    """
    ux, uy = (p[:, 0:1] - cx)[:, None, :], (p[:, 1:2] - cy)[:, None, :]    # (N, 1, M)
    dx, dy, dz = d[..., 0:1], d[..., 1:2], d[..., 2:3]                      # (N, R, 1)
    a = dx * dx + dy * dy
    b = ux * dx + uy * dy                                                   # (N, R, M)
    c = ux * ux + uy * uy - (cr * cr)[:, None, :]                           # (N, 1, M)
    disc = b * b - a * c
    horiz = a > 1e-9
    sq = np.sqrt(np.maximum(disc, 0.0))
    a_s = np.where(horiz, a, 1.0)
    t_lo = np.where(horiz, (-b - sq) / a_s, -1e9)
    t_hi = np.where(horiz, (-b + sq) / a_s, 1e9)
    ok = np.where(horiz, disc >= 0.0, c <= 0.0)
    nz = np.abs(dz) > 1e-9
    dz_s = np.where(nz, dz, 1.0)
    pz, top = p[:, 2][:, None, None], ch[:, None, :]
    tz1 = (0.0 - pz) / dz_s
    tz2 = (top - pz) / dz_s
    tz_lo = np.where(nz, np.minimum(tz1, tz2), np.where((pz >= 0.0) & (pz <= top), -1e9, 1e9))
    tz_hi = np.where(nz, np.maximum(tz1, tz2), 1e9)
    t_in = np.maximum(np.maximum(t_lo, tz_lo), 0.0)
    t_out = np.minimum(t_hi, tz_hi)
    hit = valid[:, None, :] & ok & (t_in <= t_out) & (t_in <= tmax)
    return np.where(hit, t_in, np.inf)

def _ray_walls(p: np.ndarray, d: np.ndarray, seg: np.ndarray, wz, valid: np.ndarray, band: float, tmax: float) -> np.ndarray:
    """Distance along each ray to thin vertical walls: xy segments (N, M, 4) with z in wz +- band.

    p is (N, 3), d is (N, R, 3), wz and valid are (N, M). Returns (N, R, M), infinite where a ray misses.
    """
    ex, ey = seg[..., 2] - seg[..., 0], seg[..., 3] - seg[..., 1]           # (N, M)
    wx, wy = seg[..., 0] - p[:, 0:1], seg[..., 1] - p[:, 1:2]
    dx, dy, dz = d[..., 0:1], d[..., 1:2], d[..., 2:3]                      # (N, R, 1)
    den = dx * ey[:, None, :] - dy * ex[:, None, :]                         # (N, R, M)
    ok = np.abs(den) > 1e-9
    den_s = np.where(ok, den, 1.0)
    t = (wx * ey - wy * ex)[:, None, :] / den_s
    s = (wx[:, None, :] * dy - wy[:, None, :] * dx) / den_s
    z = p[:, 2][:, None, None] + t * dz
    hit = valid[:, None, :] & ok & (t > 0.0) & (t <= tmax) & (s >= 0.0) & (s <= 1.0) & (np.abs(z - wz[:, None, :]) <= band)
    return np.where(hit, t, np.inf)

def _nearest_within(distance: np.ndarray, limit, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row of distance (N, K): indices of the `count` smallest entries below limit and a mask of the real ones."""
    key = np.where(distance < limit, distance, np.inf)
    if count >= key.shape[1]:
        index = np.broadcast_to(np.arange(key.shape[1]), key.shape)
    else:
        index = np.argpartition(key, count - 1, axis=1)[:, :count]
    return index, np.take_along_axis(key, index, axis=1) < np.inf

def _seg_dist2d(px: np.ndarray, py: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Horizontal distance from points (M,) to segments (W, 4), as an (M, W) array."""
    x1, y1, x2, y2 = seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3]
    abx, aby = x2 - x1, y2 - y1
    ab2 = np.maximum(abx * abx + aby * aby, 1e-9)
    t = np.clip(((px[:, None] - x1) * abx + (py[:, None] - y1) * aby) / ab2, 0.0, 1.0)
    return np.hypot(px[:, None] - (x1 + t * abx), py[:, None] - (y1 + t * aby))

class BuildingMap:
    """Crop-local height map, obstacle geometry, and collision and sensing queries.

    Each grid cell stores the tallest building covering it, or zero for free ground.
    """

    def __init__(
        self,
        source: BuildingSource,
        target_crop_buildings: int = TARGET_CROP_BUILDINGS,
        max_crop_radius: float = MAX_CROP_RADIUS,
        grid_res: float = GRID_RES,
        crop_width: float | None = None,
        *,
        crop_center: np.ndarray | None = None,
    ) -> None:
        self.target = int(target_crop_buildings)
        self.max_crop_radius = float(max_crop_radius)
        self.res = float(grid_res)
        self.crop_width = crop_width
        if crop_width is not None and crop_width <= 0:
            raise ValueError("A fixed crop width must be positive")
        self.buildings: list[dict[str, Any]] = []
        self.source: BuildingSource | None = None
        self.obs_xy, self.obs_r, self.obs_h, self.obs_kind = np.zeros((0, 2)), np.zeros(0, np.float32), np.zeros(0, np.float32), []
        self.wire_seg, self.wire_h, self.road_seg = np.zeros((0, 4)), np.zeros(0, np.float32), np.zeros((0, 4))
        self.resample_crop(source, crop_center=crop_center)

    # ---------- crop ----------
    def resample_crop(
        self, source: BuildingSource | None = None, *, crop_center: np.ndarray | None = None,
    ) -> None:
        if source is not None:
            self.source = source
        src = self.source
        prefer_tall = bool(np.random.rand() < TALL_CROP_PROB)
        if self.crop_width is None:
            if crop_center is not None:
                raise ValueError("A fixed crop center requires a crop width")
            idx, center, radius = src.sample_crop(
                self.target, self.max_crop_radius, MAX_CROP_ATTEMPTS, prefer_tall=prefer_tall)
        else:
            half = self.crop_width / 2
            radius = math.sqrt(2) * half
            bounds = src.footprint_bounds
            if crop_center is None:
                _, center, _ = src.sample_crop(1, self.max_crop_radius, 1, prefer_tall=prefer_tall)
                lower_edge, upper_edge = src.footprint_extent
                center = np.where(upper_edge - lower_edge >= self.crop_width,
                                  np.clip(center, lower_edge + half, upper_edge - half),
                                  (lower_edge + upper_edge) / 2)
            else:
                center = np.asarray(crop_center, dtype=np.float64)
            # Include footprints that cross the crop edge and the raster's inflation margin.
            lower = center - half - self.res / 2
            upper = center + half + self.res / 2
            idx = np.flatnonzero(((bounds[:, :2] <= upper) & (bounds[:, 2:] >= lower)).all(axis=1))
        cx, cy = float(center[0]), float(center[1])
        polys = [affinity.translate(src.polygons[int(i)], xoff=-cx, yoff=-cy) for i in idx]
        heights = [float(src.heights[int(i)]) for i in idx]
        self.buildings = [{"polygon": p, "height": h} for p, h in zip(polys, heights)]
        self.crop_center = np.array([cx, cy])
        self.crop_radius = radius
        self._build_raster()

    def _build_raster(self) -> None:
        if self.crop_width is None:
            b = np.array([p["polygon"].bounds for p in self.buildings], dtype=np.float64)
            xmin, ymin = b[:, :2].min(axis=0) - CROP_MARGIN
            xmax, ymax = b[:, 2:].max(axis=0) + CROP_MARGIN
        else:
            xmax = ymax = self.crop_width / 2
            xmin = ymin = -xmax
        res = self.res
        self.nx = int(math.ceil((xmax - xmin) / res))
        self.ny = int(math.ceil((ymax - ymin) / res))
        xmax = xmin + self.nx * res
        ymax = ymin + self.ny * res
        self.xmin, self.ymin = xmin, ymin
        self.max_height = max(float(p["height"]) for p in self.buildings)
        zmax = float(CEILING_FIXED)                      # upper bound of the simulated airspace
        self.bounds = (xmin, xmax, ymin, ymax, 0.0, zmax)
        heights = np.array([float(p["height"]) for p in self.buildings])
        self.bcent = np.array([[p["polygon"].centroid.x, p["polygon"].centroid.y] for p in self.buildings],
                              dtype=np.float64)          # precomputed: goal sampling must not call shapely per building
        self.n_tall = int((heights >= TALL_HEIGHT).sum())
        self.mean_height = float(heights.mean())
        self.ceiling_target = zmax
        self.z_limit = zmax              # effective ceiling; the environment blends it between zmax and ceiling_target

        self.H = np.zeros((self.nx, self.ny), dtype=np.float32)
        xc = xmin + (np.arange(self.nx) + 0.5) * res
        yc = ymin + (np.arange(self.ny) + 0.5) * res
        for bld in sorted(self.buildings, key=lambda q: q["height"]):
            poly = bld["polygon"].buffer(0.5 * res)      # conservative: ~1 m safety inflation
            minx, miny, maxx, maxy = poly.bounds
            i0 = max(0, int((minx - xmin) // res))
            i1 = min(self.nx, int((maxx - xmin) // res) + 1)
            j0 = max(0, int((miny - ymin) // res))
            j1 = min(self.ny, int((maxy - ymin) // res) + 1)
            if i1 <= i0 or j1 <= j0:
                continue
            gx, gy = np.meshgrid(xc[i0:i1], yc[j0:j1], indexing="ij")
            mask = _contains_xy(poly, gx.ravel(), gy.ravel()).reshape(gx.shape)
            if not mask.any():                            # very thin building: mark the cell of its centre
                rp = bld["polygon"].representative_point()
                ci = int(np.clip((rp.x - xmin) // res, 0, self.nx - 1))
                cj = int(np.clip((rp.y - ymin) // res, 0, self.ny - 1))
                self.H[ci, cj] = max(self.H[ci, cj], bld["height"])
                continue
            sub = self.H[i0:i1, j0:j1]
            np.maximum(sub, np.where(mask, np.float32(bld["height"]), np.float32(0.0)), out=sub)
        self._select_small()

    def _select_small(self) -> None:
        """Small obstacles, wires and road segments of the current crop (crop-local coordinates)."""
        src = self.source
        off = np.asarray(self.crop_center, dtype=np.float64)
        xmin, xmax, ymin, ymax = self.bounds[:4]
        self.obs_xy, self.obs_r, self.obs_h, self.obs_kind = np.zeros((0, 2)), np.zeros(0, np.float32), np.zeros(0, np.float32), []
        self.wire_seg, self.wire_h, self.road_seg = np.zeros((0, 4)), np.zeros(0, np.float32), np.zeros((0, 4))
        if len(src.obs_h):
            xy = src.obs_xy - off
            idx = np.flatnonzero((xy[:, 0] > xmin) & (xy[:, 0] < xmax) & (xy[:, 1] > ymin) & (xy[:, 1] < ymax))
            if len(idx) > MAX_SMALL_OBSTACLES:
                idx = np.random.choice(idx, MAX_SMALL_OBSTACLES, replace=False)
            self.obs_xy, self.obs_r = xy[idx], src.obs_r[idx].astype(np.float32)
            self.obs_h, self.obs_kind = src.obs_h[idx], [src.obs_kind[i] for i in idx]

        def pick(seg_world: np.ndarray, cap: int):
            if len(seg_world) == 0:
                return np.zeros(0, dtype=np.int64), np.zeros((0, 4))
            seg = np.concatenate([seg_world[:, 0:2] - off, seg_world[:, 2:4] - off], axis=1)
            lo_x, hi_x = np.minimum(seg[:, 0], seg[:, 2]), np.maximum(seg[:, 0], seg[:, 2])
            lo_y, hi_y = np.minimum(seg[:, 1], seg[:, 3]), np.maximum(seg[:, 1], seg[:, 3])
            idx = np.flatnonzero((hi_x > xmin) & (lo_x < xmax) & (hi_y > ymin) & (lo_y < ymax))
            if len(idx) > cap:
                idx = np.random.choice(idx, cap, replace=False)
            return idx, seg[idx]

        idx, seg = pick(src.wire_seg, MAX_WIRE_SEGMENTS)
        self.wire_seg = seg
        self.wire_h = src.wire_h[idx] if len(idx) else np.zeros(0, np.float32)
        self.road_seg = pick(src.road_seg, 2000)[1]

    # ---------- queries (all vectorised) ----------
    def height_at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ix = np.floor((x - self.xmin) / self.res).astype(np.int64)
        iy = np.floor((y - self.ymin) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        h = np.zeros(ix.shape, dtype=np.float32)
        h[inside] = self.H[ix[inside], iy[inside]]
        return h, inside

    def collides_many(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        hit = self._raster_collides_many(points)
        if len(self.obs_h) or len(self.wire_h):
            hit |= self.small_collides_many(points)
        return hit

    def _raster_collides_many(self, points: np.ndarray) -> np.ndarray:
        h, inside = self.height_at(points[:, 0], points[:, 1])
        return inside & (h > 0.0) & (points[:, 2] <= h)

    def small_collides_many(self, points: np.ndarray) -> np.ndarray:
        """Poles / lamps / towers (cylinders) and wires (thin walls at their hanging height)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        hit = np.zeros(len(pts), dtype=bool)
        if len(self.obs_h):
            d = np.hypot(pts[:, None, 0] - self.obs_xy[None, :, 0], pts[:, None, 1] - self.obs_xy[None, :, 1])
            hit |= ((d < self.obs_r[None, :] + SMALL_OBS_MARGIN)
                    & (pts[:, None, 2] <= self.obs_h[None, :] + SMALL_OBS_TOP_MARGIN)).any(axis=1)
        if len(self.wire_h):
            d = _seg_dist2d(pts[:, 0], pts[:, 1], self.wire_seg)
            hit |= ((d < WIRE_RADIUS) & (np.abs(pts[:, None, 2] - self.wire_h[None, :]) < WIRE_BAND)).any(axis=1)
        return hit

    def small_clearance_many(self, points: np.ndarray) -> np.ndarray:
        """3D distance to the nearest small obstacle / wire surface, capped at CLEARANCE_RADIUS."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(pts), CLEARANCE_RADIUS, dtype=np.float64)
        if len(self.obs_h):
            d = np.hypot(pts[:, None, 0] - self.obs_xy[None, :, 0], pts[:, None, 1] - self.obs_xy[None, :, 1])
            dist = np.hypot(np.maximum(d - self.obs_r[None, :], 0.0), np.maximum(pts[:, None, 2] - self.obs_h[None, :], 0.0))
            out = np.minimum(out, dist.min(axis=1))
        if len(self.wire_h):
            d = _seg_dist2d(pts[:, 0], pts[:, 1], self.wire_seg)
            dist = np.hypot(np.maximum(d - WIRE_RADIUS, 0.0), np.maximum(np.abs(pts[:, None, 2] - self.wire_h[None, :]) - WIRE_BAND, 0.0))
            out = np.minimum(out, dist.min(axis=1))
        return out.astype(np.float32)

    def out_of_bounds_many(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points).reshape(-1, 3)
        xmin, xmax, ymin, ymax, zmin, _ = self.bounds
        zmax = self.z_limit
        ok = (
            (points[:, 0] >= xmin) & (points[:, 0] <= xmax)
            & (points[:, 1] >= ymin) & (points[:, 1] <= ymax)
            & (points[:, 2] >= zmin) & (points[:, 2] <= zmax)
        )
        return ~ok

    def clearance_many(self, points: np.ndarray) -> np.ndarray:
        """True 3D distance to the nearest building prism (capped at CLEARANCE_RADIUS)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        R = int(round(CLEARANCE_RADIUS / self.res))
        out = np.full(len(points), CLEARANCE_RADIUS, dtype=np.float32)
        if len(points):
            # (n, 2R+1, 2R+1) window of height-map cells around every point; cells outside the map are masked.
            offsets = np.arange(-R, R + 1)
            ci = np.floor((points[:, 0] - self.xmin) / self.res).astype(np.int64)[:, None] + offsets
            cj = np.floor((points[:, 1] - self.ymin) / self.res).astype(np.int64)[:, None] + offsets
            inside = ((ci >= 0) & (ci < self.nx))[:, :, None] & ((cj >= 0) & (cj < self.ny))[:, None, :]
            heights = self.H[np.clip(ci, 0, self.nx - 1)[:, :, None], np.clip(cj, 0, self.ny - 1)[:, None, :]]
            gx = self.xmin + (ci + 0.5) * self.res - points[:, 0:1]
            gy = self.ymin + (cj + 0.5) * self.res - points[:, 1:2]
            dxy = np.maximum(np.hypot(gx[:, :, None], gy[:, None, :]) - 0.5 * self.res, 0.0)
            dz = np.maximum(points[:, 2, None, None] - heights, 0.0)
            dist = np.where(inside & (heights > 0.0), np.hypot(dxy, dz), np.inf)
            out = np.minimum(dist.reshape(len(points), -1).min(axis=1), CLEARANCE_RADIUS).astype(np.float32)
        if len(self.obs_h) or len(self.wire_h):
            out = np.minimum(out, self.small_clearance_many(points))
        return out

    def cast_rays(self, pos: np.ndarray, dirs: np.ndarray, rng: np.random.RandomState | None = None,
                  max_range: float = RAY_RANGE) -> np.ndarray:
        """
        Range sensor. pos is (N, 3), dirs (N, R, 3) unit vectors; returns the (N, R) distance [m] to the first obstacle, at most
        RAY_RANGE. A ray is stopped by a building (height map), the ground, the ceiling and the map border.
        """
        ts = RAY_STEP * (np.arange(int(round(max_range / RAY_STEP))) + 1.0)                     # (S,)
        P = pos[:, None, None, :] + dirs[:, :, None, :] * ts[None, None, :, None]               # (N, R, S, 3)
        h, inside = self.height_at(P[..., 0], P[..., 1])
        z = P[..., 2]
        hit = (~inside) | (z <= self.bounds[4]) | (z >= self.z_limit) | ((h > 0.0) & (z <= h))
        first = hit.argmax(axis=-1)
        dist = np.where(hit.any(axis=-1), np.maximum(ts[first] - 0.5 * RAY_STEP, 0.0), max_range).astype(np.float64)
        if len(self.obs_h) or len(self.wire_h):
            self._rays_small(pos, dirs, dist, rng, max_range)
        return dist.astype(np.float32)

    def _rays_small(self, pos: np.ndarray, dirs: np.ndarray, dist: np.ndarray, rng: np.random.RandomState | None,
                    max_range: float = RAY_RANGE) -> None:
        """Analytic ray casts against nearby poles (cylinders) and wires (walls); updates dist (N, R) in place."""
        if len(self.obs_h):
            xy_dist = np.hypot(pos[:, None, 0] - self.obs_xy[None, :, 0], pos[:, None, 1] - self.obs_xy[None, :, 1])
            near, valid = _nearest_within(xy_dist, max_range + self.obs_r, MAX_RAY_OBSTACLES)
            t = _ray_cylinders(pos, dirs, self.obs_xy[near, 0], self.obs_xy[near, 1], self.obs_r[near],
                               self.obs_h[near], valid, max_range)
            np.minimum(dist, t.min(axis=2), out=dist)
        if len(self.wire_h):
            wire_dist = _seg_dist2d(pos[:, 0], pos[:, 1], self.wire_seg)
            near, valid = _nearest_within(wire_dist, WIRE_SENSE_RANGE, MAX_RAY_OBSTACLES)
            t = _ray_walls(pos, dirs, self.wire_seg[near], self.wire_h[near], valid, WIRE_BAND, WIRE_SENSE_RANGE)
            if WIRE_MISS_PROB > 0.0:                       # thin wires are easy to miss
                miss = (rng if rng is not None else np.random).rand(*t.shape) < WIRE_MISS_PROB
                t = np.where(miss, np.inf, t)
            np.minimum(dist, t.min(axis=2), out=dist)

    def line_of_sight_many(self, origins: np.ndarray, targets: np.ndarray, max_range: float) -> np.ndarray:
        """True where nothing blocks the straight line from an origin to its target (1 m tolerance); one ray per pair."""
        delta = np.asarray(targets, dtype=np.float64) - np.asarray(origins, dtype=np.float64)
        distance = np.linalg.norm(delta, axis=1)
        directions = (delta / np.maximum(distance, 1e-6)[:, None])[:, None, :]
        first_hit = self.cast_rays(np.asarray(origins, dtype=np.float64), directions, max_range=max_range)[:, 0]
        return first_hit + 1.0 >= distance

    def small_block_mask(self, alt: float, margin: float, ncx: int, ncy: int, cell: float) -> np.ndarray:
        """Coarse-grid cells (origin xmin, ymin; size cell) blocked at flight altitude `alt` by poles / towers / wires."""
        mask = np.zeros((ncx, ncy), dtype=bool)

        def mark(x: float, y: float, rad: float) -> None:
            i0, i1 = int(math.floor((x - rad - self.xmin) / cell)), int(math.floor((x + rad - self.xmin) / cell))
            j0, j1 = int(math.floor((y - rad - self.ymin) / cell)), int(math.floor((y + rad - self.ymin) / cell))
            mask[max(i0, 0):min(i1, ncx - 1) + 1, max(j0, 0):min(j1, ncy - 1) + 1] = True

        for (x, y), r, h in zip(self.obs_xy, self.obs_r, self.obs_h):
            if h + SMALL_OBS_TOP_MARGIN >= alt - margin:
                mark(float(x), float(y), float(r) + SMALL_OBS_MARGIN + 1.0)
        for seg, wh in zip(self.wire_seg, self.wire_h):
            if abs(alt - wh) < WIRE_BAND + margin:
                n = max(2, int(np.hypot(seg[2] - seg[0], seg[3] - seg[1]) / (0.5 * cell)) + 1)
                for t in np.linspace(0.0, 1.0, n):
                    mark(seg[0] + t * (seg[2] - seg[0]), seg[1] + t * (seg[3] - seg[1]), WIRE_RADIUS + 1.0)
        return mask

    # ---------- sampling ----------
    def sample_start(self, alt_min: float, alt_max: float) -> np.ndarray:
        xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
        hi = min(alt_max, self.z_limit - SPAWN_CEILING_MARGIN, zmax - 1.0)
        lo = min(max(alt_min, zmin + 1.0), hi - 1.0)
        for _ in range(300):
            p = np.array(
                [np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax), np.random.uniform(lo, hi)],
                dtype=np.float32,
            )
            if self.collides_many(p[None])[0]:
                continue
            if self.clearance_many(p[None])[0] < SPAWN_CLEARANCE:
                continue
            return p
        return np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, hi], dtype=np.float32)

    def sample_goal(
        self,
        start: np.ndarray,
        min_dist: float,
        max_dist: float,
        roof_probability: float = GOAL_ROOF_PROB,
        home: np.ndarray | None = None,
        mission_max: float | None = None,
        mission_min: float = 0.0,
    ) -> np.ndarray:
        """
        Roof pad (roof + ROOF_CLEARANCE) or air hover point (HOVER_ALT_MIN..MAX above ground, free of buildings).
        There are no street-level goals: delivery drones do not descend between pedestrians. The 3D distance to `start`
        is in [min_dist, max_dist] when a mission bound is supplied. Mission
        bounds apply to the sum of the direct outbound and return legs.
        """
        xmin, xmax, ymin, ymax, _, _ = self.bounds
        constrained = mission_max is not None or mission_min > 0
        if constrained and home is None:
            raise ValueError("home is required when mission_max is set")
        if mission_max is not None and np.linalg.norm(start - home) > mission_max:
            raise RuntimeError("Start is farther from home than the mission distance budget")
        best, best_gap = None, float("inf")
        # Short goal ranges (full-mission cap or a small max_dist) sample LOCALLY around the start; this makes the
        # early curriculum and the short benchmark bins feasible without hundreds of rejected samples.
        span = max(xmax - xmin, ymax - ymin)
        local = mission_min == 0 and (mission_max is not None or max_dist < 0.5 * span)
        reach = mission_max * 0.65 if mission_max is not None else max_dist
        rmax = min(mission_max * 0.4, max_dist) if mission_max is not None else max_dist
        if local:
            roof_pool = np.flatnonzero(np.linalg.norm(self.bcent - start[None, :2], axis=1) <= reach)
        else:
            roof_pool = np.arange(len(self.buildings))
        for _ in range(GOAL_SAMPLE_ATTEMPTS):
            roof = roof_pool.size > 0 and np.random.rand() < (max(roof_probability, 0.7) if constrained else roof_probability)
            if roof:
                b = self.buildings[int(roof_pool[np.random.randint(roof_pool.size)])]
                xy = _sample_point_in_polygon(b["polygon"])
                goal = np.array([xy[0], xy[1], b["height"] + ROOF_CLEARANCE], dtype=np.float32)
            else:
                z = np.random.uniform(HOVER_ALT_MIN, max(HOVER_ALT_MIN + 1.0, min(HOVER_ALT_MAX, self.z_limit - 3.0)))
                if local:
                    angle = np.random.uniform(0.0, 2 * np.pi)
                    radius = np.random.uniform(0.0, rmax)
                    xy = start[:2] + radius * np.array([np.cos(angle), np.sin(angle)])
                else:
                    xy = np.array([np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax)])
                goal = np.array([xy[0], xy[1], z], dtype=np.float32)
            if self.collides_many(goal[None])[0] or self.out_of_bounds_many(goal[None])[0]:
                continue
            if goal[2] > self.z_limit - 3.0:              # roofs above the ceiling are not valid goals
                continue
            if not roof and self.clearance_many(goal[None])[0] < SPAWN_CLEARANCE:
                continue
            d = float(np.linalg.norm(goal - start))
            if constrained:
                mission_distance = d + float(np.linalg.norm(goal - home))
                exceeds_cap = mission_max is not None and (
                    mission_distance >= mission_max if mission_min > 0 else mission_distance > mission_max + 1e-5
                )
                if mission_distance < mission_min or exceeds_cap:
                    continue
            gap = max(min_dist - d, d - max_dist, 0.0)
            if constrained and gap > 0.0:
                continue
            if gap < best_gap:
                best, best_gap = goal, gap
            if gap == 0.0:
                break
        if best is None:
            raise RuntimeError("No collision-free delivery goal found after sampling; crop unsuitable")
        return best

    def get_building_vertices(self) -> Iterator[tuple[np.ndarray, float]]:
        for b in self.buildings:
            yield np.array(b["polygon"].exterior.coords, dtype=np.float32), float(b["height"])

    def crop_info(self) -> dict[str, Any]:
        return {
            "num_buildings": len(self.buildings),
            "crop_radius": float(self.crop_radius),
            "grid": (self.nx, self.ny),
            "ceiling_target": float(self.ceiling_target),
            "n_tall": int(self.n_tall),
            "n_small": int(len(self.obs_h)),
            "n_wire_seg": int(len(self.wire_h)),
            "max_height": float(self.max_height),
            "mean_height": float(self.mean_height),
            "map": self.source.name if self.source is not None else None,
        }
