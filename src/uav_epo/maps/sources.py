"""Projected map data, synthetic maps, and shared worker map storage."""


from functools import cached_property
from pathlib import Path
from typing import Any
import math
import tempfile
import time

import numpy as np

from ..config import (
    MAP_HEIGHT_SCALE,
    MIN_BUILDING_HEIGHT,
    ROAD_KINDS,
    SMALL_OBS_MAX_RADIUS,
    TALL_HEIGHT,
    WIRE_KINDS,
    logger,
)

try:
    import shapely
    from shapely.geometry import LineString, MultiPoint, Point
    from shapely import affinity, wkb
    from shapely.ops import unary_union
    from shapely.prepared import prep
except ImportError:  # pragma: no cover
    shapely = None
    LineString = MultiPoint = Point = unary_union = prep = None
    affinity = None
    wkb = None

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None

try:
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    cKDTree = None

def _contains_xy(polygon, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorised point-in-polygon test (Shapely 2 with fallbacks)."""
    if shapely is not None and hasattr(shapely, "contains_xy"):
        return np.asarray(shapely.contains_xy(polygon, xs, ys))
    try:
        from shapely import vectorized
        return np.asarray(vectorized.contains(polygon, xs, ys))
    except (ImportError, AttributeError):
        return np.array([polygon.contains(Point(float(x), float(y))) for x, y in zip(xs, ys)], dtype=bool)

def _choose_height_column(columns) -> str:
    preferred = ["height_avg", "height_MS", "height_FM", "height", "HEIGHT", "Height"]
    for col in preferred:
        if col in columns:
            return col
    raise ValueError(f"No building height column found. Expected one of: {preferred}.")

def _resolve_map_path(path: str | Path) -> Path:
    map_path = Path(path)
    if map_path.is_absolute() or map_path.is_file():
        return map_path
    project_root = Path(__file__).resolve().parents[3]
    project_path = project_root / map_path
    return project_path if project_path.is_file() else map_path


def _sibling_lines_path(path: Path) -> str | None:
    """Path of <slug>_lines.geojson next to a <slug>_urban or <slug>_buildings file, if it exists."""
    for tag in ("_urban", "_buildings"):
        if tag in path.name:
            cand = path.with_name(path.name.replace(tag, "_lines"))
            if cand.exists():
                return str(cand)
    return None

def _make_obstacle_dict(x, y, r_eq, h, kinds, small) -> dict[str, Any]:
    """Arrays of the SMALL obstacles (equivalent radius < SMALL_OBS_MAX_RADIUS) as vertical cylinders."""
    small = np.asarray(small, dtype=bool)
    r = np.clip(np.asarray(r_eq, dtype=np.float64), 0.25, SMALL_OBS_MAX_RADIUS)
    return {
        "xy": np.stack([np.asarray(x, dtype=np.float64)[small], np.asarray(y, dtype=np.float64)[small]], axis=1),
        "r": r[small].astype(np.float32),
        "h": np.asarray(h, dtype=np.float32)[small],
        "kind": [k for k, m in zip(kinds, small) if m],
    }

def _segments_from_lines(geoms) -> tuple[np.ndarray, np.ndarray]:
    """Split LineStrings into (S, 4) segments [x1, y1, x2, y2] and return the index of the line each segment belongs to."""
    segs, owner = [], []
    for gi, g in enumerate(geoms):
        xy = np.asarray(g.coords, dtype=np.float64)[:, :2]
        if len(xy) >= 2:
            segs.append(np.concatenate([xy[:-1], xy[1:]], axis=1))
            owner.append(np.full(len(xy) - 1, gi, dtype=np.int64))
    if not segs:
        return np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
    return np.concatenate(segs), np.concatenate(owner)

def _load_lines(path: str, utm, height_scale: float) -> tuple[dict[str, Any], np.ndarray]:
    """Load wires and road centerlines from <city>_lines.geojson. Rail lines are not pedestrian routes."""
    lg = gpd.read_file(path)
    if utm is not None:
        lg = lg.set_crs(utm) if lg.crs is None else lg.to_crs(utm)
    lg = lg[lg.geometry.notna() & ~lg.geometry.is_empty]
    lg = lg.explode(index_parts=False)
    lg = lg[lg.geometry.geom_type == "LineString"]
    n = len(lg)
    kinds = lg["kind"].astype(str).str.lower().values if "kind" in lg.columns else np.array(["road"] * n)
    hts = (lg["height"].astype(float).fillna(0.0).values * float(height_scale)) if "height" in lg.columns else np.zeros(n)
    geoms = list(lg.geometry.values)
    wm = np.isin(kinds, WIRE_KINDS) & (hts > 0.0)
    rm = np.isin(kinds, ROAD_KINDS)
    wseg, wown = _segments_from_lines([g for g, m in zip(geoms, wm) if m])
    rseg, _ = _segments_from_lines([g for g, m in zip(geoms, rm) if m])
    wires = {"seg": wseg, "h": hts[wm][wown].astype(np.float32) if len(wown) else np.zeros(0, dtype=np.float32),
             "kind": list(kinds[wm][wown]) if len(wown) else []}
    return wires, rseg

class BuildingSource:
    """Projected buildings and obstacles for one map, with a centroid index for crop sampling."""

    def __init__(
        self,
        polygons: list[Any],
        heights: np.ndarray,
        name: str = "synthetic",
        obstacles: dict[str, Any] | None = None,
        wires: dict[str, Any] | None = None,
        roads: np.ndarray | None = None,
    ) -> None:
        if len(polygons) == 0:
            raise ValueError("No valid buildings.")
        self.name = name
        self.polygons = list(polygons)
        self.heights = np.maximum(np.asarray(heights, dtype=np.float32), MIN_BUILDING_HEIGHT)
        try:
            arr = np.empty(len(self.polygons), dtype=object)
            arr[:] = self.polygons
            c = shapely.centroid(arr)
            self.centroids = np.stack([shapely.get_x(c), shapely.get_y(c)], axis=1).astype(np.float64)
        except (AttributeError, TypeError):
            self.centroids = np.array([[p.centroid.x, p.centroid.y] for p in self.polygons], dtype=np.float64)
        self.tree = cKDTree(self.centroids) if cKDTree is not None else None
        self.tall_idx = np.flatnonzero(self.heights >= TALL_HEIGHT)      # crop centres for the high-rise mix
        # small static obstacles: vertical cylinders; wires: thin walls at the hanging height; roads: pedestrian paths
        ob = obstacles or {}
        self.obs_xy = np.asarray(ob.get("xy", np.zeros((0, 2))), dtype=np.float64).reshape(-1, 2)
        self.obs_r = np.asarray(ob.get("r", np.zeros(0)), dtype=np.float32)
        self.obs_h = np.asarray(ob.get("h", np.zeros(0)), dtype=np.float32)
        self.obs_kind = list(ob.get("kind", []))
        wr = wires or {}
        self.wire_seg = np.asarray(wr.get("seg", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        self.wire_h = np.asarray(wr.get("h", np.zeros(0)), dtype=np.float32)
        self.wire_kind = list(wr.get("kind", []))
        self.road_seg = np.asarray(roads if roads is not None else np.zeros((0, 4)), dtype=np.float64).reshape(-1, 4)

    @cached_property
    def footprint_bounds(self) -> np.ndarray:
        """(n, 4) array of footprint bounds [minx, miny, maxx, maxy]; computed on first use."""
        geometry = np.empty(len(self.polygons), dtype=object)
        geometry[:] = self.polygons
        return shapely.bounds(geometry) if hasattr(shapely, "bounds") else np.array([p.bounds for p in self.polygons])

    @cached_property
    def footprint_extent(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower-left and upper-right corner of all footprints."""
        return self.footprint_bounds[:, :2].min(axis=0), self.footprint_bounds[:, 2:].max(axis=0)

    @classmethod
    def from_geojson(
        cls, path: str, height_scale: float | None = None, lines_path: str | None = None
    ) -> "BuildingSource":
        """
        Reads <city>_urban.geojson (map_load.py): rows with kind == 'building' become buildings, every other kind
        (street_lamp, utility_pole, power_tower, ...) a small obstacle. A sibling <city>_lines.geojson adds wires and
        roads. Files without a `kind` column (plain building files) work as before.
        """
        if gpd is None:
            raise ImportError("geopandas is required: pip install geopandas shapely")
        t0 = time.time()
        source_path = _resolve_map_path(path)
        gdf = gpd.read_file(source_path)
        col = _choose_height_column(gdf.columns)

        # Reproject to metres before applying distance thresholds.
        if gdf.crs is None:
            b = gdf.total_bounds
            if np.all(np.abs(b) <= 180.0):
                logger.info(f"[map] {path}: no CRS and lon/lat-like coordinates -> assuming EPSG:4326")
                gdf = gdf.set_crs(epsg=4326)
        utm = None
        if gdf.crs is not None:
            utm = gdf.estimate_utm_crs()
            gdf = gdf.to_crs(utm)

        h = gdf[col].astype(float).replace([np.inf, -np.inf], np.nan)
        median = float(h.median()) if h.notna().any() else 10.0
        gdf = gdf.assign(_h=h.fillna(median).values)
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        invalid = ~gdf.geometry.is_valid
        if invalid.any():                                   # buffer(0) repairs most invalid footprints
            gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
        gdf = gdf.explode(index_parts=False)                # split MultiPolygons into Polygons (the height is copied)
        gdf = gdf[~gdf.geometry.is_empty & (gdf.geometry.geom_type == "Polygon")]

        scale = MAP_HEIGHT_SCALE.get(Path(path).name, 1.0) if height_scale is None else height_scale
        obstacles, extra_polys, extra_h = None, [], []
        gdf_all = gdf
        if "kind" in gdf.columns:
            try:
                is_b = gdf["kind"].astype(str).str.lower() == "building"
                og, gdf = gdf[~is_b], gdf[is_b]
                if len(og):
                    r_eq = np.sqrt(og.geometry.area.values / np.pi)
                    cen = og.geometry.centroid
                    oh = og["_h"].values.astype(np.float32) * float(scale)          # no 3 m floor: lamps are 6-8 m
                    small = r_eq < SMALL_OBS_MAX_RADIUS
                    obstacles = _make_obstacle_dict(cen.x.values, cen.y.values, r_eq, oh, list(og["kind"].astype(str)), small)
                    big = og[~small]                                                # wide footprints behave like buildings
                    extra_polys = list(big.geometry.values)
                    extra_h = list(big["_h"].values.astype(np.float32) * float(scale))
            except Exception as exc:                        # noqa: BLE001 - fall back to a buildings-only map
                logger.warning(f"[map] {path}: could not split obstacles from buildings ({exc}); using buildings only")
                gdf, obstacles, extra_polys, extra_h = gdf_all, None, [], []
        heights = np.concatenate([gdf["_h"].values.astype(np.float32) * float(scale), np.array(extra_h, dtype=np.float32)])
        polys = list(gdf.geometry.values) + extra_polys

        wires = roads = None
        lp = _resolve_map_path(lines_path) if lines_path else _sibling_lines_path(source_path)
        if lp is not None:
            try:
                wires, roads = _load_lines(lp, utm, float(scale))
            except Exception as exc:                        # noqa: BLE001 - a broken lines file must not stop training
                logger.warning(f"[map] could not read lines file {lp}: {exc}")
        src = cls(polys, heights, name=str(path), obstacles=obstacles, wires=wires, roads=roads)
        b = gdf.total_bounds
        kinds: dict[str, int] = {}
        for k in src.obs_kind:
            kinds[k] = kinds.get(k, 0) + 1
        logger.info(
            f"[map] {Path(path).name}: {len(polys)} buildings, height column '{col}' x{scale}, "
            f"height min/median/max = {src.heights.min():.1f}/{np.median(src.heights):.1f}/{src.heights.max():.1f} m, "
            f"extent = {b[2] - b[0]:.0f} x {b[3] - b[1]:.0f} m, loaded in {time.time() - t0:.1f}s\n"
            f"      small obstacles: {len(src.obs_h)} {kinds} | wire segments: {len(src.wire_h)} |"
            f" road segments: {len(src.road_seg)}"
        )
        return src

    def sample_crop(
        self, target: int, max_radius: float, attempts: int, prefer_tall: bool = False
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """k nearest buildings around a random centre (a tall building if prefer_tall); prefers compact crops."""
        n = len(self.polygons)
        k = min(int(target), n)
        use_tall = bool(prefer_tall) and len(self.tall_idx) > 0
        best = None
        for _ in range(attempts):
            c = self.centroids[int(self.tall_idx[np.random.randint(len(self.tall_idx))]) if use_tall
                               else np.random.randint(n)]
            if self.tree is not None:
                d, idx = self.tree.query(c, k=k)
                d, idx = np.atleast_1d(d), np.atleast_1d(idx)
            else:
                dist = np.linalg.norm(self.centroids - c, axis=1)
                idx = np.argpartition(dist, k - 1)[:k]
                d = dist[idx]
            radius = float(np.max(d))
            if best is None or radius < best[0]:
                best = (radius, idx, c.copy())
            if radius <= max_radius:
                break
        radius, idx, c = best
        return idx, c, radius

def make_synthetic_source(
    blocks: int = 12, pitch: float = 40.0, size: float = 25.0, seed: int = 0, static_obstacles: bool = True
) -> BuildingSource:
    """Generate a seeded city with districts, varied parcels and road geometry."""
    if shapely is None:
        raise ImportError("shapely is required: pip install shapely")
    if blocks < 1 or not 0 < size < pitch:
        raise ValueError("Synthetic maps need at least one block and 0 < size < pitch")
    from shapely.geometry import Polygon

    rng = np.random.RandomState(seed)
    extent = blocks * pitch

    def street_grid():
        spacing = rng.uniform(0.84, 1.16, blocks)
        edges = np.r_[0.0, np.cumsum(spacing)] * (extent / spacing.sum())
        widths = (pitch - size) * rng.uniform(0.65, 1.1, blocks + 1)
        widths[5:-1:5] = (pitch - size) * 1.5
        return edges, np.minimum(widths, np.diff(edges).min() * 0.7)

    x_edges, x_widths = street_grid()
    y_edges, y_widths = street_grid()
    footprints = (
        ((0, 0), (1, 0), (1, 1), (0, 1)),                                  # rectangular
        ((0, 0), (1, 0), (1, .42), (.52, .42), (.52, 1), (0, 1)),            # L
        ((0, 0), (1, 0), (1, 1), (.74, 1), (.74, .42), (.29, .42), (.29, 1), (0, 1)),  # U
        ((.2, 0), (1, 0), (1, .78), (.78, 1), (0, 1), (0, .2)),              # chamfered
    )
    downtown = rng.uniform([0.38, 0.38], [0.62, 0.62])
    polys, heights = [], []
    for i in range(blocks):
        for j in range(blocks):
            lower = np.array([x_edges[i] + x_widths[i] / 2, y_edges[j] + y_widths[j] / 2])
            upper = np.array([x_edges[i + 1] - x_widths[i + 1] / 2, y_edges[j + 1] - y_widths[j + 1] / 2])
            distance = np.linalg.norm((lower + upper) / (2 * extent) - downtown)
            density = math.exp(-0.5 * (distance / 0.23) ** 2)
            if (i, j) != (blocks // 2, blocks // 2) and rng.rand() < 0.04 + 0.08 * (1.0 - density):
                continue  # pocket park or vacant lot
            parcel = upper - lower
            dimensions = parcel * rng.uniform(0.63, 0.91, 2)
            origin = lower + (parcel - dimensions) * rng.uniform(0.25, 0.75, 2)
            footprint = np.array(footprints[rng.choice(len(footprints), p=[0.48, 0.22, 0.12, 0.18])])
            if rng.rand() < 0.5:
                footprint = footprint[:, ::-1]
            if rng.rand() < 0.5:
                footprint[:, 0] = 1 - footprint[:, 0]
            polys.append(Polygon(origin + footprint * dimensions))
            floors = max(1, round(2 + 17 * density + rng.normal(0, 2.8)))
            if density > 0.7 and rng.rand() < 0.16:
                floors += rng.randint(5, 13)
            heights.append(min(100.0, floors * rng.uniform(3.0, 3.8) + 1.0))

    obstacles = wires = roads = None
    if static_obstacles:
        positions, radii, prop_heights, kinds = [], [], [], []
        wire_segments, wire_heights, road_segments = [], [], []
        for axis, (edges, widths) in enumerate(((x_edges, x_widths), (y_edges, y_widths))):
            def point(cross, along):
                return (cross, along) if axis == 0 else (along, cross)

            for k, center in enumerate(edges[1:-1], start=1):
                road_segments.append((*point(center, 0.0), *point(center, extent)))
                utility_route = k % 3 == 1
                side = -1 if k % 2 else 1
                roadside = center + side * widths[k] * 0.32
                spacing = rng.uniform(25, 45) if utility_route else rng.uniform(22, 34)
                support_heights = []
                supports = np.arange(spacing / 2, extent, spacing)
                for along in supports:
                    height = rng.uniform(10, 13) if utility_route else rng.uniform(5, 9)
                    positions.append(point(roadside, along))
                    radii.append(rng.uniform(0.35, 0.65) if utility_route else rng.uniform(0.18, 0.30))
                    prop_heights.append(height)
                    support_heights.append(height)
                    kinds.append("utility_pole" if utility_route else "street_lamp")
                if utility_route:
                    for a, b, ha, hb in zip(supports[:-1], supports[1:], support_heights[:-1], support_heights[1:]):
                        wire_segments.append((*point(roadside, a), *point(roadside, b)))
                        wire_heights.append(min(ha, hb) - 1.5)
        obstacles = {"xy": np.asarray(positions), "r": radii, "h": prop_heights, "kind": kinds}
        wires = {"seg": np.asarray(wire_segments), "h": wire_heights, "kind": ["minor_line"] * len(wire_segments)}
        roads = np.asarray(road_segments)
    return BuildingSource(polys, np.array(heights), name="synthetic", obstacles=obstacles, wires=wires, roads=roads)

_SOURCE_CACHE: dict[str, BuildingSource] = {}

def get_building_source(path: str) -> BuildingSource:
    if path not in _SOURCE_CACHE:
        _SOURCE_CACHE[path] = make_synthetic_source() if path == "synthetic" else BuildingSource.from_geojson(path)
    return _SOURCE_CACHE[path]

class _MappedPolygons:
    """Decode a footprint from shared WKB only when it is included in a crop."""

    def __init__(self, directory: Path) -> None:
        self.data = np.memmap(directory / "footprints.wkb", dtype=np.uint8, mode="r")
        self.offsets = np.load(directory / "footprint_offsets.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, stop = self.offsets[index], self.offsets[index + 1]
        return wkb.loads(self.data[start:stop].tobytes())

class _RolloutMapStore:
    """Own the read-only map files until all rollout workers have closed."""

    _ARRAY_FIELDS = ("heights", "centroids", "tall_idx", "obs_xy", "obs_r", "obs_h",
                     "obs_kind", "wire_seg", "wire_h", "wire_kind", "road_seg")

    def __init__(self) -> None:
        self.directory = tempfile.TemporaryDirectory(prefix="epo-rollout-maps-")
        self.paths: dict[str, Path] = {}

    def prepare(self, paths: list[str]) -> dict[str, Path]:
        for path in paths:
            if path in self.paths:
                continue
            source = get_building_source(path)
            directory = Path(self.directory.name) / str(len(self.paths))
            directory.mkdir(exist_ok=True)
            self._write_source(source, directory)
            self.paths[path] = directory
        return {path: self.paths[path] for path in paths}

    @classmethod
    def _write_source(cls, source: BuildingSource, directory: Path) -> None:
        for field in cls._ARRAY_FIELDS:
            np.save(directory / f"{field}.npy", np.asarray(getattr(source, field)), allow_pickle=False)
        polygons = source.polygons
        offsets = np.zeros(len(polygons) + 1, dtype=np.int64)
        with (directory / "footprints.wkb").open("wb") as file:
            for start in range(0, len(polygons), 4096):
                chunk = polygons[start:start + 4096]
                records = shapely.to_wkb(chunk) if hasattr(shapely, "to_wkb") else [poly.wkb for poly in chunk]
                sizes = np.fromiter(map(len, records), dtype=np.int64, count=len(chunk))
                offsets[start + 1:start + len(chunk) + 1] = offsets[start] + sizes.cumsum()
                file.write(b"".join(records))
        np.save(directory / "footprint_offsets.npy", offsets, allow_pickle=False)

    @classmethod
    def open_source(cls, path: str, directory: Path) -> BuildingSource:
        source = BuildingSource.__new__(BuildingSource)
        source.name = str(path)
        source.polygons = _MappedPolygons(directory)
        for field in cls._ARRAY_FIELDS:
            setattr(source, field, np.load(directory / f"{field}.npy", mmap_mode="r", allow_pickle=False))
        # Only the small search index and the currently decoded crop are worker-local.
        source.tree = cKDTree(source.centroids) if cKDTree is not None else None
        return source

    def close(self) -> None:
        self.directory.cleanup()

def _sample_point_in_polygon(polygon, max_attempts: int = 30) -> np.ndarray:
    minx, miny, maxx, maxy = polygon.bounds
    for _ in range(max_attempts):
        x = np.random.uniform(minx, maxx)
        y = np.random.uniform(miny, maxy)
        if polygon.contains(Point(float(x), float(y))):
            return np.array([x, y], dtype=np.float32)
    rp = polygon.representative_point()
    return np.array([rp.x, rp.y], dtype=np.float32)
