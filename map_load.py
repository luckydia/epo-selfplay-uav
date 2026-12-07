#!/usr/bin/env python3
"""
Export urban maps from Overture Maps to GeoJSON: buildings with heights (meters)
plus small obstacles (poles, towers, lamps, ...) and line layers (power lines, roads, rail).

Pipeline
  1. For every candidate city a downtown window is downloaded and buildings are scored by
     how many have a usable height. The best N cities that pass the thresholds are exported.
  2. For each exported city the infrastructure and transportation layers are downloaded too.

Install:
    pip install overturemaps geopandas shapely pandas numpy pyarrow pyogrio

Usage:
    python export_overture_cities.py                        # test all candidates, export best 5
    python export_overture_cities.py --cities nyc chicago sf boston dc
    python export_overture_cities.py --no-lines             # skip roads / power-line layer
    python export_overture_cities.py --wgs84                # lon/lat instead of local UTM meters

Files written per city (default: local UTM meters):
    <city>_buildings.geojson  buildings only
    <city>_urban.geojson      buildings + small obstacles as polygons   <- load this in the simulator
                              properties: id, kind, height (m), height_source
    <city>_lines.geojson      power/communication lines + roads + rail (LineString), NOT solid obstacles

height_source values: "overture" (real value), "floors" (num_floors * floor_height),
                      "class_default" (ASSUMED height for a pole/tower class, see OBSTACLE_DEFAULTS).
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from overturemaps import core

# slug: (display name, lon, lat of downtown center)
CANDIDATES = {
    "nyc": ("New York (Midtown)", -73.9840, 40.7549),
    "chicago": ("Chicago (Loop)", -87.6278, 41.8819),
    "sf": ("San Francisco (Downtown)", -122.4020, 37.7879),
    "boston": ("Boston (Downtown)", -71.0605, 42.3554),
    "dc": ("Washington DC", -77.0365, 38.8977),
    "seattle": ("Seattle (Downtown)", -122.3321, 47.6062),
    "philadelphia": ("Philadelphia (Center City)", -75.1652, 39.9526),
    "las_vegas": ("Las Vegas (Strip)", -115.1728, 36.1147),
    "toronto": ("Toronto (Downtown)", -79.3830, 43.6479),
    "helsinki": ("Helsinki (Center)", 24.9384, 60.1699),
    "amsterdam": ("Amsterdam (Center)", 4.8936, 52.3728),
    "berlin": ("Berlin (Mitte)", 13.4050, 52.5200),
    "vancouver": ("Vancouver (Downtown)", -123.1207, 49.2827),
    "madrid": ("Madrid (Puerta del Sol)", -3.7038, 40.4169),
    "barcelona": ("Barcelona (Plaça de Catalunya)", 2.1701, 41.3870),
    "tokyo": ("Tokyo (Marunouchi)", 139.7661, 35.6812),
}

# Overture infrastructure `class` -> (assumed height m, assumed real radius m).
# Use these heights when Overture omits them.
OBSTACLE_DEFAULTS = {
    "street_lamp": (8.0, 0.3),
    "traffic_signals": (6.0, 0.3),
    "utility_pole": (10.0, 0.25),
    "power_pole": (12.0, 0.3),
    "communication_pole": (10.0, 0.25),
    "power_tower": (35.0, 2.0),
    "pylon": (35.0, 2.0),
    "communication_tower": (40.0, 3.0),
    "mobile_phone_tower": (35.0, 3.0),
    "water_tower": (30.0, 5.0),
    "watchtower": (15.0, 2.0),
    "silo": (25.0, 4.0),
    "storage_tank": (10.0, 5.0),
    "transformer": (3.0, 1.0),
    "substation": (6.0, 3.0),
}
# Wires hang at some height; stored as an attribute only (not turned into solid columns).
LINE_DEFAULT_HEIGHT = {"power_line": 15.0, "minor_line": 9.0, "communication_line": 8.0}
TRANSPORT_SUBTYPES = ["road", "rail"]


def bbox_from_center(lon, lat, size_km):
    half = size_km / 2.0
    dlat = half / 110.574
    dlon = half / (111.320 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def fetch_table(overture_type, bbox, retries=3):
    """Download one Overture type inside bbox (minx, miny, maxx, maxy) as a pyarrow table."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            reader = core.record_batch_reader(overture_type, bbox)
            if reader is None:
                return None
            table = reader.read_all()
            return table if table.num_rows else None
        except Exception as exc:  # Retry failed requests.
            last_err = exc
            print(f"    {overture_type}: download failed (attempt {attempt}/{retries}): {exc}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Could not download {overture_type} for bbox {bbox}: {last_err}")


def table_to_gdf(table, keep):
    cols = [c for c in keep if c in table.column_names]
    df = table.select(cols).to_pandas()
    geoms = shapely.from_wkb(df["geometry"].to_numpy())
    return gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=geoms, crs="EPSG:4326")


def filter_table_by_values(table, column, values):
    if column not in table.column_names:
        return None
    mask = pc.is_in(table[column], value_set=pa.array(sorted(values)))
    out = table.filter(mask)
    return out if out.num_rows else None


def fetch_buildings(bbox):
    table = fetch_table("building", bbox)
    if table is None:
        return None
    gdf = table_to_gdf(table, ["id", "geometry", "height", "num_floors"])
    for col in ("height", "num_floors"):
        if col not in gdf.columns:
            gdf[col] = np.nan
    return gdf


def clean_and_measure(gdf, floor_height, use_floors, min_area, min_height, max_height):
    """
    Returns (gdf_valid_in_utm, stats). gdf_valid has only buildings with usable height.
    Coverage is measured among buildings with footprint area >= min_area (sheds ignored).
    """
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
    gdf = gdf.explode(index_parts=False, ignore_index=True)
    gdf = gdf[gdf.geom_type == "Polygon"].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()

    utm = gdf.estimate_utm_crs()
    gdf = gdf.to_crs(utm)

    gdf = gdf[gdf.geometry.area >= min_area].copy()
    total = len(gdf)

    h = pd.to_numeric(gdf["height"], errors="coerce").to_numpy(dtype=float)
    src = np.where(np.isfinite(h) & (h > 0), "overture", "")

    if use_floors:
        floors = pd.to_numeric(gdf["num_floors"], errors="coerce").to_numpy(dtype=float)
        need = (src == "") & np.isfinite(floors) & (floors > 0)
        h = np.where(need, floors * floor_height, h)
        src = np.where(need, "floors", src)

    gdf["height"] = h
    gdf["height_source"] = src
    ok = np.isfinite(h) & (h >= min_height) & (h <= max_height) & (src != "")
    valid = gdf[ok].copy()

    stats = {
        "total": int(total),
        "valid": int(len(valid)),
        "coverage": float(len(valid) / total) if total else 0.0,
        "from_floors": int((valid["height_source"] == "floors").sum()),
        "median_h": float(valid["height"].median()) if len(valid) else 0.0,
        "p95_h": float(valid["height"].quantile(0.95)) if len(valid) else 0.0,
        "max_h": float(valid["height"].max()) if len(valid) else 0.0,
        "crs": utm.to_string(),
    }
    return valid, stats


# ----------------------------------------------------------------------------
# Obstacles (poles, towers, lamps) and line layers
# ----------------------------------------------------------------------------

EMPTY_OBS_COLS = ["id", "kind", "height", "height_source", "geometry"]
EMPTY_LINE_COLS = ["id", "kind", "class", "height", "geometry"]


def process_obstacles(infra, classes, min_radius, max_height, target_crs):
    """Point/polygon infrastructure -> polygon prisms with height. Points are inflated to min_radius."""
    obs = infra[infra["class"].isin(classes)].copy()
    obs = obs[obs.geom_type.isin(["Point", "MultiPoint", "Polygon", "MultiPolygon"])]
    if obs.empty:
        return gpd.GeoDataFrame(columns=EMPTY_OBS_COLS, geometry="geometry", crs=target_crs)
    obs = obs.reset_index(drop=True)

    default_h = obs["class"].map(lambda c: OBSTACLE_DEFAULTS[c][0]).to_numpy(dtype=float)
    default_r = obs["class"].map(lambda c: OBSTACLE_DEFAULTS[c][1]).to_numpy(dtype=float)
    if "height" in obs.columns:
        h = pd.to_numeric(obs["height"], errors="coerce").to_numpy(dtype=float)
    else:
        h = np.full(len(obs), np.nan)
    has = np.isfinite(h) & (h > 0) & (h <= max_height)
    obs["height"] = np.where(has, h, default_h)
    obs["height_source"] = np.where(has, "overture", "class_default")
    obs["kind"] = obs["class"]

    # Buffer in meters, so go to the metric CRS first.
    obs = obs.to_crs(target_crs)
    radius = np.maximum(default_r, min_radius)
    geoms = obs.geometry.to_numpy().copy()
    is_pt = obs.geom_type.isin(["Point", "MultiPoint"]).to_numpy()
    for i in np.where(is_pt)[0]:
        geoms[i] = geoms[i].buffer(float(radius[i]), quad_segs=4)
    obs["geometry"] = geoms
    obs = gpd.GeoDataFrame(obs, geometry="geometry", crs=target_crs)

    obs = obs.explode(index_parts=False, ignore_index=True)
    obs = obs[(obs.geom_type == "Polygon") & ~obs.geometry.is_empty]
    return obs[EMPTY_OBS_COLS].reset_index(drop=True)


def drop_hidden_obstacles(obs, buildings):
    """Remove obstacles lying on a building footprint that are not taller than that building."""
    if obs.empty or buildings.empty:
        return obs
    obs = obs.reset_index(drop=True)
    b = buildings[["height", "geometry"]].rename(columns={"height": "bh"})
    joined = gpd.sjoin(obs[["geometry"]], b, predicate="intersects", how="inner")
    if joined.empty:
        return obs
    cover = joined.groupby(level=0)["bh"].max().reindex(obs.index).fillna(-1.0)
    return obs[obs["height"].to_numpy() > cover.to_numpy()].reset_index(drop=True)


def process_lines(infra, segments, target_crs):
    """Power/communication lines (with hanging height) + roads/rail (height 0) as one line layer."""
    parts = []
    if infra is not None and not infra.empty:
        ln = infra[infra["class"].isin(LINE_DEFAULT_HEIGHT)].copy()
        ln = ln[ln.geom_type.isin(["LineString", "MultiLineString"])]
        if not ln.empty:
            ln["kind"] = ln["class"]
            ln["height"] = ln["class"].map(LINE_DEFAULT_HEIGHT).astype(float)
            parts.append(ln[["id", "kind", "class", "height", "geometry"]])
    if segments is not None and not segments.empty:
        sg = segments[segments.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if not sg.empty:
            sg["kind"] = sg["subtype"] if "subtype" in sg.columns else "road"
            sg["class"] = sg["class"] if "class" in sg.columns else ""
            sg["height"] = 0.0
            parts.append(sg[["id", "kind", "class", "height", "geometry"]])
    if not parts:
        return gpd.GeoDataFrame(columns=EMPTY_LINE_COLS, geometry="geometry", crs=target_crs)
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    return out.to_crs(target_crs)


def write_gdf(gdf, path, wgs84):
    if wgs84:
        gdf = gdf.to_crs("EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")
    return path.stat().st_size / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="*", default=None,
                    help=f"candidate slugs to test (default: all). Available: {', '.join(CANDIDATES)}")
    ap.add_argument("--top", type=int, default=12, help="how many cities to export")
    ap.add_argument("--size-km", type=float, default=15.0, help="side of the square downtown window")
    ap.add_argument("--out-dir", default="geojson_maps")
    ap.add_argument("--min-coverage", type=float, default=0.65,
                    help="min share of buildings with usable height (avoid holes in the map)")
    ap.add_argument("--min-buildings", type=int, default=1500, help="min buildings with height")
    ap.add_argument("--min-area", type=float, default=20.0, help="ignore footprints below this area, m^2")
    ap.add_argument("--min-height", type=float, default=2.0)
    ap.add_argument("--max-height", type=float, default=900.0)
    ap.add_argument("--floor-height", type=float, default=3.2, help="meters per floor for the fallback")
    ap.add_argument("--no-floors", action="store_true", help="disable num_floors fallback")
    ap.add_argument("--no-obstacles", action="store_true", help="skip poles/towers/lamps (no *_urban file)")
    ap.add_argument("--no-lines", action="store_true", help="skip the power-line / road / rail layer")
    ap.add_argument("--obstacle-classes", nargs="*", default=list(OBSTACLE_DEFAULTS),
                    help="infrastructure classes to turn into obstacles")
    ap.add_argument("--min-obstacle-radius", type=float, default=1.0,
                    help="keep-out radius (m) for point obstacles; real poles are thinner")
    ap.add_argument("--wgs84", action="store_true", help="write EPSG:4326 instead of local UTM meters")
    args = ap.parse_args()

    slugs = args.cities or list(CANDIDATES)
    unknown = [s for s in slugs if s not in CANDIDATES]
    if unknown:
        sys.exit(f"Unknown city slugs: {unknown}")
    bad_cls = [c for c in args.obstacle_classes if c not in OBSTACLE_DEFAULTS]
    if bad_cls:
        sys.exit(f"Unknown obstacle classes: {bad_cls}. Known: {list(OBSTACLE_DEFAULTS)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: score candidate cities by building-height coverage ----
    results = {}
    for slug in slugs:
        name, lon, lat = CANDIDATES[slug]
        bbox = bbox_from_center(lon, lat, args.size_km)
        print(f"[{slug}] {name}: downloading buildings, bbox {tuple(round(v, 4) for v in bbox)} ...")
        try:
            raw = fetch_buildings(bbox)
        except Exception as exc:
            print(f"    SKIPPED: {exc}")
            continue
        if raw is None:
            print("    SKIPPED: no buildings returned")
            continue
        valid, stats = clean_and_measure(
            raw, args.floor_height, not args.no_floors, args.min_area, args.min_height, args.max_height
        )
        stats["score"] = stats["valid"] * stats["coverage"]
        stats["passes"] = stats["coverage"] >= args.min_coverage and stats["valid"] >= args.min_buildings
        stats["bbox"] = bbox
        results[slug] = (valid, stats)
        print(f"    buildings={stats['total']}  with_height={stats['valid']} "
              f"({stats['coverage']:.0%}, {stats['from_floors']} from floors)  "
              f"median={stats['median_h']:.1f} m  p95={stats['p95_h']:.1f} m  max={stats['max_h']:.0f} m")

    if not results:
        sys.exit("No city could be downloaded.")

    print("\n=== Ranking (score = buildings_with_height * coverage) ===")
    ranked = sorted(results.items(), key=lambda kv: kv[1][1]["score"], reverse=True)
    for slug, (_, s) in ranked:
        flag = "PASS" if s["passes"] else "fail"
        print(f"{flag}  {slug:13s} valid={s['valid']:6d}  coverage={s['coverage']:.0%}  score={s['score']:.0f}")

    chosen = [(slug, r) for slug, r in ranked if r[1]["passes"]][: args.top]
    if len(chosen) < args.top:
        print(f"\nWARNING: only {len(chosen)} cities passed the thresholds "
              f"(coverage>={args.min_coverage:.0%}, buildings>={args.min_buildings}). "
              f"Add more candidates in CANDIDATES or lower --min-coverage.")
    if not chosen:
        sys.exit("Nothing to export.")

    # ---- Step 2: export buildings, then add obstacles and lines for chosen cities ----
    written = []
    for slug, (valid, s) in chosen:
        crs = valid.crs
        bld = valid[["id", "height", "height_source", "geometry"]].copy()
        bld["height"] = bld["height"].round(2)

        p = out_dir / f"{slug}_buildings.geojson"
        mb = write_gdf(bld, p, args.wgs84)
        print(f"\n[{slug}] wrote {p} ({len(bld)} buildings, {mb:.1f} MB)")
        main_file = p

        infra = segments = None
        if not (args.no_obstacles and args.no_lines):
            print(f"[{slug}] downloading infrastructure / transportation ...")
            try:
                t = fetch_table("infrastructure", s["bbox"])
                if t is not None:
                    wanted = set(args.obstacle_classes) | set(LINE_DEFAULT_HEIGHT)
                    t = filter_table_by_values(t, "class", wanted)
                if t is not None:
                    infra = table_to_gdf(t, ["id", "geometry", "class", "subtype", "height"])
                if not args.no_lines:
                    t2 = fetch_table("segment", s["bbox"])
                    if t2 is not None:
                        t2 = filter_table_by_values(t2, "subtype", TRANSPORT_SUBTYPES)
                    if t2 is not None:
                        segments = table_to_gdf(t2, ["id", "geometry", "subtype", "class"])
            except Exception as exc:
                print(f"    infrastructure/transport skipped: {exc}")

        if not args.no_obstacles:
            if infra is not None:
                obs = process_obstacles(infra, set(args.obstacle_classes), args.min_obstacle_radius,
                                        args.max_height, crs)
                n_all = len(obs)
                obs = drop_hidden_obstacles(obs, bld)
                obs["height"] = obs["height"].round(2)
            else:
                obs = gpd.GeoDataFrame(columns=EMPTY_OBS_COLS, geometry="geometry", crs=crs)
                n_all = 0
            bld_k = bld.copy()
            bld_k["kind"] = "building"
            urban = gpd.GeoDataFrame(
                pd.concat([bld_k[EMPTY_OBS_COLS], obs[EMPTY_OBS_COLS]], ignore_index=True),
                geometry="geometry", crs=crs,
            )
            pu = out_dir / f"{slug}_urban.geojson"
            mb = write_gdf(urban, pu, args.wgs84)
            kinds = obs["kind"].value_counts().to_dict() if len(obs) else {}
            print(f"[{slug}] wrote {pu} ({len(bld)} buildings + {len(obs)} obstacles "
                  f"[{n_all - len(obs)} hidden inside taller buildings dropped], {mb:.1f} MB)")
            print(f"    obstacles by kind: {kinds}")
            main_file = pu

        if not args.no_lines:
            lines = process_lines(infra, segments, crs)
            if len(lines):
                pl = out_dir / f"{slug}_lines.geojson"
                mb = write_gdf(lines, pl, args.wgs84)
                print(f"[{slug}] wrote {pl} ({len(lines)} line features, {mb:.1f} MB; kinds: "
                      f"{lines['kind'].value_counts().to_dict()})")

        written.append(str(main_file))

    print("\nFor the simulator configuration:")
    print("DEFAULT_GEOJSON_PATHS = [")
    for p in written:
        print(f'    "{p}",')
    print("]")
    print("The simulator expects a 'height' column in meters and metric coordinates (default UTM output).")


if __name__ == "__main__":
    main()
