"""Benchmark scenario scheduling, metrics, and CSV output."""


from pathlib import Path
from typing import Any
import csv
import math

import numpy as np

from ..config import BENCHMARK_MISSION_BINS, DIST_BIN_EDGES

def benchmark_scenario_schedule(map_count: int, scenario_count: int,
                                count_name: str = "problems") -> list[tuple[int, tuple[float, float]]]:
    """Visit every map in a distance band before moving to the next band."""
    if map_count < 1:
        raise ValueError("Select at least one benchmark map")
    if scenario_count < map_count:
        raise ValueError(f"{count_name} must be at least {map_count} to cover every selected map")
    return [
        (i % map_count, BENCHMARK_MISSION_BINS[(i // map_count) % len(BENCHMARK_MISSION_BINS)])
        for i in range(scenario_count)
    ]

def _bin_label(lo: float, hi: float) -> str:
    return f">{lo:.0f} m" if hi >= 1e8 else f"{lo:.0f}-{hi:.0f} m"

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate k / n (small samples: much better than +-sqrt(p(1-p)/n))."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)

def save_results_csv(rows: list[dict[str, Any]], save_path: str) -> None:
    if not rows:
        return
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r})
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

def summarize_benchmark(records: list[dict[str, Any]], algs: list[str],
                        distance_bins: tuple[tuple[float, float], ...] | None = None) -> dict[str, Any]:
    """Overall, paired, per-distance-bin and per-map statistics of a list of per-problem records."""
    def alg_stats(rs: list[dict[str, Any]]) -> dict[str, float]:
        n = len(rs)
        k = sum(1 for x in rs if x["success"])
        lo, hi = wilson_interval(k, n)
        ratios = [x["ratio"] for x in rs if x["success"]]
        return {
            "n": n, "success_rate": k / max(1, n), "ci_low": lo, "ci_high": hi,
            "collision_free_rate": float(np.mean([x["collision_free"] for x in rs])) if rs else float("nan"),
            "delivery_rate": float(np.mean([x.get("delivery_reached", False) for x in rs])) if rs else float("nan"),
            "landing_rate": (float(np.mean([x["landing_success"] for x in rs if x.get("landing_success") is not None]))
                             if any(x.get("landing_success") is not None for x in rs) else float("nan")),
            "mean_ratio_success": float(np.mean(ratios)) if ratios else float("nan"),
            "mean_time_sec": float(np.mean([x["time"] for x in rs])) if rs else float("nan"),
        }

    summary = {a: alg_stats([r["alg"][a] for r in records]) for a in algs}
    solved_all = [r for r in records if all(r["alg"][a]["success"] for a in algs)]
    paired: dict[str, Any] = {"n_paired": len(solved_all)}
    for a in algs:      # Path-length ratios on scenarios completed by every method.
        paired[a] = float(np.mean([r["alg"][a]["ratio"] for r in solved_all])) if solved_all else float("nan")
    by_bin: dict[str, dict[str, dict[str, float]]] = {}
    distance_key = "mission_direct" if distance_bins is not None else "d0"
    for lo, hi in distance_bins if distance_bins is not None else DIST_BIN_EDGES:
        sel = [r for r in records if lo <= r[distance_key] < hi]
        if sel:
            by_bin[_bin_label(lo, hi)] = {a: alg_stats([r["alg"][a] for r in sel]) for a in algs}
    by_map: dict[str, dict[str, dict[str, float]]] = {}
    for name in sorted({r["map"] for r in records}):
        sel = [r for r in records if r["map"] == name]
        by_map[name] = {a: alg_stats([r["alg"][a] for r in sel]) for a in algs}
    return {"summary": summary, "paired": paired, "by_bin": by_bin, "by_map": by_map}
