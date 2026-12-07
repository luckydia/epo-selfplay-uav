"""Figure styles, map rendering, and training and population plots."""


from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt
import numpy as np

from ..config import IMG_DIR, LOG_DIR, _wandb_active, logger, wandb
from ..maps.building_map import BuildingMap

if TYPE_CHECKING:
    from ..envs.drone_env import MultiDroneBuildingEnv
    from ..training.epo_trainer import EPOSelfPlayTrainer


plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.edgecolor": "white",
    "text.color": "black", "axes.labelcolor": "black",
    "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "grid.color": "0.75", "grid.linestyle": "--", "grid.linewidth": 0.5,
    "lines.linewidth": 1.7, "font.size": 9,
    "savefig.dpi": 300, "legend.frameon": True,
    "legend.edgecolor": "0.3", "legend.facecolor": "white",
})

_PRINT_COLORS = ("#174A78", "#A33A30", "#216B51", "#653F83", "#9A6100",
                 "#245D78", "#7D354D", "#435321", "#553D27", "#525252",
                 "#1F6674", "#8A4932", "#384A91")

_PRINT_LINES = ("-", "--", "-.", (0, (6, 2)), (0, (3, 2, 1, 2)))

_PRINT_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*")

def _print_color(index: int) -> str:
    return _PRINT_COLORS[int(index) % len(_PRINT_COLORS)]

def _bw_style(index: int, npoints: int = 0) -> dict:
    """Color + an independent line pattern and marker; identifiable in monochrome."""
    idx = int(index)
    return {"color": _print_color(idx), "linestyle": _PRINT_LINES[idx % len(_PRINT_LINES)],
            "marker": _PRINT_MARKERS[idx % len(_PRINT_MARKERS)],
            "markersize": 4, "markerfacecolor": "white", "markeredgewidth": 1.1,
            "markevery": max(1, int(npoints) // 12) if npoints else 8}

def _bw_legend(ax, **kwargs) -> Legend:
    """White legend with black border for both paper and digital plots."""
    return ax.legend(facecolor="white", edgecolor="black", framealpha=1, **kwargs)

def _fill_topdown_buildings(ax, buildings) -> None:
    """Fill building footprints coloured by height; `buildings` is a list of (footprint coordinates, height)."""
    if not buildings:
        return
    heights = [h for _, h in buildings]
    norm = Normalize(vmin=min(heights), vmax=max(heights) + 1e-6)
    cmap = plt.get_cmap("magma")
    for coords, h in buildings:
        ax.fill(coords[:, 0], coords[:, 1], color=cmap(0.12 + 0.65 * norm(h)), alpha=0.5, ec="black", lw=0.3)

def plot_eval_topdown(traj: dict[str, Any]) -> Figure:
    """Top-down evaluation with color and print-safe outcome patterns."""
    fig = Figure(figsize=(7, 7))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    _fill_topdown_buildings(ax, traj["buildings"])
    track, goal, first_done, kind = traj["track"], traj["goal"], traj["first_done"], traj["kind"]
    outcome = {1: ("goal reached", "-", "o", _print_color(2)),
               2: ("collision", "--", "s", _print_color(1)),
               0: ("unfinished / timeout", "-.", "D", _print_color(3))}
    for i in range(track.shape[1]):
        end = int(first_done[i]) if first_done[i] >= 0 else track.shape[0] - 1
        p = track[:end + 1, i]
        k = int(kind[i]) if first_done[i] >= 0 else 0
        _, ls, mk, clr = outcome.get(k, outcome[0])
        ax.plot(p[:, 0], p[:, 1], color=clr, ls=ls, lw=1.6,
                marker=mk, ms=4, mfc="white", markevery=max(1, len(p)//12))
        ax.plot(p[0, 0], p[0, 1], marker="^", ls="none", color="black", ms=6, mfc="white")
        ax.plot(goal[i, 0], goal[i, 1], marker="x", ls="none", color="black", ms=7)
    proxies = [Line2D([], [], color=clr, ls=ls, marker=mk, mfc="white", label=name)
               for name, ls, mk, clr in outcome.values()]
    proxies += [Line2D([], [], color="black", ls="none", marker="^", mfc="white", label="start"),
                Line2D([], [], color="black", ls="none", marker="x", label="goal")]
    _bw_legend(ax, handles=proxies, fontsize=7, loc="best")
    ax.set_aspect("equal")
    ax.set_title(f"Eval crop {traj['crop_number']} | {traj['map_name']} | phi_{traj['phi_index']}")
    fig.tight_layout()
    return fig

def _finish_fig(fig, save_path=None, show: bool = False, dpi: int = 300) -> str | Path | None:
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=dpi, facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path

def _log_media(name: str, path, video: bool = False) -> None:
    """Send a saved figure / gif to the active wandb run (no-op without a run)."""
    if path is None or not _wandb_active():
        return
    wandb.log({name: wandb.Video(str(path), format="gif") if video else wandb.Image(str(path))})

def draw_buildings(ax, bmap: BuildingMap, roof_alpha: float = 0.35, wall_alpha: float = 0.12) -> None:
    """3D: buildings, plus poles (vertical lines) and wires (lines at their hanging height)."""
    buildings = list(bmap.get_building_vertices())
    if buildings:
        heights = [h for _, h in buildings]
        norm = Normalize(vmin=min(heights), vmax=max(heights) + 1e-6)
        cmap = plt.get_cmap("magma")
        for coords, h in buildings:
            x, y = coords[:, 0], coords[:, 1]
            color = cmap(0.12 + 0.65 * norm(h))
            roof = [list(zip(x, y, np.full(len(x), h)))]
            ax.add_collection3d(Poly3DCollection(roof, facecolors=color, edgecolors="black", linewidths=0.2, alpha=roof_alpha))
            for i in range(len(x) - 1):
                wall = [[(x[i], y[i], 0.0), (x[i + 1], y[i + 1], 0.0), (x[i + 1], y[i + 1], h), (x[i], y[i], h)]]
                ax.add_collection3d(Poly3DCollection(wall, facecolors=color, edgecolors="black", linewidths=0.1, alpha=wall_alpha))
    for (x, y), h in list(zip(bmap.obs_xy, bmap.obs_h))[:300]:
        ax.plot([x, x], [y, y], [0.0, h], color="#555555", ls="-.", lw=1.0)
    for seg, wh in list(zip(bmap.wire_seg, bmap.wire_h))[:300]:
        ax.plot([seg[0], seg[2]], [seg[1], seg[3]], [wh, wh], color="#784D33", ls="--", lw=0.7, alpha=0.8)

def _draw_topdown_buildings(ax, bmap: BuildingMap) -> None:
    """Top-down: buildings, dashed roads/wires, and small obstacles (squares)."""
    _fill_topdown_buildings(ax, list(bmap.get_building_vertices()))
    if len(bmap.road_seg):
        ax.add_collection(LineCollection([[(seg[0], seg[1]), (seg[2], seg[3])] for seg in bmap.road_seg[:2000]],
                                         colors="0.65", linestyles="--", linewidths=0.7, zorder=1))
    if len(bmap.wire_seg):
        ax.add_collection(LineCollection([[(seg[0], seg[1]), (seg[2], seg[3])] for seg in bmap.wire_seg[:600]],
                                         colors="#784D33", linestyles="--", linewidths=0.7, alpha=0.7, zorder=2))
    if len(bmap.obs_h):
        ax.scatter(bmap.obs_xy[:, 0], bmap.obs_xy[:, 1], s=6, c="#553D27", marker="s", zorder=3)

def plot_height_map(env: MultiDroneBuildingEnv, save_path=None, show: bool = False) -> str | Path | None:
    """Debug view of the rasterised crop: height map, building outlines, drones (^) and goals (x)."""
    m = env.map
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m.H.T, origin="lower", cmap="magma",
                   extent=(m.xmin, m.xmin + m.nx * m.res, m.ymin, m.ymin + m.ny * m.res))
    fig.colorbar(im, ax=ax, label="height [m]")
    for coords, _ in m.get_building_vertices():
        ax.plot(coords[:, 0], coords[:, 1], color="black", lw=0.55, alpha=0.85)
    ax.scatter(env.pos[:, 0], env.pos[:, 1], marker="^", facecolors="white", edgecolors=_print_color(0), s=55, label="drones", zorder=5)
    ax.scatter(env.goal[:, 0], env.goal[:, 1], marker="x", c=_print_color(1), s=55, label="goals", zorder=5)
    ax.set_title(f"{Path(env.geojson_path).name} | grid {m.nx}x{m.ny} @ {m.res:.0f} m | "
                 f"{len(m.buildings)} buildings | ceiling {float(env.ceiling):.0f} m")
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="black", lw=1, label="building outline")]
    _bw_legend(ax, handles=handles, loc="upper right", fontsize=8)
    return _finish_fig(fig, save_path, show)

def _read_history_csv(path) -> list[dict[str, float]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", None) else float("nan")) for k, v in r.items()})
    return rows

def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over the last `window` entries, ignoring NaN."""
    if window <= 1:
        return y
    y = np.asarray(y, dtype=float)
    valid = ~np.isnan(y)
    total = np.concatenate([[0.0], np.cumsum(np.where(valid, y, 0.0))])
    count = np.concatenate([[0], np.cumsum(valid)])
    end = np.arange(1, len(y) + 1)
    start = np.maximum(end - window, 0)
    n = count[end] - count[start]
    return np.where(n > 0, (total[end] - total[start]) / np.maximum(n, 1), np.nan)

def plot_training_curves(csv_path=None, save_path=None, smooth: int = 5, show: bool = False,
                         log_to_wandb: bool = False) -> str | Path | None:
    """Training overview including evaluation collision causes."""
    csv_path = Path(csv_path) if csv_path is not None else LOG_DIR / "train_log.csv"
    rows = _read_history_csv(csv_path)
    if not rows:
        raise ValueError(f"{csv_path} is empty")
    keys = set().union(*[r.keys() for r in rows])
    x = np.array([r.get("train/iteration", i + 1) for i, r in enumerate(rows)], dtype=float)

    def series(k: str) -> np.ndarray:
        return np.array([r.get(k, np.nan) for r in rows], dtype=float)

    phi_keys = sorted([k for k in keys if k.startswith("fitness/phi_")], key=lambda s: int(s.split("_")[-1]))
    panels = [
        ("success / collision", [("train/success_rate", "train success"), ("train/collision_rate", "train collision"),
                                 ("eval/success", "eval success (master)"), ("eval/collision", "eval collision")]),
        ("episode return", [("train/episode_return", "return")]),
        ("collision causes (per episode)", [("collisions/building", "building"), ("collisions/lateral", "lateral"),
                                            ("collisions/small_obstacle", "small obstacle"),
                                            ("collisions/ground", "ground"), ("collisions/ceiling", "ceiling"),
                                            ("collisions/drone", "drone")]),
        ("losses (value is in reward-scaled units)", [("loss/policy", "policy"), ("loss/value", "value")]),
        ("PPO diagnostics", [("ppo/kl", "kl"), ("ppo/clip_fraction", "clip fraction"),
                             ("ppo/explained_variance", "explained var")]),
        ("policy std / cap / entropy", [("policy/std", "std"), ("policy/std_cap", "std cap"), ("loss/entropy", "entropy")]),
        ("fitness per latent (success score)", [("train/best_fitness", "best"), ("train/mean_fitness", "mean")]
         + [(k, k.replace("fitness/", "")) for k in phi_keys]),
        ("reward terms (per step)", [(k, k.replace("reward_terms/", "")) for k in sorted(keys) if k.startswith("reward_terms/")]),
        ("distance to goal / curriculum", [("uav/mean_distance_to_goal", "mean dist to goal"),
                                           ("train/mission_max_dist", "curriculum max full-mission distance")]),
        ("altitude vs ceiling [m]", [("uav/mean_altitude", "mean altitude"), ("uav/mean_ceiling", "mean ceiling")]),
        ("drone-drone interaction", [("uav/proximity_rate", "fraction in proximity"),
                                      ("uav/well_clear_rate", "well-clear violations"),
                                      ("uav/near_miss_rate", "near misses"),
                                      ("collisions/drone", "drone collision rate")]),
        ("evaluation collision causes", [("eval/collision_drone", "drone"),
                                          ("eval/collision_drone_near_pad", "drone near own pad"),
                                          ("eval/collision_drone_return", "drone during return"),
                                          ("eval/collision_building", "building"),
                                          ("eval/collision_small_obstacle", "small obstacle"),
                                          ("eval/collision_boundary", "boundary"),
                                          ("eval/collision_hazard", "hazard")]),
        ("EPO population", [("population/phi_pairwise_dist", "phi distance"), ("population/style_spread", "style spread"),
                            ("population/follower_fitness_spread", "follower fitness spread")]),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(16, 14))
    for ax, (title, items) in zip(axes.ravel(), panels):
        drawn = False
        for series_i, (key, label) in enumerate(items):
            y = series(key)
            if np.all(np.isnan(y)):
                continue
            ax.plot(x, _smooth(y, smooth), label=label, lw=1.4,
                    **_bw_style(series_i, len(x)))
            drawn = True
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        if drawn:
            _bw_legend(ax, fontsize=7, ncol=2)
    out = _finish_fig(fig, save_path if save_path is not None else IMG_DIR / "training_curves.png", show)
    logger.info(f"[viz] saved training curves: {out}")
    if log_to_wandb:
        _log_media("viz/training_curves", out)
    return out

def plot_population(trainer: "EPOSelfPlayTrainer", save_path=None, show: bool = False, log_to_wandb: bool = False) -> str | Path | None:
    """Color latent/fitness plots; hatch patterns preserve monochrome readability."""
    phi = trainer.phi.detach().cpu().numpy()
    fit = trainer.fitness.detach().cpu().numpy()
    ok = trainer.fit_init.detach().cpu().numpy()
    K = len(phi)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    im = axes[0].imshow(phi, aspect="auto", cmap="magma")
    axes[0].set_yticks(range(K))
    axes[0].set_yticklabels(["0 (master)"] + [str(k) for k in range(1, K)])
    axes[0].set_xlabel("latent dimension")
    axes[0].set_title("latents phi_k")
    fig.colorbar(im, ax=axes[0])
    bars = axes[1].bar(range(K), np.where(ok, fit, 0.0),
                       color=[_print_color(k) for k in range(K)], edgecolor="black", linewidth=1)
    for k, bar in enumerate(bars):
        bar.set_hatch("///" if k == 0 else (".." if k % 2 else "\\"))
    _bw_legend(axes[1], handles=[Patch(facecolor=_print_color(0), edgecolor="black", hatch="///", label="master"),
                                   Patch(facecolor="white", edgecolor="black", hatch="..", label="followers (odd)"),
                                   Patch(facecolor="white", edgecolor="black", hatch="\\", label="followers (even)")], fontsize=7)
    axes[1].set_xlabel("latent k")
    axes[1].set_title("fitness (EMA success score; 0 = not evaluated yet)")
    dist = np.linalg.norm(phi[:, None, :] - phi[None, :, :], axis=-1)
    im2 = axes[2].imshow(dist, cmap="magma")
    axes[2].set_title("pairwise distance between latents")
    fig.colorbar(im2, ax=axes[2])
    im3 = axes[3].imshow(trainer.style_z.detach().cpu().numpy(), aspect="auto", cmap="magma", vmin=-1, vmax=1)
    axes[3].set_xticks(range(3))
    axes[3].set_xticklabels(["urgency", "risk", "speed pref"])
    axes[3].set_yticks(range(K))
    axes[3].set_title("reward style genes z (master = neutral)")
    fig.colorbar(im3, ax=axes[3])
    out = _finish_fig(fig, save_path if save_path is not None else IMG_DIR / "population.png", show)
    if log_to_wandb:
        _log_media("viz/population", out)
    return out
