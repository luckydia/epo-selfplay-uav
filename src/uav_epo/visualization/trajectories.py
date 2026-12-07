"""Mission paths, benchmark figures, and rollout animation."""


from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy
import math

from matplotlib.animation import FuncAnimation
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..baselines.common import PlannerResult
from ..config import CURR_END_DIST, DEVICE, IMG_DIR, MIN_GOAL_DIST, logger, set_seed
from ..envs.drone_env import MultiDroneBuildingEnv
from ..maps.building_map import BuildingMap
from ..maps.sources import LineString, MultiPoint, Point, prep, unary_union
from ..training.epo_trainer import EPOSelfPlayTrainer
from .plots import (
    _PRINT_MARKERS,
    _bw_legend,
    _bw_style,
    _draw_topdown_buildings,
    _finish_fig,
    _log_media,
    _print_color,
    draw_buildings,
    plot_height_map,
    plot_population,
    plot_training_curves,
)

_BENCHMARK_CMAP = LinearSegmentedColormap.from_list(
    "building_height", ["#f8e2a4", "#dfab65", "#a97092", "#684584", "#3c2459"])

_BENCHMARK_SYMBOLS = {                   # event label: (marker, face colour)
    "start": ("^", "white"), "path end": ("x", "black"), "delivery": ("D", "white"),
    "station": ("s", "none"), "delivery target": ("*", "black"), "home pad": ("P", "black"),
}

_RETURN_LINESTYLE = (0, (1, 2))          # dotted: the return leg; the outbound leg keeps the method's own style

_CORRIDOR_RADIUS = 40.0                  # buildings this close to a route are drawn in full

_ZOOM_MARGIN = 100.0                     # space around the routes in the zoomed views

_LEGEND_CORNERS = ("upper right", "upper left", "lower right", "lower left")

def _clip_segments(segments: np.ndarray, view_bounds) -> tuple[np.ndarray, np.ndarray]:
    """Clip xy segments (S, 2, 2) to view_bounds (the 3D axes do not clip). Returns the clipped segments and
    the indices of the input segments that remain."""
    start, step = segments[:, 0], segments[:, 1] - segments[:, 0]
    t_in, t_out = np.zeros(len(segments)), np.ones(len(segments))
    keep = np.ones(len(segments), dtype=bool)
    for axis, (low, high) in enumerate((view_bounds[:2], view_bounds[2:])):
        parallel = step[:, axis] == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (low - start[:, axis]) / step[:, axis], (high - start[:, axis]) / step[:, axis]
        t_in = np.maximum(t_in, np.where(parallel, -np.inf, np.minimum(a, b)))
        t_out = np.minimum(t_out, np.where(parallel, np.inf, np.maximum(a, b)))
        keep &= ~parallel | ((start[:, axis] >= low) & (start[:, axis] <= high))
    keep &= t_in <= t_out
    t_in, t_out = t_in[keep], t_out[keep]
    clipped = np.stack([start[keep] + t_in[:, None] * step[keep], start[keep] + t_out[:, None] * step[keep]], axis=1)
    return clipped, np.flatnonzero(keep)

def _draw_benchmark_geometry(topdown, scene, bmap: BuildingMap, corridor, view_bounds, cmap, norm) -> None:
    """Draw the geometry inside view_bounds = (xmin, xmax, ymin, ymax).

    Buildings near the routes are coloured by height; the others are faded context with a roof only.
    """
    x0, x1, y0, y1 = view_bounds
    nearby = prep(corridor)
    footprints, roofs, walls = [], [], []
    roof_colors, wall_colors = [], []
    roof_edges, wall_edges = [], []
    for building in bmap.buildings:
        polygon, height = building["polygon"], building["height"]
        left, bottom, right, top = polygon.bounds
        if right < x0 or left > x1 or top < y0 or bottom > y1:
            continue
        xy = np.asarray(polygon.exterior.coords)[:, :2]
        roof = np.column_stack((xy, np.full(len(xy), height)))
        if nearby.intersects(polygon):
            ground = np.column_stack((xy, np.zeros(len(xy))))
            faces = np.stack((ground[:-1], ground[1:], roof[1:], roof[:-1]), axis=1)
            color = cmap(norm(height))
            edge = (0.24, 0.18, 0.29, 0.8)
            walls.extend(faces)
            wall_colors.extend([(*color[:3], 0.42)] * len(faces))
            wall_edges.extend([(0.24, 0.18, 0.29, 0.32)] * len(faces))
        else:
            color, edge = (0.45, 0.47, 0.50, 0.17), (0, 0, 0, 0)
        footprints.append(xy)
        roofs.append(roof)
        roof_colors.append(color)
        roof_edges.append(edge)

    if roofs:
        topdown.add_collection(PolyCollection(footprints, facecolors=roof_colors,
                                              edgecolors=roof_edges, linewidths=0.6, zorder=2))
        if walls:
            scene.add_collection3d(Poly3DCollection(walls, facecolors=wall_colors,
                                                    edgecolors=wall_edges, linewidths=0.25, zorder=2))
        scene.add_collection3d(Poly3DCollection(roofs, facecolors=roof_colors,
                                                edgecolors=roof_edges, linewidths=0.55, zorder=3))

    wire_xy, kept = _clip_segments(bmap.wire_seg.reshape(-1, 2, 2), view_bounds)
    wire_height = np.asarray(bmap.wire_h)[kept]
    if len(wire_xy):
        topdown.add_collection(LineCollection(wire_xy, colors="#73533f", alpha=0.38,
                                              linestyles="--", linewidths=0.65, zorder=3))
        wires = np.concatenate((wire_xy, np.broadcast_to(wire_height[:, None, None],
                                                          (len(wire_xy), 2, 1))), axis=2)
        scene.add_collection3d(Line3DCollection(wires, colors="#73533f", alpha=0.38,
                                                linestyles="--", linewidths=0.65, zorder=4))
    pole_xy, pole_height = np.asarray(bmap.obs_xy), np.asarray(bmap.obs_h)
    if len(pole_xy):
        keep = (pole_xy[:, 0] >= x0) & (pole_xy[:, 0] <= x1) & (pole_xy[:, 1] >= y0) & (pole_xy[:, 1] <= y1)
        pole_xy, pole_height = pole_xy[keep], pole_height[keep]
    if len(pole_xy):
        bases = np.column_stack((pole_xy, np.zeros(len(pole_xy))))
        tops = np.column_stack((pole_xy, pole_height))
        topdown.scatter(*pole_xy.T, marker=".", s=5, color="0.35", alpha=0.4, zorder=3)
        scene.add_collection3d(Line3DCollection(np.stack((bases, tops), axis=1), colors="0.35",
                                                alpha=0.4, linewidths=0.65, zorder=4))

@dataclass
class _BenchmarkView:
    """One saved figure: the main axes, a sidebar for legend and colour scale, and the events its legend lists."""
    fig: Any
    ax: Any
    sidebar: Any
    path: Path
    events: set
    legend_in_axes: bool = False         # try to put the legend inside the axes before using the sidebar

def _new_benchmark_view(title: str, size: tuple[float, float], path: Path, events,
                        legend_in_axes: bool = False, **subplot_kwargs: Any) -> _BenchmarkView:
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(1, 2, width_ratios=(5.2, 1))
    ax = fig.add_subplot(grid[0, 0], **subplot_kwargs)
    sidebar = fig.add_subplot(grid[0, 1])
    sidebar.set_axis_off()
    fig.suptitle(title, fontsize=11)
    return _BenchmarkView(fig, ax, sidebar, path, set(events), legend_in_axes)

def _route_corridor(home: np.ndarray, target: np.ndarray, paths: list[np.ndarray]) -> Any:
    """Union of discs around home and target and of strips along every route (shapely geometry)."""
    parts = [MultiPoint([home[:2], target[:2]]).buffer(_CORRIDOR_RADIUS)]
    for path in paths:
        if len(path) == 1:
            parts.append(Point(*path[0, :2]).buffer(_CORRIDOR_RADIUS))
        elif len(path) > 1:
            parts.append(LineString(path[:, :2]).buffer(_CORRIDOR_RADIUS))
    return unary_union(parts)

def _zoom_bounds(bounds, route_points: np.ndarray) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) around all routes, clipped to the crop; the whole crop if that is degenerate."""
    xmin, xmax, ymin, ymax = bounds[:4]
    low = route_points[:, :2].min(axis=0) - _ZOOM_MARGIN
    high = route_points[:, :2].max(axis=0) + _ZOOM_MARGIN
    zoom = (max(xmin, low[0]), min(xmax, high[0]), max(ymin, low[1]), min(ymax, high[1]))
    return zoom if zoom[0] < zoom[1] and zoom[2] < zoom[3] else (xmin, xmax, ymin, ymax)

def _route_status(result: PlannerResult, n_points: int) -> str:
    if result.extra.get("static_geometric_only", False) and n_points:
        return "plan" if result.success else "partial plan"
    if not n_points or not result.extra.get("executed", True):
        return "no route"
    if not result.collision_free:
        return "collision"
    return "landed" if result.success else "unfinished"

class _BenchmarkFigures:
    """The 3D, top-down and altitude-profile figures of one benchmark problem."""

    def __init__(self, map_name: str, base: Path, zoom, z_top: float, altitude_norm: Normalize) -> None:
        self.altitude_norm = altitude_norm
        events = _BENCHMARK_SYMBOLS
        self.scene = _new_benchmark_view(f"Full mission on {map_name}", (11, 8), base, events,
                                         projection="3d", computed_zorder=False)
        self.topdown = _new_benchmark_view(f"Top-down routes on {map_name}", (9, 8),
                                           base.with_stem(f"{base.stem}_topdown"), events)
        self.profile = _new_benchmark_view(f"Altitude profile on {map_name}", (10, 5.6),
                                           base.with_stem(f"{base.stem}_altitude"), (), legend_in_axes=True)
        x0, x1, y0, y1 = zoom
        self.topdown.ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="East (m)", ylabel="North (m)")
        self.topdown.ax.set_aspect("equal", adjustable="box")
        scene = self.scene.ax
        scene.set(xlim=(x0, x1), ylim=(y0, y1), zlim=(0, z_top),
                  xlabel="East (m)", ylabel="North (m)", zlabel="Altitude (m)")
        scene.set_proj_type("ortho")
        longest = max(x1 - x0, y1 - y0)
        scene.set_box_aspect(((x1 - x0) / longest, (y1 - y0) / longest, 0.35))
        scene.view_init(elev=33, azim=-61)
        self.profile.ax.set(xlabel="Distance along route (m)", ylabel="Altitude (m)")
        for axis in (self.topdown.ax, self.profile.ax):
            axis.set_axisbelow(True)
            axis.grid(color="0.90", linestyle="-")

    def mark(self, label: str, point, distance: float | None = None, maps: bool = True) -> None:
        """Mark an event on the maps and, when a route distance is given, on the altitude profile."""
        marker, face = _BENCHMARK_SYMBOLS[label]
        point = np.asarray(point)
        style = dict(marker=marker, color="black", markerfacecolor=face, markersize=6,
                     linestyle="none", zorder=10, clip_on=True)
        if maps:
            self.topdown.ax.plot(*point[:2], **style)
            self.scene.ax.plot(*point[:, None], **style)
        if distance is not None:
            self.profile.events.add(label)
            altitude_color = _BENCHMARK_CMAP(self.altitude_norm(point[2]))
            style.update(markerfacecolor=altitude_color)
            if marker == "x":
                style.update(markeredgecolor=altitude_color, markeredgewidth=2)
            self.profile.ax.plot(distance, point[2], **style)

    def draw_route(self, result: PlannerResult, points: np.ndarray, style: dict, home: np.ndarray) -> None:
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        delivery_index = result.extra.get("delivery_index")
        split = int(delivery_index) if delivery_index is not None else -1
        legs = [(slice(None), style["linestyle"])]
        if 0 <= split < len(points):
            if split < len(points) - 1:
                legs = [(slice(None, split + 1), style["linestyle"]), (slice(split, None), _RETURN_LINESTYLE)]
            self.mark("delivery", points[split], distances[split])
        for leg, linestyle in legs:
            xyz = points[leg]
            for axis, coords in ((self.topdown.ax, xyz[:, :2].T), (self.scene.ax, xyz.T),
                                 (self.profile.ax, (distances[leg], xyz[:, 2]))):
                axis.plot(*coords, color="white", lw=4.8, linestyle=linestyle, zorder=5)
                axis.plot(*coords, lw=2.4, zorder=6, **{**style, "linestyle": linestyle})
        self.mark("start", points[0], distances[0], maps=not np.allclose(points[0, :2], home[:2]))
        self.mark("path end", points[-1], distances[-1])

def _legend_clear_of_lines(view: _BenchmarkView, renderer, **options: Any) -> Legend | None:
    """Legend in the first corner of the axes where it touches no plotted line; None if every corner is crossed."""
    pad = 6 * view.fig.dpi / 72
    for loc in _LEGEND_CORNERS:
        legend = _bw_legend(view.ax, loc=loc, **options)
        bounds = legend.get_window_extent(renderer).padded(pad)
        if not any(line.get_path().transformed(line.get_transform()).intersects_bbox(bounds, filled=False)
                   for line in view.ax.lines):
            return legend
        legend.remove()
    return None

def _save_benchmark_view(view: _BenchmarkView, route_handles: list[Line2D], scale_norm: Normalize,
                         scale_label: str) -> str:
    """Add the legend and the colour scale, then save the figure."""
    event_handles = [Line2D([], [], color="black", marker=marker, markerfacecolor=face,
                            linestyle="none", label=label)
                     for label, (marker, face) in _BENCHMARK_SYMBOLS.items() if label in view.events]
    entries = route_handles + event_handles
    options = dict(handles=entries, fontsize=8, fancybox=False, labelspacing=0.32,
                   borderpad=0.35, handletextpad=0.55)
    scale_top = 0.96
    if entries:
        view.fig.draw_without_rendering()            # resolves the constrained layout so extents can be measured
        renderer = view.fig.canvas.get_renderer()
        if not (view.legend_in_axes and _legend_clear_of_lines(view, renderer, **options)):
            legend = _bw_legend(view.sidebar, loc="upper left", borderaxespad=0, **options)
            legend_bottom = legend.get_window_extent(renderer).transformed(view.sidebar.transAxes.inverted()).y0
            scale_top = legend_bottom - 0.045
    scale_height = min(0.29, scale_top - 0.05)
    scale = view.sidebar.inset_axes([0.08, scale_top - scale_height, 0.12, scale_height])
    colorbar = view.fig.colorbar(ScalarMappable(norm=scale_norm, cmap=_BENCHMARK_CMAP), cax=scale, label=scale_label)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.ax.yaxis.label.set_size(8)
    view.fig.savefig(view.path, dpi=200, facecolor="white")
    return str(view.path)

def plot_benchmark_paths(env: MultiDroneBuildingEnv, results: list[PlannerResult], save_path: str) -> dict[str, str]:
    """Save the 3D, top-down and altitude-profile views of one benchmark problem.

    Returns the file paths under the keys "3d", "topdown" and "altitude". The 3D and top-down views are
    zoomed to the routes and show only the geometry inside that window.
    """
    base = Path(save_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    home, target = env.home[0], env.delivery_goal[0]
    paths = [np.asarray(result.path, dtype=float).reshape(-1, 3) for result in results]
    route_points = np.vstack([home, target, *paths])
    zoom = _zoom_bounds(env.bounds, route_points)
    heights = [b["height"] for b in env.map.buildings]
    tallest = max(heights, default=1)
    building_norm = Normalize(0, max(25, 25 * math.ceil(tallest / 25)))
    altitudes = route_points[:, 2]
    altitude_norm = Normalize(min(0.0, float(altitudes.min())), max(1.0, float(altitudes.max())))
    z_top = max(env.bounds[5], max(heights, default=0), float(altitudes.max()))

    figures = _BenchmarkFigures(Path(env.geojson_path).stem, base, zoom, z_top, altitude_norm)
    _draw_benchmark_geometry(figures.topdown.ax, figures.scene.ax, env.map, _route_corridor(home, target, paths),
                             zoom, _BENCHMARK_CMAP, building_norm)
    for station in env.stations:
        if zoom[0] <= station[0] <= zoom[1] and zoom[2] <= station[1] <= zoom[3]:
            figures.mark("station", station)       # the 3D axes would draw markers outside the zoom window
    figures.mark("delivery target", target)
    figures.mark("home pad", home)

    route_handles = []
    for index, (result, points) in enumerate(zip(results, paths)):
        style = _bw_style(index, len(points))
        route_handles.append(Line2D([], [], lw=2, label=f"{result.algorithm} ({_route_status(result, len(points))})",
                                    **style))
        if len(points):
            figures.draw_route(result, points, style, home)

    return {
        "3d": _save_benchmark_view(figures.scene, route_handles, building_norm, "Building height (m)"),
        "topdown": _save_benchmark_view(figures.topdown, route_handles, building_norm, "Building height (m)"),
        "altitude": _save_benchmark_view(figures.profile, route_handles, altitude_norm, "Event altitude (m)"),
    }

@torch.no_grad()
def rollout_trajectories(
    trainer: EPOSelfPlayTrainer,
    env: MultiDroneBuildingEnv | None = None,
    steps: int = 300,
    num_drones: int = 3,
    phi_index: int = 0,
    deterministic: bool = True,
    goal_range: tuple[float, float] | None = None,
    seed: int = 0,
    ceiling_blend: float = 1.0,
) -> dict[str, Any]:
    """
    Record a rollout. kind per step/agent: 0 running, 1 goal reached, 2 building/boundary, 3 drone collision,
    4 time limit. 'final' = position at the end of each step (before a respawn), 'nxt' = position after it.
    """
    set_seed(seed)
    if env is None:
        env = MultiDroneBuildingEnv(sources=trainer.envs[0].sources, realism=trainer.realism, num_drones=num_drones,
                                    hazard_mode=trainer.envs[0].hazard_mode, hazard_stage=trainer.hazard_stage,
                                    pedestrian_hazards=trainer.envs[0].pedestrian_hazards)
    env.hazard_stage = trainer.hazard_stage
    env.set_goal_range(*(goal_range if goal_range is not None else (MIN_GOAL_DIST, CURR_END_DIST)))
    env.set_ceiling_blend(ceiling_blend)
    env.reseed_noise(seed)
    obs, _ = env.reset()
    view_env = copy.copy(env)
    view_env.map = copy.copy(env.map)
    steps = min(int(steps), env.crop_life_cur - 1)
    N = env.num_drones
    phi = trainer.phi[phi_index:phi_index + 1].detach()
    pos0 = env.pos.copy()
    final, nxt, goal, done, kind = [], [], [], [], []
    hazard_track = [env.hazard_pos.copy()]
    hazard_active_track = [env.hazard_active.copy()]
    for _ in range(steps):
        goal.append(env.goal.copy())
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
        a = trainer.policy.inference_action(o, phi.expand(N, -1), deterministic=deterministic)
        obs, _, term, trunc, info = env.step(
            a.cpu().numpy(), hazard_actions=trainer.act_hazards(env, deterministic=deterministic))
        k = np.zeros(N, dtype=np.int64)
        k[trunc & ~term] = 4
        k[info["drone_hit"] & term] = 3
        k[info["building_hit"] & term] = 2
        k[info["reached"]] = 1
        final.append(info["final_pos"].copy())
        crop_switched = info["crop_switched"]
        nxt.append(info["final_pos"].copy() if crop_switched else env.pos.copy())
        done.append(term | trunc)
        kind.append(k)
        if crop_switched:
            hazard_track.append(hazard_track[-1].copy())
            hazard_active_track.append(np.zeros_like(hazard_active_track[-1]))
            break
        hazard_track.append(env.hazard_pos.copy())
        hazard_active_track.append(env.hazard_active.copy())
    return {"env": view_env, "steps": len(final), "pos0": pos0, "final": np.stack(final), "nxt": np.stack(nxt),
            "goal": np.stack(goal), "done": np.stack(done), "kind": np.stack(kind),
            "hazard_track": np.stack(hazard_track), "hazard_active_track": np.stack(hazard_active_track),
            "hazard_kind": env.hazard_kind.copy()}

def _draw_ceiling(ax, env: MultiDroneBuildingEnv) -> None:
    """Dashed rectangle at the altitude ceiling of the current crop (3D axes)."""
    xmin, xmax, ymin, ymax, _, _ = env.bounds
    z = float(env.ceiling)
    ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], [z] * 5, color="black", ls="--", lw=1.0)

_KIND_LINE = {0: ("-.", "D"), 1: ("-", "o"), 2: ("--", "s"),
              3: ((0, (6, 2)), "^"), 4: ((0, (3, 2, 1, 2)), "v") }

_KIND_COLOR = {0: _print_color(3), 1: _print_color(2), 2: _print_color(1),
               3: _print_color(4), 4: _print_color(0)}

_KIND_NAME = {1: "goal reached", 2: "building / boundary", 3: "drone collision", 4: "time limit"}

def _episode_segments(traj: dict[str, Any]) -> list[dict[str, Any]]:
    """Split every agent's recording into episodes: points, goal and outcome (0 = still running)."""
    segs = []
    T, N = traj["steps"], traj["pos0"].shape[0]
    for i in range(N):
        pts = [traj["pos0"][i]]
        for t in range(T):
            pts.append(traj["final"][t, i])
            if traj["done"][t, i]:
                segs.append({"agent": i, "pts": np.array(pts), "goal": traj["goal"][t, i], "kind": int(traj["kind"][t, i])})
                pts = [traj["nxt"][t, i]]
        if len(pts) > 1:
            segs.append({"agent": i, "pts": np.array(pts), "goal": traj["goal"][T - 1, i], "kind": 0})
    return segs

def plot_trajectories(traj: dict[str, Any], save_path=None, show: bool = False, log_to_wandb: bool = False) -> str | Path | None:
    """3D view + top-down view; line pattern and marker encode outcome."""
    env = traj["env"]
    segs = _episode_segments(traj)
    fig = plt.figure(figsize=(14, 6.5))
    ax3 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)
    xmin, xmax, ymin, ymax, _, zmax = env.bounds
    ax3.set_xlim(xmin, xmax)
    ax3.set_ylim(ymin, ymax)
    ax3.set_zlim(0, min(zmax, env.map.max_height + 60))
    ax3.set_box_aspect([1, 1, 0.4])
    draw_buildings(ax3, env.map, roof_alpha=0.2, wall_alpha=0.06)
    _draw_ceiling(ax3, env)
    _draw_topdown_buildings(ax2, env.map)
    for sg in segs:
        p = sg["pts"]
        ls, mk = _KIND_LINE[sg["kind"]]
        kw = dict(color=_KIND_COLOR[sg["kind"]], ls=ls, marker=mk, ms=3.5, mfc="white",
                  markevery=max(1, len(p) // 12))
        ax3.plot(p[:, 0], p[:, 1], p[:, 2], lw=1.6, **kw)
        ax3.scatter(*p[0], marker="^", color="black", facecolors="white")
        ax3.scatter(*sg["goal"], marker="x", color="black")
        ax2.plot(p[:, 0], p[:, 1], lw=1.4, **kw)
        ax2.plot(p[0, 0], p[0, 1], ls="none", marker="^", color="black", mfc="white", zorder=5)
        ax2.plot(sg["goal"][0], sg["goal"][1], ls="none", marker="x", color="black", zorder=5)
    hazard_track = traj.get("hazard_track")
    if hazard_track is not None and env.hazard_mode != "off":
        active_track = traj.get("hazard_active_track", np.ones(hazard_track.shape[:2], dtype=bool))
        for h in range(hazard_track.shape[1]):
            points = hazard_track[active_track[:, h], h]
            if not len(points):
                continue
            bird = env.hazard_kind[h] == 0
            color, marker = ("#d62728", "*") if bird else ("#ff7f0e", "o")
            ax3.plot(points[:, 0], points[:, 1], points[:, 2], ls="--", lw=1.0, color=color)
            ax3.scatter(points[-1, 0], points[-1, 1], points[-1, 2], marker=marker, c=color, s=45)
            ax2.plot(points[:, 0], points[:, 1], ls="--", lw=1.0, color=color)
            ax2.scatter(points[-1, 0], points[-1, 1], marker=marker, c=color, s=35, zorder=6)
    ax2.set_aspect("equal")
    counts = {k: sum(1 for s in segs if s["kind"] == k) for k in _KIND_NAME}
    ax2.set_title("top-down | " + ", ".join(f"{_KIND_NAME[k]}: {v}" for k, v in counts.items() if v))
    ax3.set_title(f"{Path(env.geojson_path).name} | {len(segs)} episodes")
    handles = [Line2D([], [], color=_KIND_COLOR[k], ls=_KIND_LINE[k][0], marker=_KIND_LINE[k][1],
                      mfc="white", lw=1.7, label=_KIND_NAME[k]) for k in _KIND_NAME]
    handles += [Line2D([], [], color=_KIND_COLOR[0], ls="-.", marker="D", mfc="white", label="running at end"),
                Line2D([], [], color="black", ls="none", marker="^", mfc="white", label="start"),
                Line2D([], [], color="black", ls="none", marker="x", label="goal"),
                Line2D([], [], color="black", ls="--", label="altitude ceiling")]
    _bw_legend(ax2, handles=handles, loc="upper right", fontsize=7)
    _bw_legend(ax3, handles=handles, loc="upper right", fontsize=7)
    out = _finish_fig(fig, save_path, show)
    if log_to_wandb:
        _log_media("viz/trajectories", out)
    return out

def animate_rollout(
    trainer: EPOSelfPlayTrainer,
    save_path=None,
    steps: int = 240,
    num_drones: int = 3,
    phi_index: int = 0,
    view: str = "3d",
    fps: int = 12,
    stride: int = 3,
    trail: int = 40,
    dpi: int = 70,
    rotate: bool = True,
    seed: int = 0,
    goal_range: tuple[float, float] | None = None,
    ceiling_blend: float = 1.0,
    log_to_wandb: bool = False,
    *,
    trajectory: dict[str, Any] | None = None,
) -> Path:
    """
    Save a GIF of the selected policy flying (view = '3d' or 'topdown'). Colab: display with
        from IPython.display import Image; Image(path)
    Stars / crosses mark finished episodes for a few frames. stride=3 keeps the file small.
    """
    save_path = Path(save_path) if save_path is not None else IMG_DIR / "rollout.gif"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    traj = trajectory
    if traj is None:
        traj = rollout_trajectories(trainer, steps=steps, num_drones=num_drones, phi_index=phi_index, seed=seed,
                                    goal_range=goal_range, ceiling_blend=ceiling_blend)
    env, T = traj["env"], min(steps, traj["steps"])
    N = env.num_drones
    is3d = view == "3d"

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d") if is3d else fig.add_subplot(111)
    xmin, xmax, ymin, ymax, _, zmax = env.bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    if is3d:
        ax.set_zlim(0, min(zmax, env.map.max_height + 60))
        ax.set_box_aspect([1, 1, 0.4])
        draw_buildings(ax, env.map, roof_alpha=0.25, wall_alpha=0.08)
        _draw_ceiling(ax, env)
    else:
        _draw_topdown_buildings(ax, env.map)
        ax.set_aspect("equal")

    def new_line(**kw):
        return ax.plot([], [], [], **kw)[0] if is3d else ax.plot([], [], **kw)[0]

    def set_line(line, pts) -> None:
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        line.set_data(pts[:, 0], pts[:, 1])
        if is3d:
            line.set_3d_properties(pts[:, 2])

    trails = [new_line(lw=1.6, **_bw_style(i)) for i in range(N)]
    is_bird = env.hazard_kind == 0
    hazard_lines = [new_line(lw=1.1, ls="--", color=("#d62728" if is_bird[i] else "#ff7f0e"))
                    for i in range(len(env.hazard_active))]
    hazard_heads = [new_line(ls="none", marker=("*" if is_bird[i] else "o"), ms=8,
                             color=("#d62728" if is_bird[i] else "#ff7f0e"))
                    for i in range(len(env.hazard_active))]
    heads = [new_line(ls="none", marker=_PRINT_MARKERS[i % len(_PRINT_MARKERS)],
                      ms=7, color=_print_color(i), mfc="white") for i in range(N)]
    goals = [new_line(ls="none", marker="x", ms=9, mew=2, color=_print_color(i)) for i in range(N)]
    ev_style = {1: ("*", 14), 2: ("X", 11), 3: ("P", 11), 4: ("s", 9)}
    ev_lines = {k: new_line(ls="none", marker=m, color=_KIND_COLOR[k], mfc="white", ms=size)
                for k, (m, size) in ev_style.items()}
    legend = [Line2D([], [], **_bw_style(i), label=f"drone {i + 1}") for i in range(N)]
    legend += [Line2D([], [], color="black", ls="none", marker="x", label="goal")]
    if env.hazard_mode != "off":
        legend += [Line2D([], [], color="#d62728", ls="--", marker="*", label="birds"),
                   Line2D([], [], color="#ff7f0e", ls="--", marker="o", label="pedestrians")]
    legend += [Line2D([], [], color=_KIND_COLOR[k], ls="none", marker=m, mfc="white", label=_KIND_NAME[k])
               for k, (m, _) in ev_style.items()]
    _bw_legend(ax, handles=legend, loc="upper right", fontsize=7, ncol=2)
    events = [(t + 1, int(traj["kind"][t, i]), traj["final"][t, i])
              for t in range(T) for i in range(N) if traj["done"][t, i] and traj["kind"][t, i] > 0]

    track = np.concatenate([traj["pos0"][None], traj["nxt"]], axis=0)           # (T+1, N, 3)
    ep_start = np.zeros((T + 1, N), dtype=np.int64)
    for t in range(T):
        ep_start[t + 1] = np.where(traj["done"][t], t + 1, ep_start[t])

    def update(f: int):
        for i in range(N):
            lo = max(int(ep_start[f, i]), f - trail)
            set_line(trails[i], track[lo:f + 1, i])
            set_line(heads[i], track[f, i])
            set_line(goals[i], traj["goal"][min(f, T - 1), i])
        for h in range(len(hazard_lines)):
            active = traj.get("hazard_active_track")
            history = np.flatnonzero(active[:f + 1, h]) if active is not None else np.zeros(0, dtype=int)
            if env.hazard_mode == "off" or history.size == 0:
                set_line(hazard_lines[h], np.zeros((0, 3)))
                set_line(hazard_heads[h], np.zeros((0, 3)))
            else:
                hlo = max(int(history[0]), f - trail)
                hlast = int(history[-1])
                set_line(hazard_lines[h], traj["hazard_track"][hlo:hlast + 1, h])
                set_line(hazard_heads[h], traj["hazard_track"][hlast, h])
        for k, line in ev_lines.items():
            pts = [p for (ef, kk, p) in events if kk == k and ef <= f <= ef + 8]
            set_line(line, np.array(pts) if pts else np.zeros((0, 3)))
        if is3d and rotate:
            ax.view_init(elev=28, azim=-60 + 0.35 * f)
        ax.set_title(f"master policy | step {f}/{T}")
        return []

    frames = list(range(0, T + 1, max(1, int(stride))))
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(str(save_path), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    logger.info(f"[viz] saved animation: {save_path} ({len(frames)} frames)")
    if log_to_wandb:
        _log_media("viz/rollout", save_path, video=True)
    return save_path

def run_visualizations(
    trainer: EPOSelfPlayTrainer, out_dir=None, make_gif: bool = True, log_to_wandb: bool = False,
    *, seed: int = 0,
) -> dict[str, Any]:
    """Height map, trajectories, GIF, population plot and (if a log exists) training curves."""
    out = Path(out_dir) if out_dir is not None else IMG_DIR
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    traj = rollout_trajectories(trainer, steps=300, num_drones=3, phi_index=trainer.eval_phi, seed=seed)
    files["height_map"] = plot_height_map(traj["env"], out / "height_map.png")
    files["trajectories"] = plot_trajectories(traj, out / "trajectories.png", log_to_wandb=log_to_wandb)
    files["population"] = plot_population(trainer, out / "population.png", log_to_wandb=log_to_wandb)
    history_path = trainer.history_path or trainer.model_dir / "train_log.csv"
    if history_path.is_file():
        files["curves"] = plot_training_curves(history_path, out / "training_curves.png", log_to_wandb=log_to_wandb)
    if make_gif:
        files["gif"] = animate_rollout(trainer, out / "rollout.gif", trajectory=traj, log_to_wandb=log_to_wandb)
    logger.info("[viz] files:", {k: str(v) for k, v in files.items()})
    return files
