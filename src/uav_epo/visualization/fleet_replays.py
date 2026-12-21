"""Render the existing crop and thesis fleet replays."""

from __future__ import annotations

import math
from pathlib import Path
from textwrap import fill
from typing import Dict, List, Optional

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from shapely.geometry import Point

from ..baselines.common import PlannerResult
from ..config import DT
from ..envs.drone_env import MultiDroneBuildingEnv
from ..maps.building_map import BuildingMap
from .plots import _bw_legend, _bw_style


def _draw_benchmark_geometry(topdown, scene, bmap: BuildingMap, corridor, cmap, norm, *,
                             fleet_view: bool = False, viewport=None) -> None:
    """Draw muted context and height-colored, outlined buildings along the routes."""
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from shapely.prepared import prep

    nearby = prep(corridor)
    footprints, roofs, walls = [], [], []
    roof_colors, wall_colors = [], []
    roof_edges, wall_edges = [], []
    buildings = bmap.buildings
    if fleet_view:
        xmin, xmax, ymin, ymax = bmap.bounds[:4]
        stride = max(1, math.ceil(max(bmap.H.shape) / 1600))
        heights = bmap.H[::stride, ::stride].T
        topdown.imshow(np.ma.masked_equal(heights, 0), extent=(xmin, xmax, ymin, ymax),
                       origin="lower", cmap=cmap, norm=norm, alpha=0.62, interpolation="nearest")
        buildings = [b for b in buildings if nearby.intersects(b["polygon"])]
        if len(buildings) > 3500:
            buildings = [buildings[i] for i in np.linspace(0, len(buildings) - 1, 3500, dtype=int)]
    def polygons_in_view():
        for building in buildings:
            polygon, height = building["polygon"], building["height"]
            if viewport is not None:
                if not viewport.intersects(polygon):
                    continue
                polygon = polygon.intersection(viewport)
            for part in getattr(polygon, "geoms", (polygon,)):
                if part.geom_type == "Polygon" and not part.is_empty:
                    yield part, height

    for polygon, height in polygons_in_view():
        xy = np.asarray(polygon.exterior.coords)[:, :2]
        drawn_height = min(height, scene.get_zlim()[1]) if viewport is not None else height
        roof = np.column_stack((xy, np.full(len(xy), drawn_height)))
        ground = np.column_stack((xy, np.zeros(len(xy))))
        faces = np.stack((ground[:-1], ground[1:], roof[1:], roof[:-1]), axis=1)
        if nearby.intersects(polygon):
            color = cmap(norm(height))
            edge, wall_edge = (0.24, 0.18, 0.29, 0.8), (0.24, 0.18, 0.29, 0.32)
            wall = (*color[:3], 0.42)
        else:
            color, wall = (0.45, 0.47, 0.50, 0.17), (0.45, 0.47, 0.50, 0.06)
            edge = wall_edge = (0, 0, 0, 0)
        footprints.append(xy)
        walls.extend(faces)
        roof_colors.append(color)
        roof_edges.append(edge)
        roofs.append(roof if height <= drawn_height else np.empty((0, 3)))
        wall_colors.extend([wall] * len(faces))
        wall_edges.extend([wall_edge] * len(faces))

    if roofs:
        topdown.add_collection(PolyCollection(footprints, facecolors=roof_colors,
                                             edgecolors=roof_edges, linewidths=0.6, zorder=2))
        scene.add_collection3d(Poly3DCollection(walls, facecolors=wall_colors,
                                                edgecolors=wall_edges, linewidths=0.25, zorder=2))
        scene.add_collection3d(Poly3DCollection(roofs, facecolors=roof_colors,
                                                edgecolors=roof_edges, linewidths=0.55, zorder=3))

    wire_xy = bmap.wire_seg.reshape(-1, 2, 2)
    wire_h = bmap.wire_h
    obs_xy, obs_h = bmap.obs_xy, bmap.obs_h
    if viewport is not None:
        x0, y0, x1, y1 = viewport.bounds
        keep = ((wire_xy >= (x0, y0)) & (wire_xy <= (x1, y1))).all(axis=(1, 2))
        wire_xy, wire_h = wire_xy[keep], wire_h[keep]
        keep = ((obs_xy >= (x0, y0)) & (obs_xy <= (x1, y1))).all(axis=1)
        obs_xy, obs_h = obs_xy[keep], np.minimum(obs_h[keep], scene.get_zlim()[1])
    if len(wire_xy):
        topdown.add_collection(LineCollection(wire_xy, colors="#73533f", alpha=0.38,
                                              linestyles="--", linewidths=0.65, zorder=3))
        wires = np.concatenate((wire_xy, np.broadcast_to(wire_h[:, None, None],
                                                          (len(wire_xy), 2, 1))), axis=2)
        scene.add_collection3d(Line3DCollection(wires, colors="#73533f", alpha=0.38,
                                                linestyles="--", linewidths=0.65, zorder=4))
    if len(obs_xy):
        bases = np.column_stack((obs_xy, np.zeros(len(obs_xy))))
        tops = np.column_stack((obs_xy, obs_h))
        topdown.scatter(*obs_xy.T, marker=".", s=5, color="0.35", alpha=0.4, zorder=3)
        scene.add_collection3d(Line3DCollection(np.stack((bases, tops), axis=1), colors="0.35",
                                                alpha=0.4, linewidths=0.65, zorder=4))


def _benchmark_trajectory_view(label, size, **subplot_kwargs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(1, 2, width_ratios=(5.2, 1))
    ax = fig.add_subplot(grid[0, 0], **subplot_kwargs)
    sidebar = fig.add_subplot(grid[0, 1])
    sidebar.set_axis_off()
    fig.suptitle(label, fontsize=11)
    return fig, ax, sidebar


def _fleet_topdown_view(title, route_count):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    legend_height = 0.37 + 0.15 * math.ceil(route_count / 3)
    map_bottom = legend_height + 1.50
    height = map_bottom + 7.6 + 0.68
    fig = Figure(figsize=(10, height))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.12, map_bottom / height, 0.76, 7.6 / height))
    ax.set_aspect("equal", adjustable="box")
    city, separator, details = title.partition(" · ")
    heading = f"{city} fleet routes" if separator else title
    if details:
        heading += f"\n{details}"
    fig.suptitle(heading, y=0.986, fontsize=11)
    return fig, ax, None


def _fleet_topdown_footer(fig, route_handles, event_handles, cmap, norm):
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator

    height = fig.get_figheight()
    legend_height = 0.37 + 0.15 * math.ceil(len(route_handles) / 3)
    scale = fig.add_axes((0.275, (legend_height + 0.83) / height, 0.45, 0.13 / height))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=scale, orientation="horizontal",
                           label="Building height (m)", ticks=MaxNLocator(nbins=5))
    colorbar.ax.tick_params(labelsize=8, length=3)
    colorbar.ax.xaxis.label.set_size(8)

    box_height = legend_height + 0.26
    box = fig.add_axes((0.12, 0.15 / height, 0.76, box_height / height))
    box.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    options = dict(mode="expand", frameon=False, fontsize=7.5, borderaxespad=0,
                   handletextpad=0.4, labelspacing=0.42)
    routes = box.legend(handles=route_handles, loc="upper left", ncol=3,
                        bbox_to_anchor=(0.025, 0, 0.95, 0.96), **options)
    box.add_artist(routes)
    box.legend(handles=event_handles, loc="lower left", ncol=4,
               bbox_to_anchor=(0.025, 0.04, 0.95, 0.96), **options)


def _benchmark_building_scale(bmap):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("building_height", ["#f8e2a4", "#dfab65", "#a97092", "#684584", "#3c2459"])
    tallest = max((b["height"] for b in bmap.buildings), default=1)
    return cmap, Normalize(0, max(25, 25 * math.ceil(tallest / 25)))


def _benchmark_3d_camera(scene, aspect=(1, 1, 0.35)):
    scene.set_proj_type("ortho")
    scene.set_box_aspect(aspect)
    scene.view_init(elev=33, azim=-61)


def plot_benchmark_paths(env: MultiDroneBuildingEnv, results: List[PlannerResult], save_path: str, *,
                         fleet_title: Optional[str] = None, duration_s: Optional[float] = None,
                         landing_zoom: Optional[np.ndarray] = None,
                         replay_positions: Optional[np.ndarray] = None,
                         replay_collisions: Optional[np.ndarray] = None) -> Dict[str, str]:
    """Save the three benchmark views and return their file paths."""
    from matplotlib.cm import ScalarMappable
    from shapely.geometry import LineString, MultiPoint
    from shapely.ops import unary_union

    def make_view(title, size, **subplot_kwargs):
        label = f"{title} | {fleet_title}" if fleet_title else f"{title} on {Path(env.geojson_path).stem}"
        return _benchmark_trajectory_view(label, size, **subplot_kwargs)

    if fleet_title:
        top_fig, topdown, top_sidebar = _fleet_topdown_view(fleet_title, len(results))
    else:
        top_fig, topdown, top_sidebar = make_view("Top-down routes", (9, 8))
    scene_fig, scene, scene_sidebar = make_view(
        "Full mission", (11, 8), projection="3d", computed_zorder=False)
    profile_fig, profile, profile_sidebar = make_view("Altitude profile", (10, 5.6))

    xmin, xmax, ymin, ymax, zmin, zmax = env.bounds
    home, target = env.home[0], env.delivery_goal[0]
    paths = [np.asarray(result.path, dtype=float).reshape(-1, 3) for result in results]
    route_points = np.vstack([home, target, *paths])
    corridor_parts = [MultiPoint([home[:2], target[:2]]).buffer(40)]
    for path in paths:
        if len(path) == 1:
            corridor_parts.append(Point(*path[0, :2]).buffer(40))
        elif len(path) > 1:
            corridor_parts.append(LineString(path[:, :2]).buffer(40))
    corridor = unary_union(corridor_parts)

    min_xy = route_points[:, :2].min(axis=0) - 100
    max_xy = route_points[:, :2].max(axis=0) + 100
    zoom_bounds = (max(xmin, min_xy[0]), min(xmax, max_xy[0]),
                   max(ymin, min_xy[1]), min(ymax, max_xy[1]))
    if zoom_bounds[0] >= zoom_bounds[1] or zoom_bounds[2] >= zoom_bounds[3]:
        zoom_bounds = (xmin, xmax, ymin, ymax)
    if fleet_title:
        zoom_bounds = (xmin, xmax, ymin, ymax)
    topdown.set(xlim=zoom_bounds[:2], ylim=zoom_bounds[2:], xlabel="East (m)", ylabel="North (m)")
    topdown.set_aspect("equal", adjustable="box")
    scene.set(xlim=(xmin, xmax), ylim=(ymin, ymax),
              zlim=(min(0, zmin), max(zmax, max((b["height"] for b in env.map.buildings), default=0),
                                     float(route_points[:, 2].max()))),
              xlabel="East (m)", ylabel="North (m)", zlabel="Altitude (m)")
    _benchmark_3d_camera(scene)
    profile.set(xlabel="Time (s)" if duration_s is not None else "Distance along route (m)",
                ylabel="Altitude (m)")
    if duration_s is not None:
        profile.set(xlim=(0, duration_s), ylim=(min(zmin, 0) - 2, env.ceiling + 10))
    for axis in (topdown, profile):
        axis.set_axisbelow(True)
        axis.grid(color="0.90", linestyle="-")

    cmap, norm = _benchmark_building_scale(env.map)
    _draw_benchmark_geometry(topdown, scene, env.map, corridor, cmap, norm, fleet_view=bool(fleet_title))
    altitudes = route_points[:, 2]
    event_norm = Normalize(min(0, float(altitudes.min())), max(1, float(altitudes.max())))

    symbols = {
        "start": ("^", "white"), "path end": ("x", "black"), "delivery": ("D", "white"),
        "station": ("s", "none"), "delivery target": ("*", "black"), "home pad": ("P", "black"),
    }
    if fleet_title:
        symbols.update(landing=("o", "white"), collision=("x", "black"))
    profile_symbols = set()
    route_artists, timed_marks = [], []

    def mark(label, point, distance=None, maps=True, step=None):
        marker, face = symbols[label]
        style = dict(marker=marker, color="black", markerfacecolor=face, markersize=6,
                     linestyle="none", zorder=10, clip_on=True)
        if maps:
            artist, = topdown.plot(*point[:2], **style)
            if step is not None and replay_positions is not None:
                timed_marks.append((artist, step))
            scene.plot(*np.asarray(point)[:, None], **style)
        if distance is not None:
            profile_symbols.add(label)
            altitude_color = cmap(event_norm(point[2]))
            style.update(markerfacecolor=altitude_color)
            if marker == "x":
                style.update(markeredgecolor=altitude_color, markeredgewidth=2)
            profile.plot(distance, point[2], **style)

    for station in env.stations:
        mark("station", station)
    mark("delivery target", target)
    mark("home pad", home)
    handles = []
    for index, (result, points) in enumerate(zip(results, paths)):
        style = _bw_style(index, len(points))
        color, outbound = style["color"], style["linestyle"]
        returning = (0, (1, 2))
        geometric = result.extra.get("static_geometric_only", False)
        if geometric and len(points):
            status = "plan" if result.success else "partial plan"
        elif not len(points) or not result.extra.get("executed", True):
            status = "no route"
        elif not result.collision_free:
            status = "collision"
        else:
            status = "landed" if result.success else "unfinished"
        handles.append(Line2D([], [], lw=2, label=f"{result.algorithm} ({status})", **style))
        if not len(points):
            continue

        distances = (np.arange(len(points)) * DT if duration_s is not None else
                     np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        delivery_index = result.extra.get("delivery_index")
        split = int(delivery_index) if delivery_index is not None else -1
        legs = [(slice(None), outbound)]
        if 0 <= split < len(points):
            if split < len(points) - 1:
                legs = [(slice(None, split + 1), outbound), (slice(split, None), returning)]
            mark("delivery", points[split], distances[split], step=split)
        for leg, linestyle in legs:
            xy = points[leg, :2]
            xyz = points[leg]
            for axis, coords in ((topdown, xy.T), (scene, xyz.T),
                                 (profile, (distances[leg], xyz[:, 2]))):
                lines = []
                if fleet_title and index:
                    lines = axis.plot(*coords, color=color, lw=1.0, alpha=0.42, linestyle=linestyle, zorder=5)
                else:
                    lines = axis.plot(*coords, color="white", lw=4.8, linestyle=linestyle,
                                      zorder=6 if fleet_title else 5)
                    lines += axis.plot(*coords, lw=2.4, zorder=7 if fleet_title else 6,
                                       **{**style, "linestyle": linestyle})
                if axis is topdown and replay_positions is not None:
                    route_artists.append((lines, xy, leg.start or 0))
        mark("start", points[0], distances[0], maps=not np.allclose(points[0, :2], home[:2]))
        finish = ("landing" if result.success else "collision" if not result.collision_free else "path end")
        mark(finish if fleet_title else "path end", points[-1], distances[-1], step=len(points) - 1)

    base = Path(save_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    views = (
        ("3d", scene_fig, scene, scene_sidebar, symbols, base),
        ("topdown", top_fig, topdown, top_sidebar, symbols, base.with_stem(f"{base.stem}_topdown")),
        ("altitude", profile_fig, profile, profile_sidebar, profile_symbols, base.with_stem(f"{base.stem}_altitude")),
    )
    files = {}
    for name, fig, ax, sidebar, visible_symbols, output in views:
        event_handles = [Line2D([], [], color="black", marker=marker, markerfacecolor=face,
                                linestyle="none", label=label)
                         for label, (marker, face) in symbols.items() if label in visible_symbols]
        if name == "topdown" and fleet_title:
            _fleet_topdown_footer(fig, handles, event_handles, cmap, norm)
        else:
            entries = handles + event_handles
            legend_options = dict(handles=entries, fontsize=8, fancybox=False, labelspacing=0.32,
                                  borderpad=0.35, handletextpad=0.55)
            inside = None
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            if name == "altitude" and entries:
                for loc in ("upper right", "upper left", "lower right", "lower left"):
                    candidate = _bw_legend(ax, loc=loc, **legend_options)
                    bounds = candidate.get_window_extent(renderer).padded(6 * fig.dpi / 72)
                    if not any(line.get_path().transformed(line.get_transform()).intersects_bbox(bounds, filled=False)
                               for line in ax.lines):
                        inside = candidate
                        break
                    candidate.remove()

            scale_top = 0.96
            if entries and inside is None:
                legend = _bw_legend(sidebar, loc="upper left", borderaxespad=0, **legend_options)
                legend_bottom = legend.get_window_extent(renderer).transformed(sidebar.transAxes.inverted()).y0
                scale_top = legend_bottom - 0.045
            scale_height = min(0.29, scale_top - 0.05)
            scale = sidebar.inset_axes([0.08, scale_top - scale_height, 0.12, scale_height])
            scale_norm, scale_label = (event_norm, "Event altitude (m)") if name == "altitude" else (
                norm, "Building height (m)")
            colorbar = fig.colorbar(ScalarMappable(norm=scale_norm, cmap=cmap), cax=scale, label=scale_label)
            colorbar.ax.tick_params(labelsize=8)
            colorbar.ax.yaxis.label.set_size(8)
        fig.savefig(output, dpi=200, facecolor="white")
        files[name] = str(output)
        if name == "topdown" and landing_zoom is not None:
            x, y = landing_zoom[:2]
            ax.set(xlim=(x - 125, x + 125), ylim=(y - 125, y + 125))
            fig.suptitle(f"Landing area | {fleet_title}", fontsize=11)
            zoom_file = output.with_stem(f"{base.stem}_landing_zoom")
            fig.savefig(zoom_file, dpi=200, facecolor="white")
            files["landing_zoom"] = str(zoom_file)
            ax.set(xlim=zoom_bounds[:2], ylim=zoom_bounds[2:])
        if name == "topdown" and replay_positions is not None:
            replay_file = output.with_suffix(".gif")
            _save_benchmark_replay(fig, topdown, fleet_title, replay_file, route_artists,
                                   timed_marks, replay_positions, replay_collisions)
            files["replay"] = str(replay_file)
        fig.clear()
    return files


def _save_benchmark_replay(fig, ax, title, output, routes, marks, positions, collisions):
    """Animate the existing top-down artists and the live UAV positions."""
    end = len(positions) - 1
    stride = max(1, math.ceil(end / 160))
    fps = 5
    last_collision = (np.empty(0, dtype=int) if collisions is None
                      else np.flatnonzero(np.any(collisions, axis=1)))
    collision_steps = set(last_collision)
    sampled = sorted(set(range(0, end + 1, stride)) | collision_steps | {end})
    frames = [step for step in sampled for _ in range(3 if step in collision_steps else 1)]
    # Hold the last frame so the final mission outcomes are visible before looping.
    frames.extend([end] * fps)
    dots = []
    for i in range(positions.shape[1]):
        style = _bw_style(i)
        dot, = ax.plot([], [], marker=style["marker"], markeredgecolor=style["color"],
                       markerfacecolor="white", markeredgewidth=1.4, markersize=5.5,
                       linestyle="none", zorder=11)
        dots.append(dot)
    hits = ax.scatter([], [], marker="x", c="#a52330", s=52, linewidths=1.6, zorder=12)
    def draw(step):
        fig.suptitle(f"Top-down replay | {title}\n{step * DT:.1f} s", fontsize=10)
        for lines, xy, start in routes:
            segment = xy[:max(0, step - start + 1)]
            for line in lines:
                line.set_data(segment[:, 0], segment[:, 1])
        for artist, at in marks:
            artist.set_visible(step >= at)
        for dot, (x, y, _) in zip(dots, positions[step], strict=True):
            dot.set_data([x], [y])
        recent = last_collision[(last_collision <= step) & (last_collision > step - max(3, stride))]
        hits.set_offsets(positions[recent[-1], collisions[recent[-1]], :2] if recent.size else np.empty((0, 2)))

    draw(0)
    fig.canvas.draw()
    fig.set_layout_engine(None)
    movie = FuncAnimation(fig, draw, frames=frames, blit=False, cache_frame_data=False)
    movie.save(str(output), writer=PillowWriter(fps=fps), dpi=90)


def plot_benchmark_encounter(env, positions, traffic, times, closest, labels, title, output):
    """Render synchronized close-ups using the benchmark's map, camera and symbols."""
    from matplotlib.cm import ScalarMappable
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    paths = [track[np.isfinite(track).all(axis=1)] for track in positions.transpose(1, 0, 2)]
    points = np.vstack(paths)
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum(7.0, (high - low) * 0.12)
    x0, y0, _ = low - padding
    x1, y1, z1 = high + padding
    nearby_pads = env.stations[((env.stations[:, :2] >= (x0, y0)) &
                               (env.stations[:, :2] <= (x1, y1))).all(axis=1)]
    if len(nearby_pads):
        z1 = max(z1, float(nearby_pads[:, 2].max()) + 2.0)
    z0 = min(0.0, float(low[2]) - 2.0)
    viewport = box(x0, y0, x1, y1)
    corridor = unary_union([LineString(p[:, :2]).buffer(8) if len(p) > 1 else
                            Point(*p[0, :2]).buffer(8) for p in paths])
    views = (
        ("topdown", "Top-down close-up", _benchmark_trajectory_view(f"Top-down close-up | {title}", (8.6, 6.4))),
        ("3d", "3D close-up", _benchmark_trajectory_view(
            f"3D close-up | {title}", (9.0, 6.4), projection="3d", computed_zorder=False)),
    )
    topdown, scene = (item[2][1] for item in views)
    for ax in (topdown, scene):
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="East (m)", ylabel="North (m)")
    topdown.set_aspect("equal", adjustable="box")
    topdown.set_axisbelow(True)
    topdown.grid(color="0.90")
    scene.set(zlim=(z0, z1), zlabel="Altitude (m)")
    _benchmark_3d_camera(scene, (x1 - x0, y1 - y0, z1 - z0))
    cmap, norm = _benchmark_building_scale(env.map)
    _draw_benchmark_geometry(topdown, scene, env.map, corridor, cmap, norm, viewport=viewport)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    for view, view_title, (fig, ax, sidebar) in views:
        dimensions = 3 if view == "3d" else 2

        def set_points(artist, xyz):
            coords = xyz[:, :dimensions].T
            if dimensions == 3:
                artist.set_data_3d(*coords)
            else:
                artist.set_data(*coords)

        traces, dots, handles = [], [], []
        for index, label in enumerate(labels):
            style = _bw_style(index)
            line, = ax.plot(*([[]] * dimensions), color=style["color"],
                            linestyle=style["linestyle"], lw=2.2, zorder=7)
            dot, = ax.plot(*([[]] * dimensions), color=style["color"], marker=style["marker"],
                           markerfacecolor="white", linestyle="none", markersize=6, zorder=10)
            traces.append(line)
            dots.append(dot)
            handles.append(Line2D([], [], label=label, **style))
        if len(nearby_pads):
            ax.plot(*nearby_pads[:, :dimensions].T, color="black", marker="P", linestyle="none", zorder=6)
            handles.append(Line2D([], [], color="black", marker="P", linestyle="none", label="Rooftop pad"))
        context, = ax.plot(*([[]] * dimensions), color="0.42", marker=".", linestyle="none",
                           alpha=0.42, markersize=6, zorder=5)
        cross, = ax.plot(*([[]] * dimensions), marker="x", color="#a52330", linestyle="none",
                         markeredgewidth=1.6, markersize=7, zorder=11)
        handles.extend([Line2D([], [], color="0.42", marker=".", linestyle="none", label="Other UAVs"),
                        Line2D([], [], color="#a52330", marker="x", linestyle="none", label="Closest positions")])
        _bw_legend(sidebar, loc="upper left", handles=handles, fontsize=8, fancybox=False)
        bar = sidebar.inset_axes([0.1, 0.25, 0.15, 0.34])
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar, label="Building height (m)")

        def draw(frame, still=False):
            stop = len(positions) if still else frame + 1
            for i in range(2):
                set_points(traces[i], positions[:stop, i])
                set_points(dots[i], positions[frame:frame + 1, i])
            others = traffic[frame]
            in_view = ((others[:, :2] >= (x0, y0)) & (others[:, :2] <= (x1, y1))).all(axis=1)
            if dimensions == 3:
                in_view &= (others[:, 2] >= z0) & (others[:, 2] <= z1)
            set_points(context, others[in_view])
            set_points(cross, positions[closest] if frame >= closest else np.empty((0, 3)))
            heading = "\n".join(fill(line, width=78) for line in f"{view_title} | {title}".splitlines())
            fig.suptitle(f"{heading}\nScenario time {times[frame]:.2f} s", fontsize=11)

        png = output.with_name(f"{output.name}-{view}.png")
        gif = png.with_suffix(".gif")
        draw(closest, still=True)
        fig.savefig(png, dpi=200, facecolor="white")
        draw(0)
        fig.canvas.draw()
        fig.set_layout_engine(None)
        frames = list(range(closest)) + [closest] * 6 + list(range(closest + 1, len(times)))
        movie = FuncAnimation(fig, draw, frames=frames, blit=False, cache_frame_data=False)
        movie.save(str(gif), writer=PillowWriter(fps=round(1 / DT)), dpi=85)
        fig.clear()
        files.update({f"{view}_png": png, f"{view}_gif": gif})
    return files
