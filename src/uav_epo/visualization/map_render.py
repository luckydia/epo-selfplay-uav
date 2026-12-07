#!/usr/bin/env python3
r"""Paper-ready urban GeoJSON map and crop visualisations.

Compatible with the simulator's urban and sibling lines GeoJSON format.
Outputs vector PDF/SVG, 600-dpi PNG, and reproducible crop metadata CSV.

Usage:
 .\venv\Scripts\python.exe -m src.uav_epo.visualization.map_render --maps 'geojson_maps/*_urban.geojson' --crops 2
 .\venv\Scripts\python.exe -m src.uav_epo.visualization.map_render --maps geojson_maps/nyc_urban.geojson --crops 3 --seed 42
"""
import argparse
import csv
import glob
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import box

HEIGHT_COLUMNS = ['height_avg', 'height_MS', 'height_FM', 'height', 'HEIGHT', 'Height']
WIRE_KINDS = {'power_line', 'minor_line', 'communication_line'}
ROAD_KINDS = {'road', 'rail'}


def choose_height_col(gdf, forced=None):
    if forced:
        if forced not in gdf: raise ValueError(f'Height field {forced!r} missing; fields: {list(gdf.columns)}')
        return forced
    for col in HEIGHT_COLUMNS:
        if col in gdf: return col
    raise ValueError(f'No height column found in {list(gdf.columns)}; use --height-col')


def metric_crs(gdf):
    if gdf.crs is None:
        bounds = gdf.total_bounds
        if np.all(np.abs(bounds) <= 180):
            print('Warning: CRS missing; assuming geographic WGS84 EPSG:4326 (same fallback as the simulator)')
            gdf = gdf.set_crs('EPSG:4326')
        else:
            raise ValueError('Input CRS missing and coordinates are not lon/lat: assign CRS to GeoJSON first')
    utm = gdf.estimate_utm_crs()
    return gdf.to_crs(utm), utm


def read_city(path, height_col=None, height_scale=1.0):
    raw = gpd.read_file(path)
    if raw.empty: raise ValueError(f'Empty map: {path}')
    hcol = choose_height_col(raw, height_col)
    raw, utm = metric_crs(raw)
    raw = raw[raw.geometry.notna() & ~raw.geometry.is_empty].copy()
    heights = np.asarray(raw[hcol], dtype=object)
    raw['_h'] = np.asarray(__import__('pandas').to_numeric(raw[hcol], errors='coerce'), dtype=float)
    raw['_h'] = raw['_h'].replace([np.inf, -np.inf], np.nan)
    raw['_h'] = raw['_h'].fillna(raw['_h'].median() if raw['_h'].notna().any() else 10.0) * height_scale
    raw = raw.explode(index_parts=False)
    raw = raw[raw.geom_type == 'Polygon'].copy()
    if 'kind' in raw:
        building_mask = raw['kind'].astype(str).str.lower().eq('building')
        buildings = raw[building_mask].copy()
        extra = raw[~building_mask].copy()
        # Simulator convention: nonbuilding footprints >= 3m equivalent radius become building prisms
        radii = np.sqrt(extra.geometry.area.to_numpy() / math.pi)
        small = extra.iloc[np.flatnonzero(radii < 3.0)].copy()
        large = extra.iloc[np.flatnonzero(radii >= 3.0)].copy()
        buildings = gpd.GeoDataFrame(__import__('pandas').concat([buildings, large]), crs=utm)
    else:
        buildings = raw.copy()
        small = raw.iloc[:0].copy()
    buildings['_h'] = np.maximum(buildings['_h'], 3.0)
    if buildings.empty: raise ValueError(f'No building polygons found: {path}')
    p = Path(path)
    lines_path = None
    for suffix in ('_urban', '_buildings'):
        candidate = p.with_name(p.name.replace(suffix, '_lines'))
        if suffix in p.name and candidate.exists():
            lines_path = candidate
            break
    lines = None
    if lines_path:
        lines = gpd.read_file(lines_path)
        if not lines.empty:
            if lines.crs is None: lines = lines.set_crs(raw.crs)  # fallback only
            lines = lines.to_crs(utm)
            lines = lines[lines.geometry.notna() & ~lines.geometry.is_empty].explode(index_parts=False)
            lines = lines[lines.geom_type == 'LineString'].copy()
            if 'kind' in lines:
                lines['kind'] = lines['kind'].fillna('').astype(str).str.lower()
            else: lines['kind'] = 'road'
            lines['_h'] = (__import__('pandas').to_numeric(lines['height'], errors='coerce').fillna(0) * height_scale
                           if 'height' in lines else 0.0)
    return buildings, small, lines, hcol


def polygon_collection(ax, buildings, cmap, norm, alpha=1.0, edge='none', lw=0):
    verts, heights = [], []
    # Each polygon's outer boundary is drawn. Inner courtyards are not cut out;
    # use shapely/GeoPandas polygon plotting instead if exact polygon holes are required.
    for geom, h in zip(buildings.geometry, buildings['_h']):
        if geom is None or geom.is_empty: continue
        verts.append(np.asarray(geom.exterior.coords, dtype=float)[:, :2])
        heights.append(h)
    collection = PolyCollection(verts, array=np.asarray(heights), cmap=cmap, norm=norm,
                                edgecolors=edge, linewidths=lw, alpha=alpha, rasterized=(len(verts) > 15000))
    ax.add_collection(collection)
    return collection


def style_ax(ax):
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('white')
    for spine in ax.spines.values(): spine.set_linewidth(.65)
    ax.tick_params(labelsize=8, length=2)
    ax.set_xlabel('Easting, local offset (m)', fontsize=9)
    ax.set_ylabel('Northing, local offset (m)', fontsize=9)


def scale_and_north(ax, bounds):
    xmin, ymin, xmax, ymax = bounds
    w, h = xmax-xmin, ymax-ymin
    length = 10 ** math.floor(math.log10(max(w * .18, 1)))
    if length < w * .085: length *= 2
    if length > w * .3: length /= 2
    sx, sy = xmin + .055*w, ymin + .065*h
    ax.plot([sx, sx+length], [sy, sy], color='black', lw=2.2, solid_capstyle='butt', zorder=15)
    ax.plot([sx, sx], [sy-.009*h, sy+.009*h], color='black', lw=1.0, zorder=15)
    ax.plot([sx+length, sx+length], [sy-.009*h, sy+.009*h], color='black', lw=1.0, zorder=15)
    unit = f'{length/1000:g} km' if length >= 1000 else f'{length:g} m'
    ax.text(sx+length/2, sy+.02*h, unit, ha='center', va='bottom', fontsize=8,
            bbox=dict(fc='white', ec='none', alpha=.8, pad=.5), zorder=20)
    ax.annotate('N', xy=(xmin+.94*w, ymin+.9*h), xytext=(xmin+.94*w, ymin+.81*h),
                fontsize=9, fontweight='bold', ha='center', va='bottom',
                arrowprops={'arrowstyle':'-|>', 'lw':1.2, 'color':'black'}, zorder=15)


def save_fig(fig, stem, formats, dpi):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(stem.with_suffix('.'+ext), dpi=dpi, bbox_inches='tight', pad_inches=.08,
                    facecolor='white', metadata={'Creator':'render_overture_maps.py'} if ext in ('pdf','png') else None)
    plt.close(fig)


def square_limits(bounds, pad=.03):
    xmin, ymin, xmax, ymax = bounds
    cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
    radius = .5*max(xmax-xmin, ymax-ymin)*(1+2*pad)
    return cx-radius, cy-radius, cx+radius, cy+radius


def with_offset_axes(ax, center, lims):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x-center[0]:,.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f'{y-center[1]:,.0f}'))
    ax.set_xlim(lims[0], lims[2]); ax.set_ylim(lims[1], lims[3])


def sample_crops(buildings, n, seed, target, max_radius, tall_probability):
    centers = np.column_stack([buildings.geometry.centroid.x.to_numpy(), buildings.geometry.centroid.y.to_numpy()])
    heights = buildings['_h'].to_numpy()
    tall_idx = np.flatnonzero(heights >= 40.)
    tree = cKDTree(centers)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        tall = bool(len(tall_idx)) and (rng.random() < tall_probability)
        best = None
        for _ in range(20):  # Simulator MAX_CROP_ATTEMPTS = 20
            idx = int(rng.choice(tall_idx)) if tall else int(rng.integers(len(centers)))
            d, ids = tree.query(centers[idx], k=min(target, len(centers)))
            ids = np.atleast_1d(ids)
            radius = float(np.max(np.atleast_1d(d)))
            if best is None or radius < best[0]: best = (radius, idx, ids)
            if radius <= max_radius: break
        radius, seed_idx, indices = best
        subset = buildings.iloc[indices].copy()
        bounds = subset.total_bounds  # The simulator adds 20 m crop margin on each side
        bounds = (bounds[0]-20, bounds[1]-20, bounds[2]+20, bounds[3]+20)
        out.append((i+1, centers[seed_idx], radius, subset, bounds, tall))
    return out


def subset_by_bounds(gdf, bounds):
    if gdf is None or gdf.empty: return None
    try:
        ids = list(gdf.sindex.intersection(bounds))
        return gdf.iloc[ids].copy()
    except Exception:
        return gdf[gdf.intersects(box(*bounds))].copy()


def plot_lines(ax, lines, bounds, show_roads=True, show_wires=True, limit=4000):
    local = subset_by_bounds(lines, bounds)
    if local is None: return
    if show_roads:
        roads = local[local.kind.isin(ROAD_KINDS)]
        if len(roads):
            segs = [np.asarray(g.coords)[:, :2] for g in roads.geometry.iloc[:limit]]
            ax.add_collection(LineCollection(segs, colors='#b5b5b5', lw=.5, zorder=1, rasterized=True))
    if show_wires:
        wires = local[local.kind.isin(WIRE_KINDS) & (local['_h'] > 0)]
        if len(wires):
            segs = [np.asarray(g.coords)[:, :2] for g in wires.geometry.iloc[:limit]]
            ax.add_collection(LineCollection(segs, colors='#202020', lw=.65, linestyles='dashed', zorder=4))


def plot_small(ax, small, bounds):
    local = subset_by_bounds(small, bounds)
    if local is None: return
    pts = local.geometry.centroid
    ax.scatter(pts.x, pts.y, s=6, marker='x', c='black', linewidths=.45,
               label='Small static obstacles', zorder=6, rasterized=True)


def make_overview(city, buildings, crops, output, cmap, norm, formats, dpi):
    fig, ax = plt.subplots(figsize=(7.2,7.3))
    polygon_collection(ax, buildings, cmap, norm)
    bounds = tuple(buildings.total_bounds)
    lim = square_limits(bounds, .03)
    for number, center, radius, subset, cb, tall in crops:
        ax.add_patch(Rectangle((cb[0],cb[1]), cb[2]-cb[0], cb[3]-cb[1],
                               fc='none', ec='black', lw=1.6, linestyle=['--','-.',':'][((number-1)%3)], zorder=5))
        ax.text(cb[0], cb[3], f' C{number}', ha='left', va='bottom', fontsize=8, weight='bold',
                bbox={'fc':'white','ec':'none','alpha':.9,'pad':.5})
    with_offset_axes(ax, ((bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2), lim)
    style_ax(ax); scale_and_north(ax,lim)
    ax.set_title(f'{city} | urban map', fontsize=11, weight='bold', pad=10)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), ax=ax, label='Building height (m)',
                 shrink=.72, fraction=.046, pad=.02)
    save_fig(fig, output/'overview', formats, dpi)


def make_crop_2d(city, number, subset, bounds, small, lines, output, cmap, norm, formats, dpi):
    fig, ax = plt.subplots(figsize=(7.2,7.3))
    plot_lines(ax, lines, bounds)
    polygon_collection(ax, subset, cmap, norm, edge='#2e2e2e',lw=.15)
    plot_small(ax, small, bounds)
    with_offset_axes(ax,((bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2),bounds)
    style_ax(ax);scale_and_north(ax,bounds)
    ax.set_title(f'{city} | crop C{number} | plan view',fontsize=11,weight='bold',pad=10)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,label='Building height (m)',
                 shrink=.72,fraction=.046,pad=.02)
    save_fig(fig,output/f'crop_{number:02d}_plan',formats,dpi)


def make_crop_3d(city, number, subset, bounds, output, cmap, norm, formats, dpi):
    fig = plt.figure(figsize=(8.0,6.8))
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    surfaces, colors = [], []
    x0,y0,x1,y1 = bounds; ox,oy=(x0+x1)/2,(y0+y1)/2
    for g,h in zip(subset.geometry,subset['_h']):
        xy = np.asarray(g.exterior.coords)[:,:2].copy()
        if len(xy)<4:continue
        xy[:,0]-=ox;xy[:,1]-=oy
        color = cmap(norm(h))
        roof = [(float(x),float(y),float(h)) for x,y in xy[:-1]]
        if len(roof)>=3: surfaces.append(roof);colors.append(color)
        for (xa,ya),(xb,yb) in zip(xy[:-1],xy[1:]):
            surfaces.append([(xa,ya,0),(xb,yb,0),(xb,yb,h),(xa,ya,h)])
            colors.append((*color[:3],.32))
    if surfaces:
        pc = Poly3DCollection(surfaces,facecolors=colors,edgecolors='black',zsort='average',rasterized=True)
        ax.add_collection3d(pc)
    hw=(x1-x0)/2; hh=(y1-y0)/2
    ax.set_xlim(-hw,hw);ax.set_ylim(-hh,hh)
    max_h = float(subset['_h'].max())
    ax.set_zlim(0,max(120.,max_h)*1.02)
    ax.set_box_aspect((x1-x0,y1-y0,max(120.,max_h)*2.0),zoom=.85)
    ax.view_init(elev=30,azim=-60)
    ax.set_xlabel('East offset (m)',fontsize=9,labelpad=5)
    ax.set_ylabel('North offset (m)',fontsize=9,labelpad=5)
    ax.set_zlabel('Height (m)',fontsize=9,labelpad=4)
    ax.tick_params(labelsize=7)
    ax.set_title(f'{city} | crop C{number} | 3D buildings',fontsize=11,weight='bold')
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.5,pad=.12,
                 label='Building height (m)')
    save_fig(fig,output/f'crop_{number:02d}_3d',formats,dpi)


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--maps',nargs='+',required=True,help='GeoJSON file paths or quoted glob patterns')
    ap.add_argument('--out',default='paper_maps')
    ap.add_argument('--crops',type=int,default=3)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--target-buildings',type=int,default=500,help='Simulator TARGET_CROP_BUILDINGS')
    ap.add_argument('--max-radius',type=float,default=800,help='Simulator MAX_CROP_RADIUS, m')
    ap.add_argument('--tall-prob',type=float,default=.5,help='Simulator TALL_CROP_PROB')
    ap.add_argument('--height-col',default=None)
    ap.add_argument('--height-scale',type=float,default=1.)
    ap.add_argument('--height-vmax',type=float,default=120.,help='Common height scale across cities (m)')
    ap.add_argument('--dpi',type=int,default=600)
    ap.add_argument('--formats',nargs='+',choices=['png','pdf','svg'],default=['png','pdf','svg'])
    ap.add_argument('--skip-3d',action='store_true')
    args=ap.parse_args()
    paths = list(dict.fromkeys(p for pattern in args.maps for p in sorted(glob.glob(pattern))))
    if not paths: ap.error('No GeoJSON files matched --maps')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                          'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.7,
                          'savefig.facecolor':'white','figure.facecolor':'white'})
    cmap=plt.get_cmap('viridis')
    norm=Normalize(0,args.height_vmax,clip=True)
    rows=[]
    for ci,path in enumerate(paths):
        city=Path(path).stem.replace('_urban','').replace('_buildings','').replace('_',' ').title()
        print(f'[{ci+1}/{len(paths)}] Reading {path}',flush=True)
        buildings,small,lines,hcol=read_city(path,args.height_col,args.height_scale)
        crops=sample_crops(buildings,args.crops,args.seed+ci*1000,args.target_buildings,args.max_radius,args.tall_prob)
        folder=Path(args.out)/Path(path).stem
        make_overview(city,buildings,crops,folder,cmap,norm,args.formats,args.dpi)
        for number,center,radius,subset,bounds,tall in crops:
            make_crop_2d(city,number,subset,bounds,small,lines,folder,cmap,norm,args.formats,args.dpi)
            if not args.skip_3d:
                make_crop_3d(city,number,subset,bounds,folder,cmap,norm,args.formats,args.dpi)
            rows.append(dict(map=Path(path).name,crop=f'C{number}',center_easting_m=round(center[0],2),
                             center_northing_m=round(center[1],2),knn_radius_m=round(radius,2),
                             crop_buildings=len(subset),crop_width_m=round(bounds[2]-bounds[0],2),
                             crop_height_m=round(bounds[3]-bounds[1],2),tall_center_preference=tall,
                             height_column=hcol,seed=args.seed+ci*1000))
        print(f'  Saved {folder} | buildings={len(buildings):,}, small={len(small):,}, crops={len(crops)}',flush=True)
    meta=Path(args.out)/'crop_metadata.csv'
    meta.parent.mkdir(parents=True,exist_ok=True)
    with meta.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);writer.writeheader();writer.writerows(rows)
    print('Done. Metadata:',meta)


if __name__=='__main__':
    main()
