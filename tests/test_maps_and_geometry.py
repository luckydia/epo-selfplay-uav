"""Synthetic regression checks for maps and geometry."""


import math

import numpy as np

from src.uav_epo.config import (
    ACTION_DIM,
    DRONE_COLLISION_DISTANCE,
    N_RAYS,
    RAY_RANGE,
    RAY_STEP,
    SMALL_OBS_MARGIN,
    TAIL_OBS_DIM,
    WELL_CLEAR_DISTANCE,
    WIRE_BAND,
)
from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
from src.uav_epo.envs.geometry import (
    route_encounter_distance,
    swept_distances_to_actors,
    swept_pair_distances,
)
from src.uav_epo.maps.building_map import BuildingMap, _ray_cylinders, _ray_walls
from src.uav_epo.maps.sources import make_synthetic_source

def _st_heightmap() -> None:
    # Measure roof clearance on a map without nearby obstacle cylinders.
    m = BuildingMap(make_synthetic_source(static_obstacles=False))
    ix, iy = np.unravel_index(m.H.argmax(), m.H.shape)
    x = m.xmin + (ix + 0.5) * m.res
    y = m.ymin + (iy + 0.5) * m.res
    height = m.H[ix, iy]
    assert m.collides_many(np.array([[x, y, height - 1.0]]))[0], "inside building below roof must collide"
    assert not m.collides_many(np.array([[x, y, height + 1.0]]))[0], "above roof must be free"
    cl = m.clearance_many(np.array([[x, y, height + 4.0]]))[0]
    assert abs(cl - 4.0) < 1e-3, f"clearance above roof should be 4 m, got {cl}"
    xmax = m.bounds[1]
    assert m.out_of_bounds_many(np.array([[xmax + 1.0, 0.0, 10.0]]))[0], "x outside bounds"
    assert m.out_of_bounds_many(np.array([[0.0, 0.0, -1.0]]))[0], "z below ground"
    assert (m.H > 0).mean() > 0.05, "height map is (almost) empty"

def _st_swept_drone_collisions() -> None:
    """Cross-through, near miss, parallel and stationary cases."""
    # Both end 4 m apart, but cross at the same instant => collision.
    a = np.array([[-2., 0., 0.], [2., 0., 0.]])
    b = np.array([[2., 0., 0.], [-2., 0., 0.]])
    D = swept_pair_distances(a, b)
    assert D[0, 1] < 1e-8 and np.isinf(D[0, 0])
    # 3 m separation: well-clear near miss without hard collision.
    a = np.array([[-2., 0., 0.], [2., 3., 0.]])
    b = np.array([[2., 0., 0.], [-2., 3., 0.]])
    D = swept_pair_distances(a, b)
    assert DRONE_COLLISION_DISTANCE <= D[0, 1] < WELL_CLEAR_DISTANCE
    assert abs(D[0, 1] - 3.0) < 1e-8
    # Constant parallel separation and no relative motion.
    a = np.array([[0., 0., 0.], [0., 8., 0.]])
    b = np.array([[1., 0., 0.], [1., 8., 0.]])
    assert abs(swept_pair_distances(a, b)[0, 1] - 8.) < 1e-8
    assert abs(swept_pair_distances(a, a)[0, 1] - 8.) < 1e-8
    assert np.isinf(swept_pair_distances(a[:1], b[:1])[0, 0])

def _st_swept_hazard_crossing() -> None:
    # Actor paths cross mid-step while both endpoint separations exceed the collision radius.
    drone0 = np.array([[-5.0, 0.0, 0.0]])
    drone1 = np.array([[5.0, 0.0, 0.0]])
    hazard0 = np.array([5.0, 0.0, 0.0])
    hazard1 = np.array([-5.0, 0.0, 0.0])
    assert np.linalg.norm(drone0[0] - hazard0) > DRONE_COLLISION_DISTANCE
    assert np.linalg.norm(drone1[0] - hazard1) > DRONE_COLLISION_DISTANCE
    assert swept_distances_to_actors(drone0, drone1, hazard0, hazard1)[0, 0] < 1e-8

def _st_encounter_helper() -> None:
    meet = route_encounter_distance([0, 0, 0], [100, 0, 0], np.array([[50.0, -50.0, 0.0]]), np.array([[50.0, 50.0, 0.0]]))
    assert meet < 5.0, f"drones reaching the crossing point together must meet, got {meet}"
    late = route_encounter_distance([0, 0, 0], [100, 0, 0], np.array([[50.0, -300.0, 0.0]]), np.array([[50.0, 50.0, 0.0]]))
    assert late > 40.0, f"a drone passing the crossing point much later must not count, got {late}"

def _st_small_obstacles() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source()], num_drones=2)
    env.reset()
    m = env.map
    assert len(m.obs_h) > 20 and len(m.wire_h) > 20 and len(m.road_seg) > 5, "crop has no poles / wires / roads"
    x, y = m.obs_xy[0]
    h, r = float(m.obs_h[0]), float(m.obs_r[0])
    assert m.collides_many(np.array([[x + 0.3, y, h - 1.0]]))[0], "pole must collide below its top"
    assert not m.collides_many(np.array([[x, y, h + 3.0]]))[0], "3 m above the pole top must be free"
    assert not m.collides_many(np.array([[x + r + SMALL_OBS_MARGIN + 1.0, y, 3.0]]))[0], "outside the margin must be free"
    assert m.small_clearance_many(np.array([[x, y, h + 3.0]]))[0] <= 3.0 + 1e-3
    seg, wh = m.wire_seg[0], float(m.wire_h[0])
    mid = [(seg[0] + seg[2]) / 2, (seg[1] + seg[3]) / 2]
    pts = np.array([[mid[0], mid[1], wh], [mid[0], mid[1], wh + WIRE_BAND + 0.5], [mid[0], mid[1], wh - WIRE_BAND - 0.5]])
    hit = m.small_collides_many(pts)
    assert hit[0] and not hit[1] and not hit[2], f"wire band collision wrong: {hit}"
    mask = m.small_block_mask(h, 3.0, m.nx, m.ny, m.res)          # a planner flying at the pole's height must avoid it
    assert mask[int((x - m.xmin) // m.res), int((y - m.ymin) // m.res)], "A* mask does not block the pole"

    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=1)
    m = env.map
    m.obs_xy = env.pos[:, :2].copy()
    m.obs_h = env.pos[:, 2].copy()
    m.obs_r = np.ones(1, dtype=np.float32)
    env.vel[:] = 0.0
    assert not m._raster_collides_many(env.pos).any()
    _, _, terminated, _, info = env.step(np.zeros((1, ACTION_DIM), dtype=np.float32))
    assert terminated[0] and info["building_collision"][0]
    assert info["small_obstacle_collision"][0] and info["n_small_obstacle_collisions"] == 1

def _st_ray_math() -> None:
    rng = np.random.RandomState(1)
    p = np.array([0.0, 0.0, 5.0])
    cx, cy, cr, ch = np.array([12.0, -8.0]), np.array([3.0, 20.0]), np.array([1.0, 2.0]), np.array([10.0, 4.0])
    d = rng.randn(300, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t_an = _ray_cylinders(p[None], d[None], cx[None], cy[None], cr[None], ch[None], np.ones((1, 2), bool), 60.0)[0].min(axis=1)
    ts = np.arange(0.0, 60.0, 0.02)
    pts = p[None, None, :] + d[:, None, :] * ts[None, :, None]
    hit = np.zeros(pts.shape[:2], dtype=bool)
    for k in range(2):
        hit |= (np.hypot(pts[..., 0] - cx[k], pts[..., 1] - cy[k]) <= cr[k]) & (pts[..., 2] >= 0) & (pts[..., 2] <= ch[k])
    first = np.where(hit.any(1), ts[hit.argmax(1)], np.inf)
    assert (np.isfinite(t_an) == np.isfinite(first)).all(), "cylinder rays: hit / miss disagree with brute force"
    both = np.isfinite(t_an)
    assert np.abs(t_an[both] - first[both]).max() < 0.05, "cylinder ray distance wrong"
    seg = np.array([[10.0, -10.0, 10.0, 10.0], [-5.0, 8.0, 15.0, 8.0]])
    wz = np.array([6.0, 4.0])
    t_w = _ray_walls(p[None], d[None], seg[None], wz[None], np.ones((1, 2), bool), 2.0, 60.0)[0].min(axis=1)
    hitw = np.zeros(pts.shape[:2], dtype=bool)
    for k in range(2):
        a, b = seg[k, :2], seg[k, 2:]
        ab = b - a
        tt = np.clip(((pts[..., 0] - a[0]) * ab[0] + (pts[..., 1] - a[1]) * ab[1]) / (ab @ ab), 0.0, 1.0)
        dd = np.hypot(pts[..., 0] - (a[0] + tt * ab[0]), pts[..., 1] - (a[1] + tt * ab[1]))
        hitw |= (dd <= 0.03) & (np.abs(pts[..., 2] - wz[k]) <= 2.0)
    firstw = np.where(hitw.any(1), ts[hitw.argmax(1)], np.inf)
    assert int(np.isfinite(t_w).sum()) == int(np.isfinite(firstw).sum()), "wall rays: hit count differs from brute force"
    bw = np.isfinite(t_w) & np.isfinite(firstw)
    assert np.abs(t_w[bw] - firstw[bw]).max() < 0.1, "wall ray distance wrong"

def _st_rays() -> None:
    env = MultiDroneBuildingEnv(sources=[make_synthetic_source(static_obstacles=False)], num_drones=1)   # buildings only
    env.reset()
    m = env.map
    # A controlled wall keeps this check independent of the randomly chosen footprint.
    m.H.fill(0.0)
    ix, iy = m.nx // 2, m.ny // 2
    wall = ix + math.ceil(8.0 / m.res)
    m.H[wall:wall + 2, iy - 2:iy + 3] = 20.0
    z = 8.0
    env.pos[0] = [m.xmin + (ix + 0.5) * m.res, m.ymin + (iy + 0.5) * m.res, z]
    env.vel[0] = 0.0
    env.goal[0] = env.pos[0] + np.array([100.0, 0.0, 0.0], dtype=np.float32)
    assert not m.collides_many(env.pos)[0], "test point is inside a building"
    obs = env._get_obs()
    rays = obs[0, -(N_RAYS + TAIL_OBS_DIM):-TAIL_OBS_DIM] * RAY_RANGE
    assert 5.0 <= rays[0] <= 11.0, f"ray 0 (toward the goal) should see the wall about 8 m ahead, got {rays[0]:.1f} m"
    assert rays[-2] >= RAY_RANGE - 1e-3, "free sky above must read the maximum range"
    assert abs(rays[-1] - z) <= RAY_STEP + 0.5, f"down ray should measure the height above ground ({z:.1f} m), got {rays[-1]:.1f}"
    ray_obs = obs[0, -(N_RAYS + TAIL_OBS_DIM):-TAIL_OBS_DIM]
    assert (ray_obs >= 0.0).all() and (ray_obs <= 1.0 + 1e-6).all()


def _st_held_out_maps() -> None:
    from pathlib import Path
    from unittest import TestCase

    from src.uav_epo.config import held_out_geojson_paths

    train_map = "geojson_maps/train.geojson"
    test_map = "geojson_maps/heldout.geojson"
    absolute_train_map = str(Path(train_map).resolve())
    check = TestCase()
    for defaults, override in (([absolute_train_map], None), ([test_map], [absolute_train_map])):
        with check.assertRaisesRegex(ValueError, "overlap"):
            held_out_geojson_paths([train_map], defaults, override)
    assert held_out_geojson_paths([train_map], [test_map]) == [test_map]
    assert held_out_geojson_paths(["synthetic"], [test_map]) == ["synthetic"]
    assert held_out_geojson_paths(["synthetic"], [test_map], ["synthetic"]) == ["synthetic"]


def _st_cli_map_splits() -> None:
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    from unittest import TestCase
    from unittest.mock import patch

    from src.uav_epo import cli

    train_map = "geojson_maps/train.geojson"
    eval_map = "geojson_maps/validation.geojson"
    with patch.object(cli, "train_epo_selfplay") as train, patch.object(cli, "set_active_realism"):
        with redirect_stdout(StringIO()):
            cli.main(["--mode", "train", "--maps", train_map,
                      "--eval-maps", eval_map, "--test-maps", train_map])
        assert train.call_args.kwargs["eval_map_paths"] == [eval_map]
        with redirect_stderr(StringIO()) as stderr, TestCase().assertRaises(SystemExit) as exc:
            cli.main(["--mode", "train", "--maps", train_map, "--eval-maps", train_map])
        assert exc.exception.code == 2 and "overlap" in stderr.getvalue()
