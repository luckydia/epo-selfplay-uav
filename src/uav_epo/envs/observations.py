"""UAV observation construction and simulated sensing."""


import math

import numpy as np

from ..config import (
    AGL_SCALE,
    CLEARANCE_RADIUS,
    CPA_HORIZON,
    DT,
    EGO_FRAME,
    HAZARD_FEATURES,
    LOCAL_DRONE_FEATURES,
    LOCAL_OBS_RADIUS,
    MAX_LOCAL_DRONES,
    MAX_LOCAL_HAZARDS,
    NEAR_SCALE,
    N_RAYS,
    OBS_SCALE,
    RAY_DIRS_LOCAL,
    RAY_RANGE,
    Z_SCALE,
)

def build_observations(env, clearance: np.ndarray | None = None) -> np.ndarray:
    """
    All vectors are in the goal-aligned frame (x = horizontal bearing to the goal) if EGO_FRAME. With realism the
    policy sees ESTIMATES only: noisy / biased position, noisy velocity, a range-limited, FOV-limited range sensor
    (clearance and height above ground come from it), delayed neighbour broadcasts, its previous command and a noisy
    wind estimate.
    """
    N = env.num_drones
    m = env.map
    R = env.realism
    real = bool(R.enabled)
    scale = env.real_scale if real else 0.0
    env._update_yaw()
    pos_est = env.est_pos()
    pos_goal = env.est_pos(terminal=True)
    vel_est = env.est_vel()
    rel_w = env.goal - pos_goal
    dist = np.linalg.norm(rel_w, axis=1, keepdims=True)
    rel = env.world_to_local(rel_w)
    f_dir = rel / np.maximum(dist, 1e-6)                                     # unit vector to the goal
    f_far = np.clip(rel / OBS_SCALE, -3.0, 3.0)                              # coarse: whole crop
    f_near = np.clip(rel / NEAR_SCALE, -1.0, 1.0)                            # fine: last 20 m
    f_dist = np.minimum(dist / OBS_SCALE, 4.0)
    f_vel = env.world_to_local(vel_est) / env.vmax
    f_z = pos_est[:, 2:3] / Z_SCALE
    f_ceil = np.clip((env.ceiling - pos_est[:, 2:3]) / AGL_SCALE, -1.0, 1.0)

    # range sensor: ray directions are rotated with the frame, so ray 0 always points toward the goal
    Lx, Ly, Lz = RAY_DIRS_LOCAL[None, :, 0], RAY_DIRS_LOCAL[None, :, 1], RAY_DIRS_LOCAL[None, :, 2]
    c, s = np.cos(env.yaw)[:, None], np.sin(env.yaw)[:, None]
    dirs = np.stack([c * Lx - s * Ly, s * Lx + c * Ly, np.broadcast_to(Lz, (N, Lx.shape[1]))], axis=-1)
    if real:
        vis = env.ray_vis
        ray_dist = np.full((N, N_RAYS), R.sensor_range, dtype=np.float64)
        d_vis = m.cast_rays(env.pos.astype(np.float64), dirs[:, vis], env.sensor_rng, R.sensor_range).astype(np.float64)
        if R.ray_noise_std > 0.0 and scale > 0.0:                            # noise only on returns, not on "nothing seen"
            hit = d_vis < R.sensor_range - 1e-3
            noise = env.sensor_rng.randn(*d_vis.shape) * R.ray_noise_std * scale
            d_vis = np.where(hit, np.clip(d_vis + noise, 0.0, R.sensor_range), d_vis)
        ray_dist[:, vis] = d_vis                                             # rays outside the FOV stay at "max range"
        f_rays = (ray_dist / R.sensor_range).astype(np.float32)
        f_agl = np.clip(ray_dist[:, -1:] / AGL_SCALE, 0.0, 4.0)              # downward ray = radar altimeter
        f_clear = np.minimum(ray_dist.min(axis=1, keepdims=True), CLEARANCE_RADIUS) / CLEARANCE_RADIUS
    else:
        if clearance is None:
            clearance = m.clearance_many(env.pos)
        ray_dist = m.cast_rays(env.pos.astype(np.float64), dirs, env.sensor_rng)
        f_rays = ray_dist / RAY_RANGE
        h_below, _ = m.height_at(env.pos[:, 0], env.pos[:, 1])
        f_agl = np.clip((env.pos[:, 2] - h_below) / AGL_SCALE, 0.0, 4.0)[:, None]      # height above the roof / ground
        f_clear = (clearance / CLEARANCE_RADIUS)[:, None]
    env.last_rays = (dirs, np.asarray(ray_dist), env.ray_vis.copy() if real else np.ones(N_RAYS, dtype=bool))

    f_drones = np.zeros((N, MAX_LOCAL_DRONES, LOCAL_DRONE_FEATURES), dtype=np.float32)
    if N > 1:
        if real:                                   # delayed, noisy broadcasts, dead-reckoned to now
            Pn = env.rx_pos + env.rx_vel * (env.rx_age * DT)[..., None]
            Rw = Pn - pos_est[:, None, :]
            Vw = env.rx_vel - vel_est[:, None, :]
            phaseM = env.rx_phase
            D = np.where(env.rx_valid, np.linalg.norm(Rw, axis=-1), np.inf)
        else:
            Rw = env.pos[None, :, :] - env.pos[:, None, :]                  # (i, j): from i to j
            Vw = env.vel[None, :, :] - env.vel[:, None, :]
            phaseM = np.broadcast_to(env.mission_phase[None, :], (N, N))
            D = np.linalg.norm(Rw, axis=-1)
        if EGO_FRAME:
            c, s = np.cos(env.yaw)[:, None], np.sin(env.yaw)[:, None]
            Rl = np.stack([c * Rw[..., 0] + s * Rw[..., 1], -s * Rw[..., 0] + c * Rw[..., 1], Rw[..., 2]], axis=-1)
            Vl = np.stack([c * Vw[..., 0] + s * Vw[..., 1], -s * Vw[..., 0] + c * Vw[..., 1], Vw[..., 2]], axis=-1)
        else:
            Rl, Vl = Rw, Vw
        if env.fixed_missions:
            D[:, ~env.active] = np.inf
        np.fill_diagonal(D, np.inf)
        slots = min(MAX_LOCAL_DRONES, N - 1)
        rows = np.arange(N)[:, None]
        order = np.argsort(D, axis=1)[:, :slots]
        near = D[rows, order] <= LOCAL_OBS_RADIUS                     # sorted, so this is a prefix of the slots
        r, v = Rw[rows, order], Vw[rows, order]
        # Constant-velocity closest approach over a short planning horizon.
        v2 = np.sum(v * v, axis=-1)
        moving = v2 > 1e-8
        tcpa = np.where(moving, np.clip(-np.sum(r * v, axis=-1) / np.where(moving, v2, 1.0), 0.0, CPA_HORIZON), 0.0)
        dcpa = np.linalg.norm(r + tcpa[..., None] * v, axis=-1)
        features = np.concatenate([
            Rl[rows, order] / LOCAL_OBS_RADIUS,
            Vl[rows, order] / (2.0 * env.vmax),
            (tcpa / CPA_HORIZON)[..., None],
            np.minimum(dcpa / LOCAL_OBS_RADIUS, 1.0)[..., None],
            np.asarray(phaseM, dtype=np.float64)[rows, order][..., None],
        ], axis=-1)
        f_drones[:, :slots] = np.where(near[..., None], features, 0.0)
    f_drones = f_drones.reshape(N, -1)

    f_phase = env.mission_phase[:, None].astype(np.float32)
    f_pad_free = (env.pad_busy_until[env.station_id] <= env.steps).astype(np.float32)[:, None]
    f_time = np.clip(1.0 - env.agent_steps / float(env.max_episode_steps), 0.0, 1.0)[:, None].astype(np.float32)   # time left
    f_prev = env.world_to_local(env.prev_cmd)                              # command still "in the air" (delay)
    if real:
        f_wind = np.clip(env.world_to_local(env.est_wind()) / max(R.wind_max, 1.0), -3.0, 3.0)
    else:
        f_wind = np.zeros((N, 3), dtype=np.float32)
    obs_parts = [f_dir, f_far, f_near, f_dist, f_vel, f_z, f_agl, f_clear, f_ceil, f_drones, f_rays,
                 f_phase, f_pad_free, f_time, f_prev, f_wind]
    if env.hazard_mode != "off":
        hazard_obs = np.zeros((N, MAX_LOCAL_HAZARDS, HAZARD_FEATURES), dtype=np.float32)
        relative = env.hazard_pos[None, :, :] - pos_est[:, None, :]
        distance = np.linalg.norm(relative, axis=-1)
        visible_range = min(LOCAL_OBS_RADIUS, R.sensor_range if real else LOCAL_OBS_RADIUS)
        in_range = env.hazard_active[None, :] & (distance <= visible_range)
        clear_view = np.zeros_like(in_range)
        pair_drone, pair_hazard = np.nonzero(in_range)
        if pair_drone.size:                            # one ray per (drone, hazard) pair, true positions
            clear_view[pair_drone, pair_hazard] = m.line_of_sight_many(
                env.pos[pair_drone], env.hazard_pos[pair_hazard], visible_range)
        for i in range(N):
            c, s = math.cos(float(env.yaw[i])), math.sin(float(env.yaw[i]))
            slot = 0
            for h in np.argsort(distance[i]):
                if slot >= MAX_LOCAL_HAZARDS:
                    break
                if not (in_range[i, h] and clear_view[i, h]):
                    continue
                if real and R.sensor_hfov_deg < 360.0:
                    forward = np.array([c * relative[i, h, 0] + s * relative[i, h, 1],
                                        -s * relative[i, h, 0] + c * relative[i, h, 1]])
                    if abs(math.degrees(math.atan2(float(forward[1]), float(forward[0])))) > 0.5 * R.sensor_hfov_deg:
                        continue
                rel = relative[i, h]
                rel_vel = env.hazard_vel[h] - vel_est[i]
                if real:
                    rel = rel.copy()
                    rel_norm = float(np.linalg.norm(rel))
                    if rel_norm > 1e-6 and R.ray_noise_std > 0.0:
                        measured_range = max(0.0, rel_norm + float(env.sensor_rng.randn())
                                             * R.ray_noise_std * env.real_scale)
                        rel *= measured_range / rel_norm
                    if R.vel_sigma > 0.0:
                        rel_vel = rel_vel + env.sensor_rng.randn(3).astype(np.float32) * R.vel_sigma * env.real_scale
                hazard_obs[i, slot, :3] = [c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], rel[2]]
                hazard_obs[i, slot, :3] /= visible_range
                hazard_obs[i, slot, 3:6] = [c * rel_vel[0] + s * rel_vel[1], -s * rel_vel[0] + c * rel_vel[1], rel_vel[2]]
                hazard_obs[i, slot, 3:6] /= 2.0 * env.vmax
                hazard_obs[i, slot, 6] = 1.0 if env.hazard_kind[h] == 0 else -1.0
                hazard_obs[i, slot, 7] = 1.0
                slot += 1
        obs_parts.append(hazard_obs.reshape(N, -1))
    obs = np.concatenate(obs_parts, axis=1).astype(np.float32)
    if obs.shape[1] != env.obs_dim:
        raise RuntimeError(f"Observation dimension mismatch: {obs.shape[1]} vs {env.obs_dim}")
    return obs

def update_sensing(env) -> None:
    """Advance the localisation error (once per env step, AFTER the move) and the broadcast channel."""
    if not env.realism.enabled:
        return
    R, N = env.realism, env.num_drones
    rho = math.exp(-DT / max(R.pos_corr_time, 1e-3))
    w = env.noise_rng.randn(N, 3) * np.array([1.0, 1.0, R.vert_sigma_factor])
    env.err_noise = (rho * env.err_noise + math.sqrt(max(1.0 - rho * rho, 0.0)) * env.sigma[:, None] * w).astype(np.float32)
    env.canyon = env._canyon_factor(env.pos)
    target = (env.canyon * R.bias_max * env.bias_scale)[:, None] * env.bias_dir
    env.err_bias = (env.err_bias + (target - env.err_bias) * min(1.0, DT / max(R.bias_corr_time, 1e-3))).astype(np.float32)
    env.pos_err = (env.err_bias + env.err_noise).astype(np.float32)
    env.vel_err = (env.noise_rng.randn(N, 3) * R.vel_sigma).astype(np.float32)
    env.wind_err = (env.noise_rng.randn(N, 3) * R.wind_est_sigma).astype(np.float32)
    s = env.real_scale
    env._update_broadcast(env.pos + env.pos_err * s, env.vel + env.vel_err * s)

def update_broadcast(env, pos_est: np.ndarray, vel_est: np.ndarray) -> None:
    """Every drone broadcasts its OWN estimate; receivers get it `bc_lat` steps late, noisy, and sometimes not at all."""
    R, N = env.realism, env.num_drones
    s = env.real_scale
    env.bc_pos[1:] = env.bc_pos[:-1]
    env.bc_vel[1:] = env.bc_vel[:-1]
    env.bc_phase[1:] = env.bc_phase[:-1]
    env.bc_pos[0], env.bc_vel[0], env.bc_phase[0] = pos_est, vel_est, env.mission_phase
    env.bc_len = np.minimum(env.bc_len + 1, env.bc_pos.shape[0])
    if N < 2:
        return
    idx = np.arange(N)
    lat = np.minimum(env.bc_lat, env.bc_pos.shape[0] - 1)
    have = env.bc_len > lat                                   # the message of that age exists
    msg_pos, msg_vel, msg_ph = env.bc_pos[lat, idx], env.bc_vel[lat, idx], env.bc_phase[lat, idx]
    ok = (env.noise_rng.rand(N, N) >= R.bcast_drop * s) & have[None, :]
    np.fill_diagonal(ok, False)
    npos = env.noise_rng.randn(N, N, 3) * (R.bcast_pos_sigma * s)
    nvel = env.noise_rng.randn(N, N, 3) * (R.bcast_vel_sigma * s)
    env.rx_pos = np.where(ok[..., None], msg_pos[None] + npos, env.rx_pos)
    env.rx_vel = np.where(ok[..., None], msg_vel[None] + nvel, env.rx_vel)
    env.rx_phase = np.where(ok, msg_ph[None, :], env.rx_phase)
    env.rx_age = np.where(ok, lat[None, :].astype(np.float64), np.minimum(env.rx_age + 1.0, 50.0))
    env.rx_valid = env.rx_valid | ok
