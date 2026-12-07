"""Point-mass time integration."""


import math

import numpy as np

from ..config import DRAG, DT, MAX_ACC, MAX_SPEED

def point_mass_step(
    pos: np.ndarray, vel: np.ndarray, action: np.ndarray, dt: float = DT
) -> tuple[np.ndarray, np.ndarray]:
    """Acceleration-controlled point mass with drag and a speed limit."""
    acc = np.clip(action, -1.0, 1.0) * MAX_ACC
    vel = vel + (acc - DRAG * vel) * dt
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    vel = np.where(speed > MAX_SPEED, vel * (MAX_SPEED / np.maximum(speed, 1e-8)), vel)
    return pos + vel * dt, vel.astype(np.float32)

def realistic_step(env, cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One dynamics step: command delay, command mapping with tilt and vertical limits, first-order lag, wind and drag, then the air-speed limit."""
    R, s = env.realism, env.real_scale
    N = env.num_drones
    sig = R.turb_base + R.turb_frac * float(np.linalg.norm(env.wind_mean))      # OU turbulence (applied with real_scale)
    k = DT / max(R.gust_time, 1e-3)
    axis = np.array([1.0, 1.0, 0.5])
    env.gust = (env.gust * (1.0 - k) + sig * math.sqrt(2.0 * k) * env.noise_rng.randn(N, 3) * axis).astype(np.float32)
    wind = env._wind_vector()
    # the old command is still applied during the first `delay` seconds of the step
    f = np.clip(env.delay_s * s / DT, 0.0, 1.0)[:, None]
    u = f * env.prev_cmd + (1.0 - f) * cmd
    acc_cmd = env._cmd_to_acc(u)
    alpha = (1.0 - np.exp(-DT / np.maximum(env.tau, 1e-3)))[:, None]
    env.acc = (env.acc + (acc_cmd - env.acc) * alpha).astype(np.float32)
    v_rel = env.vel - wind
    vel = env.vel + (env.acc + env.drag_accel(v_rel)) * DT
    v_new = vel - wind
    sp = np.linalg.norm(v_new, axis=1, keepdims=True)
    vel = np.where(sp > env.vmax, wind + v_new * (env.vmax / np.maximum(sp, 1e-8)), vel)
    return env.pos + vel * DT, vel

def command_to_acceleration(env, u: np.ndarray) -> np.ndarray:
    """Convert a normalised command (N, 3) in [-1, 1] to acceleration: tilt-limited horizontal vector, separate up and down limits."""
    R = env.realism
    ah_max = env._ah_max()
    ah = u[:, :2] * ah_max
    n = np.linalg.norm(ah, axis=1, keepdims=True)
    ah = np.where(n > ah_max, ah * (ah_max / np.maximum(n, 1e-8)), ah)
    az = np.where(u[:, 2:3] >= 0.0, u[:, 2:3] * R.acc_up, u[:, 2:3] * R.acc_down)
    return np.concatenate([ah, az], axis=1).astype(np.float32)

def drag_acceleration(env, v_rel: np.ndarray) -> np.ndarray:
    """Acceleration caused by drag for an air-relative velocity (negative along v_rel)."""
    if not env.realism.enabled:
        return -DRAG * v_rel
    R = env.realism
    sp = np.linalg.norm(v_rel, axis=-1, keepdims=True)
    return -(R.drag_lin * v_rel + R.drag_quad * sp * v_rel)
