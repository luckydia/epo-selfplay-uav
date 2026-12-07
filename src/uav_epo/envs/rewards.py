"""Conversion of latent reward styles to reward weights."""


import numpy as np

from ..config import SAFETY_STYLE_BASE, SAFETY_STYLE_SPREAD

def style_from_z(z, bounded_risk: bool = False) -> np.ndarray:
    """Map style genes in [-1, 1]^3 to reward multipliers.

    urgency = 4^z0 in [0.25, 4]            (multiplies the step cost)
    risk    = 3^z1 in [0.33, 3], or with bounded_risk
              SAFETY_STYLE_BASE + SAFETY_STYLE_SPREAD * z1 in [1.1, 1.4]
              (multiplies collision / proximity / clearance penalties)
    speed   = 0.75 + 0.25 z2 in [0.5, 1]   (penalty above this fraction of MAX_SPEED)
    """
    z = np.asarray(z, dtype=np.float32)
    risk = SAFETY_STYLE_BASE + SAFETY_STYLE_SPREAD * z[..., 1] if bounded_risk else 3.0 ** z[..., 1]
    return np.stack([4.0 ** z[..., 0], risk, 0.75 + 0.25 * z[..., 2]], axis=-1).astype(np.float32)
