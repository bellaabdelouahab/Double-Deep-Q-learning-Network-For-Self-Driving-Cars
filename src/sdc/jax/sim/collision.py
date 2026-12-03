"""`sim/collision.py`: how far each car's outline is from the walls."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .physics import Cars
from .track import Tracks, sdf_at


def clearance(tr: Tracks, res: float, samples: jax.Array, radius: float, c: Cars) -> jax.Array:
    """`collision.clearance` without obstacles; `samples` is the outline, `radius` its reach."""
    t = c.track
    centre = sdf_at(tr, res, t, c.x, c.y)
    cs, sn = jnp.cos(c.yaw)[:, None], jnp.sin(c.yaw)[:, None]
    px = c.x[:, None] + cs * samples[:, 0] - sn * samples[:, 1]
    py = c.y[:, None] + sn * samples[:, 0] + cs * samples[:, 1]
    edge = sdf_at(tr, res, t[:, None], px, py).min(axis=1)
    return jnp.where(centre > 2 * radius, centre - radius, edge)
