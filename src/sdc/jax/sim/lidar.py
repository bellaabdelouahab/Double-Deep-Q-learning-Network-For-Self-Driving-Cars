"""`sim/lidar.py`: sphere-traced beams on every car's track."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sdc.sim.lidar import HIT_TOLERANCE, MAX_STEPS, LidarSettings

from .physics import Cars
from .track import Tracks, sdf_at


def scan(
    tr: Tracks,
    res: float,
    ls: LidarSettings,
    mount: tuple[float, float],
    angles: jax.Array,
    c: Cars,
    key: jax.Array | None = None,
) -> jax.Array:
    """`Lidar.scan` (cars, beams); with `key`, noisy and with dropouts."""
    mx, my = mount
    cs, sn = jnp.cos(c.yaw), jnp.sin(c.yaw)
    ox, oy = c.x + cs * mx - sn * my, c.y + sn * mx + cs * my
    angle = c.yaw[:, None] + angles
    dx, dy = jnp.cos(angle), jnp.sin(angle)
    t = c.track[:, None]

    def march(carry: tuple[int, jax.Array, jax.Array]) -> tuple[int, jax.Array, jax.Array]:
        i, dist, active = carry
        d = sdf_at(tr, res, t, ox[:, None] + dx * dist, oy[:, None] + dy * dist)
        active = active & (d > HIT_TOLERANCE)
        dist = jnp.where(active, dist + d, dist)
        over = active & (dist >= ls.max_range)
        return i + 1, jnp.where(over, ls.max_range, dist), active & ~over

    # stops once every beam has hit something, usually well before MAX_STEPS
    start = (0, jnp.zeros_like(angle), jnp.ones(angle.shape, bool))
    going = lambda carry: (carry[0] < MAX_STEPS) & carry[2].any()  # noqa: E731
    d = jnp.maximum(jax.lax.while_loop(going, march, start)[1], 0.0)
    if key is None:
        return d
    k1, k2 = jax.random.split(key)
    if ls.noise > 0:
        d = d * (1 + ls.noise * jax.random.normal(k1, d.shape, d.dtype))
    if ls.dropout > 0:
        d = jnp.where(jax.random.uniform(k2, d.shape) < ls.dropout, ls.max_range, d)
    return jnp.clip(d, 0.0, ls.max_range)
