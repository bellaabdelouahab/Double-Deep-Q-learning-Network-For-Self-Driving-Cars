"""`sim/collision.py`: how far each car's outline is from the walls."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sdc.sim.gates import FAR

from .physics import Cars
from .track import Tracks, sdf_at


def gate_open(tr: Tracks, c: Cars) -> jax.Array:
    """(cars, G) whether each gate of the car's track is open now (`gates.is_open`)."""
    t = c.track
    cycle = jnp.mod(c.steps[:, None] / tr.gate_period[t] + c.gate_phase, 1.0)
    return cycle < tr.gate_open[t]


def closed_posts(tr: Tracks, c: Cars) -> jax.Array:
    """(cars, G * posts, 3) the posts of the closed gates; open ones' far off, radius 0."""
    posts = tr.gate_posts[c.track]  # (cars, G, P, 3)
    shut = ~gate_open(tr, c)[..., None]
    x = jnp.where(shut, posts[..., 0], FAR)
    y = jnp.where(shut, posts[..., 1], FAR)
    r = jnp.where(shut, posts[..., 2], 0.0)
    return jnp.stack([x, y, r], axis=-1).reshape(c.x.shape[0], -1, 3)


def disc_distance(discs: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
    """Distance from points (cars, m) to the nearest of each car's discs (cars, K, 3)."""
    dx = x[..., None] - discs[:, None, :, 0]
    dy = y[..., None] - discs[:, None, :, 1]
    return (jnp.hypot(dx, dy) - discs[:, None, :, 2]).min(axis=-1)


def world_at(tr: Tracks, c: Cars, x: jax.Array, y: jax.Array) -> jax.Array:
    """`field.world_at` for points (cars, m): walls and the car's own obstacles."""
    d = sdf_at(tr, c.track[:, None], x, y)
    if c.discs.shape[1]:
        d = jnp.minimum(d, disc_distance(c.discs, x, y))
    if tr.gate_s.shape[1]:
        d = jnp.minimum(d, disc_distance(closed_posts(tr, c), x, y))
    return d


def clearance(tr: Tracks, samples: jax.Array, radius: float, c: Cars) -> jax.Array:
    """`collision.clearance`; `samples` is the outline, `radius` its reach."""
    centre = world_at(tr, c, c.x[:, None], c.y[:, None])[:, 0]
    cs, sn = jnp.cos(c.yaw)[:, None], jnp.sin(c.yaw)[:, None]
    px = c.x[:, None] + cs * samples[:, 0] - sn * samples[:, 1]
    py = c.y[:, None] + sn * samples[:, 0] + cs * samples[:, 1]
    edge = world_at(tr, c, px, py).min(axis=1)
    return jnp.where(centre > 2 * radius, centre - radius, edge)
