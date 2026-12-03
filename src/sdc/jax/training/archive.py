"""`training/explore.py` on the device: success rates, cells and the archive of car states.

A cell is (track, stretch of the lap, heading bin, going backwards, sliding). The heading is
taken against the way the car is meant to go, in bins centred on it: bin 0 is facing the right
way, bin `heading_bins / 2` facing backwards. Every live car counts a visit to its cell each
step, and the archive keeps one car state for each of the rarest cells it has met: a car in
a cell not yet archived replaces the archived state whose cell has been visited most, if its
own cell has been visited less. States are kept as a fresh episode starting there: the
episode counters at zero, the faults due as many steps from now as they were.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from sdc.jax.sim.physics import Cars
from sdc.jax.sim.track import Tracks, wrap
from sdc.sim.env import NEVER
from sdc.training.explore import ExploreSettings


class Archive(NamedTuple):
    cars: Cars  # (size,) the states kept
    cell: jax.Array  # (size,) int, the cell of each; -1 an empty slot
    p: jax.Array  # (size,) success of the episodes started there
    visits: jax.Array  # (cells,) int, steps any car spent in each cell
    slot: jax.Array  # (cells,) int, the slot holding the cell; -1 none
    origin: jax.Array  # (cars,) int, the slot each car's episode started from; -1 none


def cell_count(s: ExploreSettings, tracks: int) -> int:
    return tracks * s.s_bins * s.heading_bins * 4


def empty(s: ExploreSettings, like: Cars, tracks: int) -> Archive:
    """An archive with no states, shaped for cars like `like`."""
    n, cells = like.x.shape[0], cell_count(s, tracks)
    size = s.archive_size
    return Archive(
        cars=jax.tree.map(lambda v: jnp.zeros((size, *v.shape[1:]), v.dtype), like),
        cell=jnp.full(size, -1, jnp.int32),
        p=jnp.full(size, 0.5),
        visits=jnp.zeros(cells, jnp.int32),
        slot=jnp.full(cells, -1, jnp.int32),
        origin=jnp.full(n, -1, jnp.int32),
    )


def cells(s: ExploreSettings, tr: Tracks, c: Cars) -> jax.Array:
    """Each car's cell."""
    frac = c.s / tr.length[c.track]
    stretch = jnp.clip(jnp.floor(frac * s.s_bins).astype(jnp.int32), 0, s.s_bins - 1)
    ahead = tr.heading[c.track, c.segment] + jnp.where(c.direction < 0, math.pi, 0.0)
    error = wrap(c.yaw - ahead) + math.pi / s.heading_bins  # bin 0 centred on 0
    heading = jnp.floor(error / (2 * math.pi) * s.heading_bins).astype(jnp.int32)
    heading = jnp.mod(heading, s.heading_bins)
    backwards = (c.vx < 0).astype(jnp.int32)
    slip = jnp.abs(jnp.arctan2(c.vy, jnp.abs(c.vx) + 1e-9))
    sliding = (slip > math.radians(s.slip_deg)).astype(jnp.int32)
    place = (c.track * s.s_bins + stretch) * s.heading_bins + heading
    return (place * 2 + backwards) * 2 + sliding


def ema(
    p: jax.Array, index: jax.Array, ended: jax.Array, success: jax.Array, rate: float
) -> jax.Array:
    """Moving averages `p` after the episodes that `ended`, each counted on its `index`; the
    episodes ending at once count as one step of rate 1 - (1 - rate)^n."""
    k = p.shape[0]
    at = jnp.where(ended, index, k)  # k: dropped
    n = jnp.zeros(k).at[at].add(1.0, mode="drop")
    won = jnp.zeros(k).at[at].add(success.astype(jnp.float32), mode="drop")
    keep = (1 - rate) ** n
    return keep * p + (1 - keep) * won / jnp.maximum(n, 1.0)


def as_start(c: Cars) -> Cars:
    """The cars as fresh episodes starting where they are."""
    zero = jnp.zeros_like(c.travelled)
    due = jnp.where(c.disturb_at >= NEVER, NEVER, jnp.maximum(c.disturb_at - c.steps[:, None], 0))
    return c._replace(
        travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros_like(c.steps), disturb_at=due
    )


def keep(s: ExploreSettings, a: Archive, c: Cars, cell: jax.Array, live: jax.Array) -> Archive:
    """Count the live cars' visits, and archive the rarest new cells among them."""
    n, size, cells_ = cell.shape[0], a.cell.shape[0], a.visits.shape[0]
    visits = a.visits.at[jnp.where(live, cell, cells_)].add(1, mode="drop")
    new = live & (a.slot[cell] < 0)
    # one car per cell: the first in cell order
    order = jnp.argsort(jnp.where(new, cell, cells_))
    sorted_cells = cell[order]
    repeat = jnp.concatenate([jnp.zeros(1, bool), sorted_cells[1:] == sorted_cells[:-1]])
    unique = jnp.zeros(n, bool).at[order].set(new[order] & ~repeat)
    m = min(s.inserts_per_step, n, size)
    rarity, car = jax.lax.top_k(jnp.where(unique, -visits[cell], -jnp.inf), m)
    held = jnp.where(a.cell >= 0, visits[jnp.maximum(a.cell, 0)], jnp.inf)
    common, slot = jax.lax.top_k(held.astype(jnp.float32), m)
    ok = jnp.isfinite(rarity) & (-rarity < common)
    target = jnp.where(ok, slot, size)  # size: dropped
    gone = a.cell[slot]
    slots = a.slot.at[jnp.where(ok & (gone >= 0), gone, cells_)].set(-1, mode="drop")
    slots = slots.at[jnp.where(ok, cell[car], cells_)].set(slot, mode="drop")
    starts = as_start(jax.tree.map(lambda v: v[car], c))
    return a._replace(
        cars=jax.tree.map(lambda old, v: old.at[target].set(v, mode="drop"), a.cars, starts),
        cell=a.cell.at[target].set(cell[car], mode="drop"),
        p=a.p.at[target].set(0.5, mode="drop"),
        visits=visits,
        slot=slots,
    )


def draw(s: ExploreSettings, a: Archive, key: jax.Array) -> tuple[Cars, jax.Array, jax.Array]:
    """A start for every car, should its episode end: an archived state, drawn by how rare
    its cell is and how learnable its episodes are; whether to use it (`archive_share` of
    the time, once there are any); and its slot."""
    k1, k2 = jax.random.split(key)
    n = a.origin.shape[0]
    filled = a.cell >= 0
    rare = 1 / jnp.sqrt(1.0 + a.visits[jnp.maximum(a.cell, 0)])
    w = (a.p * (1 - a.p) + s.floor) * rare
    slot = jax.random.categorical(k1, jnp.where(filled, jnp.log(w), -jnp.inf), shape=(n,))
    use = jax.random.bernoulli(k2, s.archive_share, (n,)) & filled.any()
    return jax.tree.map(lambda v: v[slot], a.cars), use, slot.astype(jnp.int32)
