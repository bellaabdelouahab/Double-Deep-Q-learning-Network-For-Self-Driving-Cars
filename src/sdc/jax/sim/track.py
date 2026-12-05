"""`sim/track.py` and `sim/field.py`: every track stacked on the device, and lookups on them."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sdc.settings import SettingsError
from sdc.sim import gates
from sdc.sim.env import DisturbanceSettings, EnvSettings, onset_steps
from sdc.sim.surface import patches
from sdc.sim.track import Track

WINDOW = 8  # segments searched each side of a car's last one, as Track.project_many


class Tracks(NamedTuple):
    """Every track's map and centre line, stacked. The maps lie end to end in one flat array
    (tracks differ in size and grid resolution); the centre lines are padded to the longest.
    Each track also carries how cars start on it and the faults they meet: its scenario's,
    or the env settings' for a track without one."""

    sdf: jax.Array  # (cells,) every map's rows, one after the other
    offset: jax.Array  # (T,) where each map starts in `sdf`
    size: jax.Array  # (T, 2) rows, cols
    res: jax.Array  # (T,) metres per cell
    origin: jax.Array  # (T, 2)
    line: jax.Array  # (T, P, 2) centre line points
    cum: jax.Array  # (T, P + 1) arc length at each point
    points: jax.Array  # (T,) centre line points (= segments, closed)
    width: jax.Array  # (T, P)
    heading: jax.Array  # (T, P)
    length: jax.Array  # (T,)
    patches: jax.Array  # (T, K, 4) x, y, radius, grip; padding has grip 1
    start: jax.Array  # (T, 11) `START` columns: ranges drawn per episode
    stall: jax.Array  # (T,) stall_seconds
    disturb: jax.Array  # (T, 15) `DISTURB` columns
    onset: jax.Array  # (T, 2) int, first and last step a disturbance can set in at
    # gates (`sim/gates.py`), padded to the most any track has; padding is never ahead
    gate_s: jax.Array  # (T, G) arc length; padding inf
    gate_posts: jax.Array  # (T, G, posts, 3)
    gate_period: jax.Array  # (T, G) agent steps
    gate_open: jax.Array  # (T, G) share of the period open; padding 1 (never shut)


# Tracks.start: ranges as (low, high) pairs, direction +1/-1 or 0 for either
START = ("s", "s", "direction", "heading", "heading", "lateral", "lateral", "speed", "speed",
         "yaw_rate", "yaw_rate")  # fmt: skip
# Tracks.disturb: the chances of each kind (as env.PULL...HIDDEN), then the ranges
DISTURB = ("pull", "brake_failure", "sensitivity", "hidden", "pull_size", "pull_size",
           "brake_kept", "brake_kept", "steer_gain", "steer_gain", "throttle_gain",
           "throttle_gain", "hidden_motion", "hidden_beams", "hidden_beams")  # fmt: skip


def start_row(t: Track, env: EnvSettings) -> list[float]:
    sc = t.scenario
    if sc is None:
        return [0.0, 1.0, 0.0 if env.both_directions else 1.0, *[0.0] * 8]
    st = sc.start
    return [*st.s, float(st.direction), *st.heading, *st.lateral, *st.speed, *st.yaw_rate]


def disturb_row(d: DisturbanceSettings) -> list[float]:
    row: list[float] = []
    for name in dict.fromkeys(DISTURB):
        v = getattr(d, name)
        row += list(v) if isinstance(v, tuple) else [v]
    return row


def disturbances(t: Track, env: EnvSettings) -> DisturbanceSettings:
    """`BatchedEnv.disturbances` on track `t`."""
    sc = t.scenario
    return (
        env.disturbances.replace(**sc.disturbances) if sc and sc.disturbances else env.disturbances
    )


def stack_tracks(tracks: list[Track], env: EnvSettings) -> Tracks:
    """The tracks as one `Tracks`."""
    if any(not t.closed for t in tracks):
        raise SettingsError("the JAX env drives closed tracks only")
    points = max(len(t.centerline) for t in tracks)
    found = [patches(t, env.surface) for t in tracks]
    k = max(1, *(len(p) for p in found))

    def pad(a: np.ndarray, shape: tuple[int, ...], value: float = 0.0) -> np.ndarray:
        out = np.full(shape, value)
        out[tuple(slice(0, n) for n in a.shape)] = a
        return out

    no_patch = np.array([0.0, 0.0, 1.0, 1.0])
    cells = np.cumsum([0] + [t.sdf.size for t in tracks])
    if cells[-1] >= 2**31:
        raise SettingsError("the tracks' maps are too big to stack: use a coarser resolution")
    faults = [disturbances(t, env) for t in tracks]
    laid = [gates.layout(t, env.gates, env.agent_hz) for t in tracks]
    g = max(len(x) for x in laid)
    posts = env.gates.posts
    return Tracks(
        sdf=jnp.asarray(np.concatenate([t.sdf.ravel().astype(np.float32) for t in tracks])),
        offset=jnp.asarray(cells[:-1], jnp.int32),
        size=jnp.asarray([t.sdf.shape for t in tracks], jnp.int32),
        res=jnp.asarray([t.resolution for t in tracks]),
        origin=jnp.asarray(np.stack([t.origin for t in tracks])),
        line=jnp.asarray(np.stack([pad(t.centerline, (points, 2)) for t in tracks])),
        cum=jnp.asarray(np.stack([pad(t._s, (points + 1,)) for t in tracks])),
        points=jnp.asarray([len(t.centerline) for t in tracks]),
        width=jnp.asarray(np.stack([pad(t.width, (points,), 1.0) for t in tracks])),
        heading=jnp.asarray(np.stack([pad(t.headings, (points,)) for t in tracks])),
        length=jnp.asarray([t.length for t in tracks]),
        patches=jnp.asarray(
            np.stack([np.vstack([p, np.tile(no_patch, (k - len(p), 1))]) for p in found])
        ),
        start=jnp.asarray([start_row(t, env) for t in tracks]),
        stall=jnp.asarray(
            [
                env.stall_seconds
                if t.scenario is None or t.scenario.stall_seconds is None
                else t.scenario.stall_seconds
                for t in tracks
            ]
        ),
        disturb=jnp.asarray([disturb_row(d) for d in faults]),
        onset=jnp.asarray([onset_steps(env, d) for d in faults], jnp.int32),
        gate_s=jnp.asarray(np.stack([pad(x.s, (g,), np.inf) for x in laid])),
        gate_posts=jnp.asarray(np.stack([pad(x.posts, (g, posts, 3)) for x in laid])),
        gate_period=jnp.asarray(np.stack([pad(x.period, (g,), 1.0) for x in laid])),
        gate_open=jnp.asarray(np.stack([pad(x.open_share, (g,), 1.0) for x in laid])),
    )


def sdf_at(tr: Tracks, t: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
    """`field.sdf_at` for points (...) on tracks `t` (broadcast with them)."""
    rows, cols, res = tr.size[t, 0], tr.size[t, 1], tr.res[t]
    cx = (x - tr.origin[t, 0]) / res - 0.5
    cy = (y - tr.origin[t, 1]) / res - 0.5
    off = (cx < 0) | (cy < 0) | (cx > cols - 1) | (cy > rows - 1)
    x0 = jnp.clip(jnp.floor(cx).astype(jnp.int32), 0, cols - 2)
    y0 = jnp.clip(jnp.floor(cy).astype(jnp.int32), 0, rows - 2)
    fx, fy = cx - x0, cy - y0
    d, at = tr.sdf, tr.offset[t] + y0 * cols + x0
    value = (
        d[at] * (1 - fx) * (1 - fy)
        + d[at + 1] * fx * (1 - fy)
        + d[at + cols] * (1 - fx) * fy
        + d[at + cols + 1] * fx * fy
    )
    return jnp.where(off, -res, value)


def project(
    tr: Tracks, t: jax.Array, x: jax.Array, y: jax.Array, hint: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`Track.project_many` on closed tracks: (segment, s, lateral), searching the segments
    around `hint`."""
    m = tr.points[t][:, None]
    i = jnp.mod(hint[:, None] + jnp.arange(-WINDOW, WINDOW + 1), m)
    j = jnp.mod(i + 1, m)
    tt = t[:, None]
    a, b = tr.line[tt, i], tr.line[tt, j] - tr.line[tt, i]
    qx, qy = x[:, None] - a[..., 0], y[:, None] - a[..., 1]
    len_sq = jnp.maximum(b[..., 0] ** 2 + b[..., 1] ** 2, 1e-12)
    u = jnp.clip((qx * b[..., 0] + qy * b[..., 1]) / len_sq, 0.0, 1.0)
    dx, dy = qx - b[..., 0] * u, qy - b[..., 1] * u
    d = jnp.sqrt(dx * dx + dy * dy)
    k = jnp.argmin(d, axis=1)[:, None]
    take = lambda v: jnp.take_along_axis(v, k, axis=1)[:, 0]  # noqa: E731
    seg = take(i)
    s = tr.cum[t, seg] + take(u) * jnp.sqrt(take(len_sq))
    cross = b[..., 0] * qy - b[..., 1] * qx
    lateral = jnp.where(take(cross) >= 0, take(d), -take(d))
    return seg, s, lateral


def pose_at(
    tr: Tracks, t: jax.Array, s: jax.Array, direction: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`Track.pose_at` per car: x, y, yaw and the segment it lies on."""
    m = tr.points[t]
    s = jnp.mod(s, tr.length[t])
    i = jax.vmap(lambda c, v: jnp.searchsorted(c, v, side="right"))(tr.cum[t], s) - 1
    i = jnp.clip(i, 0, m - 1)
    seg_len = tr.cum[t, i + 1] - tr.cum[t, i]
    u = jnp.where(seg_len > 0, (s - tr.cum[t, i]) / seg_len, 0.0)
    a, b = tr.line[t, i], tr.line[t, jnp.mod(i + 1, m)]
    p = a + (b - a) * u[:, None]
    yaw = jnp.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]) + jnp.where(direction < 0, math.pi, 0)
    return p[:, 0], p[:, 1], wrap(yaw), i


def wrap(a: jax.Array) -> jax.Array:
    return jnp.mod(a + math.pi, 2 * math.pi) - math.pi
