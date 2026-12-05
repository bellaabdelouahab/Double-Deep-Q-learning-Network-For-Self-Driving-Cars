"""Gates across the road that open and close on a cycle: a level crossing, a barrier.

A closed gate is a row of posts from wall to wall that the LiDAR sees and the car crashes
into; an open one isn't there. Each gate has its own period and share of it open, fixed for
the track, and starts every episode at a random point of its cycle, so arrival times can't
be learnt by heart. With `signal`, the car also reads the next gate ahead like a traffic
light with a countdown: how far, whether it is open, how long until that changes.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track

SIGNAL = 3  # inputs: distance ahead, open, time to change
SIGNAL_RANGE = 10.0  # metres; a gate further than this reads as far
FAR = 1e4  # where an open gate's posts go
START_CLEAR = 1.5  # metres: a gate this close to where a car starts begins its cycle open


@dataclass(frozen=True)
class GateSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    per_10m: float = 0.0  # gates per 10 m of track; 0 = none
    period: tuple[float, float] = (4.0, 8.0)  # seconds of one open-and-closed cycle
    open_share: tuple[float, float] = (0.4, 0.6)  # of the cycle
    posts: int = 6  # across the road
    signal: bool = True  # the next gate's state in the observation

    def validate(self) -> None:
        if self.per_10m < 0:
            raise SettingsError("gates: per_10m can't be negative")
        if not 0 < self.period[0] <= self.period[1]:
            raise SettingsError("gates: period must be 0 < low <= high")
        if not 0 < self.open_share[0] <= self.open_share[1] < 1:
            raise SettingsError("gates: open_share must be 0 < low <= high < 1")
        if self.posts < 2:
            raise SettingsError("gates: at least two posts")


@dataclass(frozen=True)
class Gates:
    """A track's gates: G of them."""

    s: Array  # (G,) arc length
    posts: Array  # (G, posts, 3) x, y, radius
    period: Array  # (G,) agent steps
    open_share: Array  # (G,)

    def __len__(self) -> int:
        return len(self.s)


def layout(track: Track, s: GateSettings, agent_hz: float) -> Gates:
    """The same track always gets the same gates, spread evenly with some jitter."""
    g = round(s.per_10m * track.length / 10)
    if g == 0:
        return Gates(np.zeros(0), np.zeros((0, s.posts, 3)), np.ones(0), np.ones(0))
    rng = np.random.default_rng(zlib.crc32(("gates" + track.spec.id).encode()))
    spacing = track.length / g
    at = (np.arange(g) + 0.5 + rng.uniform(-0.25, 0.25, g)) * spacing
    posts = np.zeros((g, s.posts, 3))
    for i, a in enumerate(at):
        pose = track.pose_at(float(a))
        half = float(np.interp(a, track._s[: len(track.width)], track.width)) / 2 + 0.1
        side = np.linspace(-half, half, s.posts)
        posts[i, :, 0] = pose.x - math.sin(pose.yaw) * side
        posts[i, :, 1] = pose.y + math.cos(pose.yaw) * side
        posts[i, :, 2] = 0.6 * 2 * half / (s.posts - 1)  # touching: no gap a car fits through
    period = rng.uniform(*s.period, g) * agent_hz
    return Gates(at, posts, period, rng.uniform(*s.open_share, g))


def is_open(gates: Gates, phase: Array, clock: Array) -> Array:
    """(..., G) whether each gate is open at `clock` agent steps, cycles started at `phase`."""
    return np.mod(clock[..., None] / gates.period + phase, 1.0) < gates.open_share


def closed_posts(gates: Gates, open_: Array) -> Array:
    """(k, 3) the posts of the gates that are closed (`open_` (G,))."""
    return gates.posts[~open_].reshape(-1, 3)


def signal(
    gates: Gates, phase: Array, clock: float, s: Array, direction: Array, length: float
) -> Array:
    """(cars, SIGNAL) for the next gate ahead of each car: distance / SIGNAL_RANGE (1 none
    near), 1 open / 0 closed, seconds-to-change as a share of its period."""
    n = len(s)
    if len(gates) == 0:
        return np.tile([1.0, 1.0, 0.0], (n, 1))
    ahead = np.mod((gates.s[None] - s[:, None]) * direction[:, None], length)  # (n, G)
    g = ahead.argmin(axis=1)
    dist = ahead[np.arange(n), g]
    cycle = np.mod(clock / gates.period + phase, 1.0)  # (G,)
    share = gates.open_share
    open_ = cycle < share
    left = np.where(open_, share - cycle, 1 - cycle)  # of a period, until it changes
    near = dist < SIGNAL_RANGE
    return np.column_stack(
        [
            np.minimum(dist / SIGNAL_RANGE, 1.0),
            np.where(near, open_[g], 1.0),
            np.where(near, left[g], 0.0),
        ]
    )
