"""Things on the track that aren't walls: a box, a cone, a person standing still. They're
carved into the track's map, so the LiDAR sees them and hitting one is a crash, but they
aren't part of the track's shape, so a driver can't learn where they are, only how to
handle them."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track, signed_distance


@dataclass(frozen=True)
class ObstacleSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    per_10m: float = 0.0  # obstacles per 10 m of track; 0 = none
    radius: tuple[float, float] = (0.15, 0.35)  # metres
    every_seconds: float = 10.0  # a new layout this often, so none is learnt by heart
    clear: float = 4.0  # metres kept free around every car when a layout is drawn

    def validate(self) -> None:
        if self.per_10m < 0 or self.every_seconds <= 0 or self.clear < 0:
            raise SettingsError("obstacles: per_10m and clear >= 0, every_seconds > 0")
        if not 0 < self.radius[0] <= self.radius[1]:
            raise SettingsError("obstacles radius must be 0 < low <= high")


def with_obstacles(
    track: Track,
    count: int,
    radius: tuple[float, float],
    rng: np.random.Generator,
    avoid: Array | None = None,
    clear: float = 4.0,
) -> Track:
    """A copy of `track` with `count` round obstacles, each pushed to one side so a car can
    pass on the other, none within `clear` metres of the `avoid` points (k, 2)."""
    out = copy.copy(track)
    free = track.free.copy()
    rows, cols = np.indices(free.shape)
    cx = track.origin[0] + (cols + 0.5) * track.resolution
    cy = track.origin[1] + (rows + 0.5) * track.resolution
    avoid = np.zeros((0, 2)) if avoid is None else np.asarray(avoid).reshape(-1, 2)
    placed = tries = 0
    while placed < count and tries < 20 * count:
        tries += 1
        s = float(rng.uniform(0, track.length))
        pose = track.pose_at(s)
        half = float(np.interp(s, track._s[: len(track.width)], track.width)) / 2
        side = float(rng.choice([-1.0, 1.0])) * half * 0.4  # the gap is on the other side
        x = pose.x - math.sin(pose.yaw) * side
        y = pose.y + math.cos(pose.yaw) * side
        if len(avoid) and np.hypot(avoid[:, 0] - x, avoid[:, 1] - y).min() < clear:
            continue
        free &= np.hypot(cx - x, cy - y) > rng.uniform(*radius)
        placed += 1
    out.free = free
    out.sdf = signed_distance(free, track.resolution)
    return out
