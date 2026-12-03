"""Patches of the track with less grip: dust, sand, a wet spot. Drivers can't see them coming
either, so they aren't in the observation; the car just finds the rear stepping out."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track


@dataclass(frozen=True)
class SurfaceSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    patches_per_10m: float = 0.0  # how many patches per 10 m of track; 0 = uniform grip
    radius: tuple[float, float] = (0.4, 1.2)  # metres
    grip: tuple[float, float] = (0.5, 0.85)  # factor on the tyres' grip at a patch's centre

    def validate(self) -> None:
        if self.patches_per_10m < 0:
            raise SettingsError("patches_per_10m can't be negative")
        if not 0 < self.radius[0] <= self.radius[1]:
            raise SettingsError("surface radius must be 0 < low <= high")
        if not 0 < self.grip[0] <= self.grip[1] <= 1:
            raise SettingsError("surface grip must be 0 < low <= high <= 1")


def patches(track: Track, s: SurfaceSettings) -> Array:
    """(k, 4) rows of x, y, radius, grip. The same track always gets the same patches: those
    of its scenario, if it has one, and then the ones drawn for these settings."""
    k = round(s.patches_per_10m * track.length / 10)
    rng = np.random.default_rng(zlib.crc32(track.spec.id.encode()))
    rows = []
    for _ in range(k):
        pose = track.pose_at(float(rng.uniform(0, track.length)))
        side = float(rng.uniform(-0.4, 0.4))  # metres off the centre line
        x = pose.x - math.sin(pose.yaw) * side
        y = pose.y + math.cos(pose.yaw) * side
        rows.append((x, y, rng.uniform(*s.radius), rng.uniform(*s.grip)))
    if track.scenario is not None and track.scenario.patches:
        rows = [*track.scenario.patches, *rows]
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def grip_at(found: Array, x: Array, y: Array) -> Array:
    """Grip factor (cars,) where the cars are: full at a patch's centre, fading to 1 at its
    edge; where patches overlap the slipperiest counts."""
    if len(found) == 0:
        return np.ones_like(x)
    d = np.hypot(x[:, None] - found[:, 0], y[:, None] - found[:, 1]) / found[:, 2]
    inside = np.clip(1 - d, 0, 1)  # 1 at the centre, 0 at the edge and beyond
    return np.min(1 - inside * (1 - found[:, 3]), axis=1)
