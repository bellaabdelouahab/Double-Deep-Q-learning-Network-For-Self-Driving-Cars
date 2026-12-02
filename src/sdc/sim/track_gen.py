"""Random closed tracks for training, so the agent learns to drive instead of memorising one map."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc import geometry as geo
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track, TrackSpec, find_problems


@dataclass(frozen=True)
class TrackGenSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    radius: float = 12.0  # rough size of the loop, metres
    radius_jitter: float = 0.35  # how far control points stray from the circle, as a fraction
    control_points: tuple[int, int] = (8, 14)
    width: tuple[float, float] = (1.4, 2.4)
    width_waves: int = 3  # how many times the width narrows and widens per lap
    spacing: float = 0.25
    resolution: float = 0.05
    max_attempts: int = 100

    def validate(self) -> None:
        if not 0 <= self.radius_jitter < 1:
            raise SettingsError("radius_jitter must be in [0, 1)")
        lo, hi = self.control_points
        if not 4 <= lo <= hi:
            raise SettingsError("control_points must be at least 4, as (min, max)")
        if not 0 < self.width[0] <= self.width[1]:
            raise SettingsError("width must be (min, max) with 0 < min <= max")


def generate(
    rng: np.random.Generator, settings: TrackGenSettings | None = None, track_id: str = "generated"
) -> TrackSpec:
    """A random valid closed track. Raises RuntimeError if none is found within max_attempts."""
    cfg = settings or TrackGenSettings()
    for _ in range(cfg.max_attempts):
        n = int(rng.integers(cfg.control_points[0], cfg.control_points[1] + 1))
        step = 2 * math.pi / n
        angles = np.arange(n) * step + rng.uniform(-0.3, 0.3, n) * step
        radii = cfg.radius * (1 + rng.uniform(-cfg.radius_jitter, cfg.radius_jitter, n))
        control = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        line = geo.resample(geo.catmull_rom(control, 16, closed=True), cfg.spacing, closed=True)

        frac = geo.cumulative_length(line, closed=True)[:-1] / geo.total_length(line, True)
        lo, hi = cfg.width
        wave = np.sin(2 * math.pi * cfg.width_waves * frac + rng.uniform(0, 2 * math.pi))
        widths = (lo + hi) / 2 + (hi - lo) / 2 * wave

        if find_problems(line, widths, closed=True):
            continue
        return TrackSpec(
            id=track_id,
            centerline=[(float(x), float(y)) for x, y in line],
            width=[float(w) for w in widths],
            closed=True,
            resolution=cfg.resolution,
        )
    raise RuntimeError(f"no valid track after {cfg.max_attempts} attempts; loosen the settings")


class TrackPool:
    """Tracks built once and reused, so training never rebuilds a map per episode."""

    def __init__(
        self,
        size: int,
        seed: int,
        settings: TrackGenSettings | None = None,
        extra: Iterable[Track] = (),
    ) -> None:
        rng = np.random.default_rng(seed)
        self.tracks = [
            Track(generate(rng, settings, f"gen-{seed}-{i}")) for i in range(size)
        ] + list(extra)
        if not self.tracks:
            raise ValueError("track pool is empty")

    def __len__(self) -> int:
        return len(self.tracks)

    def sample(self, rng: np.random.Generator) -> Track:
        return self.tracks[int(rng.integers(len(self.tracks)))]
