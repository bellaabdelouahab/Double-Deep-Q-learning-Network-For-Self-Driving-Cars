"""Random closed tracks for training, so the agent learns to drive instead of memorising one map.

Shape: scatter points, take their convex hull, then split every edge and push the midpoint in
or out a random amount, a few times over. Pushing in makes the dents, hairpins and chicanes
that a plain hull or circle never has. The outline is then blurred along its length to round
off sharp corners (a spline through the points would keep them sharp), and checked like a
drawn track.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

from sdc import geometry as geo
from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track, TrackSpec, find_problems


@dataclass(frozen=True)
class TrackGenSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    size: float = 14.0  # points are scattered in a square of this half-width, metres
    points: tuple[int, int] = (10, 20)
    detail_passes: int = 2  # rounds of splitting edges
    complexity: float = 0.45  # how far midpoints move, as a fraction of the edge length
    smoothing: float = 3.0  # blur along the outline, metres; bigger = rounder corners
    min_radius: float = 2.0  # tightest bend allowed; the built-in car can turn in about 1.25 m
    width: tuple[float, float] = (1.4, 2.4)
    width_waves: int = 3  # how many times the width narrows and widens per lap
    spacing: float = 0.25
    resolution: float = 0.05
    max_attempts: int = 200

    def validate(self) -> None:
        lo, hi = self.points
        if not 4 <= lo <= hi:
            raise SettingsError("points must be (min, max) with min >= 4")
        if not 0 <= self.complexity < 1:
            raise SettingsError("complexity must be in [0, 1)")
        if not 0 < self.width[0] <= self.width[1]:
            raise SettingsError("width must be (min, max) with 0 < min <= max")
        if self.min_radius < 0:
            raise SettingsError("min_radius can't be negative")


def generate(
    rng: np.random.Generator, settings: TrackGenSettings | None = None, track_id: str = "generated"
) -> TrackSpec:
    """A random valid closed track. Raises RuntimeError if none is found within max_attempts."""
    cfg = settings or TrackGenSettings()
    for _ in range(cfg.max_attempts):
        line = _smooth(_control_polygon(rng, cfg), cfg)
        if np.abs(geo.curvature(line, closed=True)).max() * cfg.min_radius > 1:
            continue

        frac = geo.cumulative_length(line, closed=True)[:-1] / geo.total_length(line, True)
        lo, hi = cfg.width
        wave = np.sin(2 * np.pi * cfg.width_waves * frac + rng.uniform(0, 2 * np.pi))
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


def _control_polygon(rng: np.random.Generator, cfg: TrackGenSettings) -> Array:
    n = int(rng.integers(cfg.points[0], cfg.points[1] + 1))
    scatter = rng.uniform(-cfg.size, cfg.size, size=(n, 2))
    poly = scatter[ConvexHull(scatter).vertices]  # counter-clockwise

    for _ in range(cfg.detail_passes):
        nxt = np.roll(poly, -1, axis=0)
        edge = nxt - poly
        length = np.linalg.norm(edge, axis=1, keepdims=True)
        inward = np.column_stack([-edge[:, 1], edge[:, 0]]) / length  # left of a ccw loop
        push = rng.uniform(-1, 1, size=(len(poly), 1)) * cfg.complexity * length
        mids = (poly + nxt) / 2 + inward * push
        poly = np.column_stack([poly, mids]).reshape(-1, 2)
    return poly


def _smooth(poly: Array, cfg: TrackGenSettings) -> Array:
    line = geo.resample(poly, cfg.spacing, closed=True)
    sigma = cfg.smoothing / cfg.spacing
    line = gaussian_filter1d(line, sigma, axis=0, mode="wrap")
    # blurring shrinks the loop a little and bunches points up; space them out again
    return geo.resample(line, cfg.spacing, closed=True)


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
        self.weights: np.ndarray | None = None  # chance of each track; None: all alike

    def __len__(self) -> int:
        return len(self.tracks)

    def sample(self, rng: np.random.Generator) -> Track:
        if self.weights is not None:
            return self.tracks[int(rng.choice(len(self.tracks), p=self.weights))]
        return self.tracks[int(rng.integers(len(self.tracks)))]


def mix_weights(own: int, extra: int, share: float) -> np.ndarray:
    """Chances for `own` tracks followed by `extra` ones drawn `share` of the time; a group
    that is empty leaves everything to the other."""
    if extra == 0 or own == 0:
        return np.full(own + extra, 1.0 / (own + extra))
    return np.concatenate([np.full(own, (1 - share) / own), np.full(extra, share / extra)])
