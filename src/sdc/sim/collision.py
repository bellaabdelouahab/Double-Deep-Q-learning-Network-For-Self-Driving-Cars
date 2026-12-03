"""Collision between car outlines and track walls, using the track's distance field."""

from __future__ import annotations

import numpy as np

from sdc import geometry as geo
from sdc.geometry import Array
from sdc.sim.field import min_distance
from sdc.sim.physics import CarState
from sdc.sim.track import Track

NO_DISCS = np.zeros((0, 3))  # no obstacles


def outline_samples(footprint: Array, spacing: float) -> Array:
    """Points along the outline's edges, at most `spacing` apart, in the car frame."""
    starts, ends = geo.segments(footprint, closed=True)
    pieces = []
    for a, b in zip(starts, ends, strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        t = np.arange(n)[:, None] / n
        pieces.append(a + (b - a) * t)
    return np.vstack(pieces)


def outline_world(samples: Array, state: CarState) -> Array:
    """Sample points for every car in world coordinates, shape (cars, samples, 2)."""
    c, s = np.cos(state.yaw)[:, None], np.sin(state.yaw)[:, None]
    x = state.x[:, None] + c * samples[:, 0] - s * samples[:, 1]
    y = state.y[:, None] + s * samples[:, 0] + c * samples[:, 1]
    return np.stack([x, y], axis=-1)


def clearance(track: Track, samples: Array, state: CarState, discs: Array = NO_DISCS) -> Array:
    """Distance from each car's outline to the nearest wall, negative when overlapping.

    Exact near walls; far from them it's a lower bound, which is all a crash check needs.
    `discs` (k, 3) are obstacles: x, y, radius.
    """
    ox, oy = track.origin
    radius = float(np.max(np.linalg.norm(samples, axis=1)))
    return min_distance(
        track.sdf, ox, oy, track.resolution, samples, state.x, state.y, state.yaw, radius, discs
    )


def crashed(
    track: Track, samples: Array, state: CarState, margin: float = 0.0, discs: Array = NO_DISCS
) -> np.ndarray:
    """True for every car whose outline touches a wall or obstacle (closer than `margin`)."""
    return np.asarray(clearance(track, samples, state, discs) <= margin)
