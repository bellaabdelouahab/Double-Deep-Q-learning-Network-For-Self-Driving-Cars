"""Collision between car outlines and track walls, using the track's distance field."""

from __future__ import annotations

import numpy as np

from sdc import geometry as geo
from sdc.geometry import Array
from sdc.sim.physics import CarState
from sdc.sim.track import Track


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


def crashed(track: Track, samples: Array, state: CarState, margin: float = 0.0) -> np.ndarray:
    """True for every car whose outline touches a wall (closer than `margin`)."""
    d = track.distance(outline_world(samples, state).reshape(-1, 2))
    return np.asarray((d.reshape(len(state), -1) <= margin).any(axis=1))
