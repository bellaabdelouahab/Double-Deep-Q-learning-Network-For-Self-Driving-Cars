"""Compiled distance-field lookups shared by collision and the LiDAR.

Same maths as `Track.distance`, but per point inside numba loops.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def sdf_at(sdf: np.ndarray, ox: float, oy: float, res: float, x: float, y: float) -> float:
    rows, cols = sdf.shape
    cx = (x - ox) / res - 0.5
    cy = (y - oy) / res - 0.5
    if cx < 0 or cy < 0 or cx > cols - 1 or cy > rows - 1:
        return -res
    # cx, cy >= 0 here, so int() is floor
    x0 = min(int(cx), cols - 2)
    y0 = min(int(cy), rows - 2)
    fx = cx - x0
    fy = cy - y0
    return (
        sdf[y0, x0] * (1 - fx) * (1 - fy)
        + sdf[y0, x0 + 1] * fx * (1 - fy)
        + sdf[y0 + 1, x0] * (1 - fx) * fy
        + sdf[y0 + 1, x0 + 1] * fx * fy
    )


@njit(cache=True)
def world_at(
    sdf: np.ndarray, ox: float, oy: float, res: float, discs: np.ndarray, x: float, y: float
) -> float:
    """`sdf_at` with obstacles: `discs` rows of x, y, radius, each a wall of its own."""
    d = sdf_at(sdf, ox, oy, res, x, y)
    for k in range(discs.shape[0]):
        e = math.hypot(x - discs[k, 0], y - discs[k, 1]) - discs[k, 2]
        if e < d:
            d = e
    return d


@njit(cache=True)
def min_distance(
    sdf: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    samples: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    radius: float,
    discs: np.ndarray,
) -> np.ndarray:
    """Smallest wall distance over each car's outline samples (car frame).

    Cars more than twice `radius` (the outline's furthest point from the car's origin) from
    any wall get the cheaper lower bound `centre distance - radius` instead.
    """
    n = x.shape[0]
    out = np.empty(n)
    for i in range(n):
        centre = world_at(sdf, ox, oy, res, discs, x[i], y[i])
        if centre > 2 * radius:
            out[i] = centre - radius
            continue
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        best = math.inf
        for k in range(samples.shape[0]):
            px = x[i] + c * samples[k, 0] - s * samples[k, 1]
            py = y[i] + s * samples[k, 0] + c * samples[k, 1]
            d = world_at(sdf, ox, oy, res, discs, px, py)
            if d < best:
                best = d
        out[i] = best
    return out
