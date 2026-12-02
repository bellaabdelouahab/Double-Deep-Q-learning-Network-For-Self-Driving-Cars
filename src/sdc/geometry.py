"""2D geometry helpers.

Units are metres and radians, x forward, y left, angles counter-clockwise (ROS REP 103).
Polylines are (N, 2) arrays. A closed polyline doesn't repeat its first point at the end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
EPS = 1e-12


def as_points(points: npt.ArrayLike) -> Array:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected (N, 2) points, got shape {arr.shape}")
    return arr


def cross2(a: npt.ArrayLike, b: npt.ArrayLike) -> Array:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def wrap_angle(angle: npt.ArrayLike) -> Array:
    """Wrap to (-pi, pi]."""
    wrapped = np.mod(np.asarray(angle, dtype=np.float64) + math.pi, 2 * math.pi) - math.pi
    return np.where(wrapped == -math.pi, math.pi, wrapped)


def rotation_matrix(angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def to_world(points: npt.ArrayLike, x: float, y: float, yaw: float) -> Array:
    """Body-frame points of a pose (x, y, yaw) to world frame."""
    return np.asarray(points, dtype=np.float64) @ rotation_matrix(yaw).T + (x, y)


def to_local(points: npt.ArrayLike, x: float, y: float, yaw: float) -> Array:
    """World points to the body frame of a pose (x, y, yaw)."""
    return (np.asarray(points, dtype=np.float64) - (x, y)) @ rotation_matrix(yaw)


# --- segments ---------------------------------------------------------------


def segment_intersection(
    p1: npt.ArrayLike, p2: npt.ArrayLike, q1: npt.ArrayLike, q2: npt.ArrayLike
) -> tuple[float, float] | None:
    """Return (t, u) where p1 + t(p2-p1) == q1 + u(q2-q1), or None if they don't cross.

    Parallel and collinear segments count as not crossing.
    """
    p1, p2, q1, q2 = (np.asarray(v, dtype=np.float64) for v in (p1, p2, q1, q2))
    r, s = p2 - p1, q2 - q1
    denom = float(cross2(r, s))
    if abs(denom) < EPS:
        return None
    d = q1 - p1
    t = float(cross2(d, s)) / denom
    u = float(cross2(d, r)) / denom
    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        return min(max(t, 0.0), 1.0), min(max(u, 0.0), 1.0)
    return None


def point_segment_distance(p: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    p, a, b = (np.asarray(v, dtype=np.float64) for v in (p, a, b))
    ab = b - a
    len_sq = float(ab @ ab)
    t = 0.0 if len_sq < EPS else min(max(float((p - a) @ ab) / len_sq, 0.0), 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


# --- polylines ----------------------------------------------------------------


def segments(points: npt.ArrayLike, closed: bool) -> tuple[Array, Array]:
    """Start and end point of every segment."""
    p = as_points(points)
    if closed:
        return p, np.roll(p, -1, axis=0)
    return p[:-1], p[1:]


def segment_lengths(points: npt.ArrayLike, closed: bool) -> Array:
    starts, ends = segments(points, closed)
    return np.linalg.norm(ends - starts, axis=1)


def cumulative_length(points: npt.ArrayLike, closed: bool) -> Array:
    """Arc length at each vertex. Closed polylines get one extra entry: the loop length."""
    return np.concatenate([[0.0], np.cumsum(segment_lengths(points, closed))])


def total_length(points: npt.ArrayLike, closed: bool) -> float:
    return float(segment_lengths(points, closed).sum())


def remove_duplicates(points: npt.ArrayLike, closed: bool, tol: float = 1e-9) -> Array:
    p = as_points(points)
    if len(p) == 0:
        return p
    keep = np.ones(len(p), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) > tol
    p = p[keep]
    if closed and len(p) > 1 and np.linalg.norm(p[-1] - p[0]) <= tol:
        p = p[:-1]
    return p


def resample(points: npt.ArrayLike, spacing: float, closed: bool) -> Array:
    """Evenly spaced points about `spacing` apart. Open polylines keep their end points."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    p = remove_duplicates(points, closed)
    if len(p) < 2:
        raise ValueError("need at least two distinct points")

    cum = cumulative_length(p, closed)
    length = cum[-1]
    if closed:
        p = np.vstack([p, p[:1]])
        s = np.linspace(0, length, max(3, round(length / spacing)), endpoint=False)
    else:
        s = np.linspace(0, length, max(1, round(length / spacing)) + 1)
    return np.column_stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])])


def catmull_rom(
    points: npt.ArrayLike, samples_per_segment: int, closed: bool, alpha: float = 0.5
) -> Array:
    """Smooth curve through all points. alpha=0.5 is centripetal (no cusps or self-loops)."""
    if samples_per_segment < 1:
        raise ValueError("samples_per_segment must be at least 1")
    p = remove_duplicates(points, closed)
    if len(p) < 2:
        raise ValueError("need at least two distinct points")

    if closed:
        ctrl = np.vstack([p[-1:], p, p[:2]])
        n_segments = len(p)
    else:
        # mirror the end points so the curve leaves/arrives along the end segments
        ctrl = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        n_segments = len(p) - 1

    u = np.arange(samples_per_segment) / samples_per_segment
    curve = [_catmull_rom_segment(ctrl[i : i + 4], u, alpha) for i in range(n_segments)]
    if not closed:
        curve.append(p[-1:])
    return np.vstack(curve)


def _catmull_rom_segment(ctrl: Array, u: Array, alpha: float) -> Array:
    # Barry-Goldman pyramid for the piece between ctrl[1] and ctrl[2]
    p0, p1, p2, p3 = ctrl
    t0 = 0.0
    t1 = t0 + max(float(np.linalg.norm(p1 - p0)) ** alpha, EPS)
    t2 = t1 + max(float(np.linalg.norm(p2 - p1)) ** alpha, EPS)
    t3 = t2 + max(float(np.linalg.norm(p3 - p2)) ** alpha, EPS)
    t = (t1 + u * (t2 - t1))[:, None]

    a1 = ((t1 - t) * p0 + (t - t0) * p1) / (t1 - t0)
    a2 = ((t2 - t) * p1 + (t - t1) * p2) / (t2 - t1)
    a3 = ((t3 - t) * p2 + (t - t2) * p3) / (t3 - t2)
    b1 = ((t2 - t) * a1 + (t - t0) * a2) / (t2 - t0)
    b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1)
    return ((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1)


def tangents(points: npt.ArrayLike, closed: bool) -> Array:
    """Unit direction of travel at each point."""
    p = as_points(points)
    if len(p) < 2:
        raise ValueError("need at least two points")
    if closed:
        d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    else:
        d = np.empty_like(p)
        d[1:-1] = p[2:] - p[:-2]
        d[0] = p[1] - p[0]
        d[-1] = p[-1] - p[-2]
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), EPS)


def normals(points: npt.ArrayLike, closed: bool) -> Array:
    """Unit normals pointing left of the direction of travel."""
    t = tangents(points, closed)
    return np.column_stack([-t[:, 1], t[:, 0]])


def offset(points: npt.ArrayLike, distance: npt.ArrayLike, closed: bool) -> Array:
    """Move each point sideways along its normal, positive to the left.

    Doesn't fix the loops you get where a bend is tighter than the offset, so check
    curvature first.
    """
    p = as_points(points)
    d = np.broadcast_to(np.asarray(distance, dtype=np.float64), (len(p),))
    return p + normals(p, closed) * d[:, None]


def curvature(points: npt.ArrayLike, closed: bool) -> Array:
    """Signed curvature (1/radius) at each point, positive when turning left.

    Uses the circle through each point and its two neighbours. On open polylines the end
    points copy their neighbour.
    """
    p = as_points(points)
    if len(p) < 3:
        return np.zeros(len(p))
    prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    a, b, c = p - prev, nxt - p, nxt - prev
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1)
    k = np.where(denom > EPS, 2 * cross2(a, b) / np.maximum(denom, EPS), 0.0)
    if not closed:
        k[0], k[-1] = k[1], k[-2]
    return k


# --- projection ---------------------------------------------------------------


@dataclass(frozen=True)
class Projection:
    segment: int  # segment index (from vertex `segment` to the next)
    t: float  # position along that segment, 0..1
    s: float  # arc length from the first vertex
    lateral: float  # signed distance, positive = point is on the left
    point: Array  # closest point on the polyline

    @property
    def distance(self) -> float:
        return abs(self.lateral)


def project_to_polyline(
    point: npt.ArrayLike,
    points: npt.ArrayLike,
    closed: bool,
    hint: int | None = None,
    window: int | None = None,
) -> Projection:
    """Closest point on the polyline.

    Pass `hint` (the last segment) and `window` to only search nearby segments. Without it,
    a hairpin's two straights are close enough that the projection can jump across.
    """
    q = np.asarray(point, dtype=np.float64)
    starts, ends = segments(points, closed)
    m = len(starts)
    if m == 0:
        raise ValueError("need at least two points")

    if hint is None or window is None:
        idx = np.arange(m)
    elif closed:
        idx = np.unique(np.arange(hint - window, hint + window + 1) % m)
    else:
        idx = np.arange(max(0, hint - window), min(m, hint + window + 1))

    a, ab = starts[idx], ends[idx] - starts[idx]
    len_sq = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.maximum(len_sq, EPS), 0, 1)
    feet = a + ab * t[:, None]
    dist = np.linalg.norm(q - feet, axis=1)
    i = int(np.argmin(dist))

    segment = int(idx[i])
    side = 1.0 if cross2(ab[i], q - a[i]) >= 0 else -1.0
    s = cumulative_length(points, closed)[segment] + t[i] * math.sqrt(len_sq[i])
    return Projection(
        segment=segment,
        t=float(t[i]),
        s=float(s),
        lateral=side * float(dist[i]),
        point=feet[i].copy(),
    )


# --- polygons ---------------------------------------------------------------


def polygon_area(points: npt.ArrayLike) -> float:
    """Signed area, positive for counter-clockwise points."""
    p = as_points(points)
    return 0.5 * float(cross2(p, np.roll(p, -1, axis=0)).sum())
