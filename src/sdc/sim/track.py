"""Tracks: a centre line with a width, turned into a map the car can drive on.

The centre line is the source of truth. From it we build the walls, a filled occupancy grid
(everything outside the corridor is wall, like a real robot map) and a signed distance field
used for collisions and the LiDAR.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import draw

from sdc import geometry as geo
from sdc.geometry import Array
from sdc.settings import Settings, SettingsError

if TYPE_CHECKING:
    from sdc.sim.scenarios import Scenario

MIN_WIDTH = 0.2
OVERLAP_MARGIN = 0.1  # minimum gap between walls of different parts of the track, metres
GRID_BORDER = 1.0  # extra wall around the track's bounding box, metres


@dataclass(frozen=True)
class TrackSpec(Settings):
    """What's saved in a .track.json file."""

    SCHEMA: ClassVar[int] = 1

    id: str
    centerline: list[tuple[float, float]]
    width: list[float]
    closed: bool = True
    resolution: float = 0.05
    start_index: int = 0
    start_direction: Literal[1, -1] = 1

    def validate(self) -> None:
        n = len(self.centerline)
        if n < (3 if self.closed else 2):
            raise SettingsError(f"track '{self.id}': not enough centre line points")
        if len(self.width) != n:
            raise SettingsError(f"track '{self.id}': need one width per centre line point")
        if min(self.width) < MIN_WIDTH:
            raise SettingsError(f"track '{self.id}': width below {MIN_WIDTH} m")
        if not 0 <= self.start_index < n:
            raise SettingsError(f"track '{self.id}': start_index out of range")
        if self.resolution <= 0:
            raise SettingsError(f"track '{self.id}': resolution must be positive")

    def content_hash(self) -> str:
        """Short hash of the track's shape, stored with episodes so replays find the right track."""
        data = self.to_dict()
        data.pop("id")
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


# --- validation -----------------------------------------------------------------


@dataclass(frozen=True)
class TrackProblem:
    index: int
    kind: Literal["knot", "overlap"]
    other: int | None = None  # for overlaps: the point it runs into


def find_problems(
    centerline: Array,
    widths: Array,
    closed: bool,
    margin: float = OVERLAP_MARGIN,
    start: int = 0,
) -> list[TrackProblem]:
    """Places where the walls would fold (knot) or run into another part of the track (overlap).

    Works on the final, smoothed centre line. Points should be roughly evenly spaced.
    With `start`, only problems involving points from there on are looked for: the editor
    checks just the end it is drawing.
    """
    p = geo.as_points(centerline)
    w = np.asarray(widths, dtype=np.float64)
    problems: list[TrackProblem] = []

    # knot: inner wall folds when the bend radius is smaller than half the width
    radius = 1.0 / np.maximum(np.abs(geo.curvature(p, closed)), 1e-9)
    for i in np.flatnonzero(radius[start:] < w[start:] / 2):
        problems.append(TrackProblem(int(i) + start, "knot"))

    # overlap: two points close in space but far apart along the track
    cum = geo.cumulative_length(p, closed)
    length = cum[-1]
    s = cum[: len(p)]
    tree = cKDTree(p)
    reach = float(np.max(w)) + margin
    if start:
        near = tree.query_ball_point(p[start:], r=reach)
        pairs = sorted({(min(i, j), max(i, j)) for i, js in enumerate(near, start) for j in js})
    else:
        pairs = sorted(tree.query_pairs(r=reach))
    for i, j in pairs:
        clearance = (w[i] + w[j]) / 2 + margin
        if np.linalg.norm(p[i] - p[j]) >= clearance:
            continue
        along = abs(s[j] - s[i])
        if closed:
            along = min(along, length - along)
        # anything nearer than a half circle of the tightest legal bend is just a neighbour
        if along > clearance * math.pi / 2:
            problems.append(TrackProblem(i, "overlap", j))
    return problems


# --- the track ------------------------------------------------------------------


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


def signed_distance(free: np.ndarray, res: float) -> Array:
    """Metres from every cell to the nearest wall, negative inside walls."""
    inside = ndimage.distance_transform_edt(free)
    outside = ndimage.distance_transform_edt(~free)
    # cell centres sit half a cell from the boundary
    return np.asarray((inside - outside - 0.5 * np.sign(inside - outside)) * res)


@dataclass
class Track:
    spec: TrackSpec
    centerline: Array = field(init=False)
    width: Array = field(init=False)
    left_wall: Array = field(init=False)
    right_wall: Array = field(init=False)
    origin: Array = field(init=False)  # world position of grid cell (0, 0)'s corner
    free: np.ndarray = field(init=False)  # bool grid [row=y, col=x], True = drivable
    sdf: Array = field(init=False)  # metres to the nearest wall, negative inside walls
    headings: Array = field(init=False)  # direction of each centre line segment
    length: float = field(init=False)
    _s: Array = field(init=False, repr=False)
    # a library scenario driven on this track (sim/scenarios): where cars start, its patches,
    # faults and stall time. None: the env's settings alone
    scenario: Scenario | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.centerline = geo.as_points(self.spec.centerline)
        self.width = np.asarray(self.spec.width, dtype=np.float64)
        closed = self.spec.closed
        self.left_wall = geo.offset(self.centerline, self.width / 2, closed)
        self.right_wall = geo.offset(self.centerline, -self.width / 2, closed)
        starts, ends = geo.segments(self.centerline, closed)
        self.headings = np.arctan2(ends[:, 1] - starts[:, 1], ends[:, 0] - starts[:, 0])
        cum = geo.cumulative_length(self.centerline, closed)
        self.length = float(cum[-1])
        self._s = cum
        self._build_grid()

    @classmethod
    def load(cls, path: str) -> Track:
        return cls(TrackSpec.load(path))

    @property
    def closed(self) -> bool:
        return self.spec.closed

    @property
    def resolution(self) -> float:
        return self.spec.resolution

    # --- map ---

    def _build_grid(self) -> None:
        res = self.resolution
        walls = np.vstack([self.left_wall, self.right_wall])
        lo = walls.min(axis=0) - GRID_BORDER
        hi = walls.max(axis=0) + GRID_BORDER
        self.origin = lo
        cols, rows = np.ceil((hi - lo) / res).astype(int)

        shape = (int(rows), int(cols))

        def fill(points: Array) -> np.ndarray:
            # a cell counts as inside when its centre is inside the polygon
            px = (points - lo) / res - 0.5
            return draw.polygon2mask(shape, px[:, ::-1])

        if self.closed:
            # fill the outer loop, then cut the inner one back out
            outer, inner = self.left_wall, self.right_wall
            if abs(geo.polygon_area(outer)) < abs(geo.polygon_area(inner)):
                outer, inner = inner, outer
            self.free = fill(outer) & ~fill(inner)
        else:
            self.free = fill(np.vstack([self.left_wall, self.right_wall[::-1]]))

        self.sdf = signed_distance(self.free, res)

    def world_to_cell(self, points: Array) -> Array:
        """Fractional (col, row) of world points, with cell centres at integer + 0.5."""
        return (np.asarray(points, dtype=np.float64) - self.origin) / self.resolution

    def distance(self, points: Array) -> Array:
        """Signed distance to the nearest wall at world points (bilinear). Off-map is wall."""
        cell = self.world_to_cell(points) - 0.5
        rows, cols = self.sdf.shape
        x = np.clip(cell[..., 0], 0, cols - 1)
        y = np.clip(cell[..., 1], 0, rows - 1)
        x0 = np.minimum(np.floor(x).astype(int), cols - 2)
        y0 = np.minimum(np.floor(y).astype(int), rows - 2)
        fx, fy = x - x0, y - y0
        d = self.sdf
        value = (
            d[y0, x0] * (1 - fx) * (1 - fy)
            + d[y0, x0 + 1] * fx * (1 - fy)
            + d[y0 + 1, x0] * (1 - fx) * fy
            + d[y0 + 1, x0 + 1] * fx * fy
        )
        off_map = (
            (cell[..., 0] < 0)
            | (cell[..., 1] < 0)
            | (cell[..., 0] > cols - 1)
            | (cell[..., 1] > rows - 1)
        )
        return np.where(off_map, -self.resolution, value)

    # --- progress ---

    def project(self, point: Array, hint: int | None = None, window: int = 8) -> geo.Projection:
        """Where a point is along the centre line. Pass the car's last segment as `hint`."""
        return geo.project_to_polyline(
            point, self.centerline, self.closed, hint=hint, window=None if hint is None else window
        )

    def project_many(
        self, x: Array, y: Array, hint: np.ndarray, window: int = 8
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`project` for many cars at once: (segment, s, lateral) arrays."""
        return _project_many(self.centerline, self._s, self.closed, x, y, hint, window)

    def progress_delta(self, s_old: Any, s_new: Any) -> Any:
        """Metres gained along the track, handling the lap wrap on closed tracks."""
        ds = s_new - s_old
        if self.closed:
            ds = (ds + self.length / 2) % self.length - self.length / 2
        return ds

    def pose_at(self, s: float, direction: int = 1) -> Pose:
        """Pose on the centre line at arc length `s`, facing along (1) or against (-1) the track."""
        i, t = self._locate(s)
        x, y = self._lerp(self.centerline, i, t)
        dx, dy = self._lerp(self.centerline, i, 1.0) - self.centerline[i]
        yaw = math.atan2(dy, dx) + (math.pi if direction < 0 else 0.0)
        return Pose(float(x), float(y), float(geo.wrap_angle(yaw)))

    def start_pose(self) -> Pose:
        return self.pose_at(float(self._s[self.spec.start_index]), self.spec.start_direction)

    def gates(self, spacing: float) -> list[tuple[Array, Array]]:
        """Checkpoint lines across the track every `spacing` metres, as (left, right) points."""
        out = []
        for s in np.arange(0.0, self.length, spacing):
            i, t = self._locate(float(s))
            out.append((self._lerp(self.left_wall, i, t), self._lerp(self.right_wall, i, t)))
        return out

    def _locate(self, s: float) -> tuple[int, float]:
        """Segment index and position along it for arc length `s`."""
        if self.closed:
            s %= self.length
        s = min(max(s, 0.0), self.length)
        n_segments = len(self._s) - 1
        i = min(int(np.searchsorted(self._s, s, side="right")) - 1, n_segments - 1)
        seg_len = self._s[i + 1] - self._s[i]
        return i, float((s - self._s[i]) / seg_len) if seg_len > 0 else 0.0

    @staticmethod
    def _lerp(line: Array, i: int, t: float) -> Array:
        j = (i + 1) % len(line)
        return line[i] + (line[j] - line[i]) * t


@njit(cache=True)
def _project_many(
    line: np.ndarray,
    cum: np.ndarray,
    closed: bool,
    x: np.ndarray,
    y: np.ndarray,
    hint: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pts = line.shape[0]
    m = n_pts if closed else n_pts - 1
    seg = np.empty(x.shape[0], dtype=np.int64)
    s = np.empty(x.shape[0])
    lateral = np.empty(x.shape[0])
    for c in range(x.shape[0]):
        best = math.inf
        if hint[c] < 0:
            lo, hi = 0, m - 1
        elif closed:
            lo, hi = hint[c] - window, hint[c] + window
        else:
            lo, hi = max(0, hint[c] - window), min(m - 1, hint[c] + window)
        for k in range(lo, hi + 1):
            i = k % m
            ax, ay = line[i, 0], line[i, 1]
            bx, by = line[(i + 1) % n_pts, 0] - ax, line[(i + 1) % n_pts, 1] - ay
            qx, qy = x[c] - ax, y[c] - ay
            len_sq = max(bx * bx + by * by, 1e-12)
            t = min(max((qx * bx + qy * by) / len_sq, 0.0), 1.0)
            dx, dy = qx - bx * t, qy - by * t
            d = math.sqrt(dx * dx + dy * dy)
            if d < best:
                best = d
                seg[c] = i
                s[c] = cum[i] + t * math.sqrt(len_sq)
                lateral[c] = d if bx * qy - by * qx >= 0 else -d
    return seg, s, lateral
