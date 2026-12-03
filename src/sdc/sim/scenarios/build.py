"""Drawing scenario tracks like a driving instructor would: straights and arcs, then closed.

    p = Path(width=2.0)
    p.straight(12).mark("brake").arc(-180, 1.6).mark("apex").straight(8)
    spec, marks = p.close(rng)        # a smooth return leg back to the start
    x, y = marks["apex"].xy           # place a patch, a start, ... at a feature

Arcs turn left for positive angles. Draw only the part that makes the scenario; `close`
drives back to the start along the shortest return of arcs and a straight (a Dubins path),
trying wider or other routes until no walls touch, and resamples. A draw that can't be made
valid raises BuildError; builders retry with `attempt`. Marks remember where a feature is.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from sdc import geometry as geo
from sdc.sim.track import TrackSpec, find_problems

from . import RESOLUTION

SPACING = 0.25  # metres between centre line points
T = TypeVar("T")


class BuildError(Exception):
    """This draw doesn't make a valid track; draw again."""


@dataclass(frozen=True)
class Mark:
    xy: tuple[float, float]
    heading: float  # radians, the direction of travel there
    s: float  # metres from the start along the lap
    fraction: float  # s / lap length, once closed


class Path:
    def __init__(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0, width: float = 2.0):
        self.points: list[tuple[float, float]] = [(x, y)]
        self.widths: list[float] = [width]
        self.heading = heading
        self.width = width
        self.s = 0.0
        self._marks: dict[str, tuple[tuple[float, float], float, float]] = {}

    @property
    def xy(self) -> tuple[float, float]:
        return self.points[-1]

    def _add(self, x: float, y: float, width: float, step: float) -> None:
        self.points.append((x, y))
        self.widths.append(width)
        self.s += step

    def straight(self, length: float, width: float | None = None) -> Path:
        """Ahead `length` metres; with `width`, narrowing or widening to it on the way."""
        if length <= 0:
            raise BuildError("straight needs a positive length")
        n = max(1, math.ceil(length / SPACING))
        w0, w1 = self.width, self.width if width is None else width
        x, y = self.xy
        for i in range(1, n + 1):
            f = i / n
            self._add(
                x + math.cos(self.heading) * length * f,
                y + math.sin(self.heading) * length * f,
                w0 + (w1 - w0) * f,
                length / n,
            )
        self.width = w1
        return self

    def arc(self, angle_deg: float, radius: float, width: float | None = None) -> Path:
        """Turn `angle_deg` (left positive) on a circle of `radius` metres."""
        if radius <= 0 or angle_deg == 0:
            raise BuildError("arc needs a positive radius and a non-zero angle")
        angle = math.radians(angle_deg)
        length = abs(angle) * radius
        n = max(2, math.ceil(length / SPACING))
        side = 1.0 if angle > 0 else -1.0
        x, y = self.xy
        cx = x - side * radius * math.sin(self.heading)
        cy = y + side * radius * math.cos(self.heading)
        start = self.heading - side * math.pi / 2
        w0, w1 = self.width, self.width if width is None else width
        for i in range(1, n + 1):
            f = i / n
            a = start + angle * f
            self._add(
                cx + radius * math.cos(a), cy + radius * math.sin(a), w0 + (w1 - w0) * f, length / n
            )
        self.heading += angle
        self.width = w1
        return self

    def curve(self, angles_deg: list[float], radii: list[float]) -> Path:
        """Several arcs back to back: esses, compound corners, decreasing radius."""
        for a, r in zip(angles_deg, radii, strict=True):
            self.arc(a, r)
        return self

    def mark(self, name: str) -> Path:
        """Remember this point: where it is, which way the track runs, how far along."""
        self._marks[name] = (self.xy, self.heading, self.s)
        return self

    def copy(self) -> Path:
        twin = Path.__new__(Path)
        twin.__dict__ = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict)
                             else v) for k, v in self.__dict__.items()}  # fmt: skip
        return twin

    def close(
        self,
        rng: np.random.Generator | None = None,
        track_id: str = "scenario",
        radius: float = 4.0,
    ) -> tuple[TrackSpec, dict[str, Mark]]:
        """Drive back to the start: the shortest return of arcs (at least `radius`) and a
        straight that arrives on the start's heading (a Dubins path). Tries wider returns
        and the other routes until the walls don't touch anywhere."""
        x1, y1 = self.points[0]
        heading1 = math.atan2(
            self.points[1][1] - self.points[0][1], self.points[1][0] - self.points[0][0]
        )
        scale = 1.0 if rng is None else float(rng.uniform(0.9, 1.3))
        last = "no route"
        for r in (radius * scale * f for f in (1.0, 1.4, 2.0, 2.8, 0.75)):
            for route in dubins((*self.xy, self.heading), (x1, y1, heading1), r):
                trial = self.copy()
                try:
                    for kind, amount in route:
                        if kind == "S":
                            if amount > 1e-6:
                                trial.straight(amount)
                        elif amount > 1e-6:
                            trial.arc(math.degrees(amount) * (1 if kind == "L" else -1), r)
                    return trial._finish(track_id)
                except BuildError as e:
                    last = str(e)
        raise BuildError(f"no return leg fits: {last}")

    def finish(self, track_id: str = "scenario") -> tuple[TrackSpec, dict[str, Mark]]:
        """Close a path that already ends where it started (a skid pad, an oval)."""
        return self._finish(track_id)

    def _finish(self, track_id: str) -> tuple[TrackSpec, dict[str, Mark]]:
        end, start = np.array(self.xy), np.array(self.points[0])
        if np.linalg.norm(end - start) > 0.3:
            raise BuildError("return leg missed the start")
        line, widths = np.array(self.points[:-1]), np.array(self.widths[:-1])
        s_old = geo.cumulative_length(line, closed=True)
        total = float(s_old[-1])
        s_new = np.arange(0, total, SPACING)
        loop = np.vstack([line, line[:1]])
        line = np.column_stack(
            [np.interp(s_new, s_old, loop[:, 0]), np.interp(s_new, s_old, loop[:, 1])]
        )
        widths = np.interp(s_new, s_old, np.append(widths, widths[0]))
        if find_problems(line, widths, closed=True):
            raise BuildError("walls touch")
        spec = TrackSpec(
            id=track_id,
            centerline=[(float(x), float(y)) for x, y in line],
            width=[float(w) for w in widths],
            closed=True,
            resolution=RESOLUTION,
        )
        marks = {
            name: Mark(xy, heading, s, s / total) for name, (xy, heading, s) in self._marks.items()
        }
        return spec, marks


def _mod(a: float) -> float:
    return a % (2 * math.pi)


def dubins(
    a: tuple[float, float, float], b: tuple[float, float, float], r: float
) -> list[list[tuple[str, float]]]:
    """Routes from pose `a` to pose `b` (x, y, heading) with turns of radius `r`, shortest
    first: lists of ("L" | "R", radians) and ("S", metres)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy) / r
    th = math.atan2(dy, dx)
    al, be = _mod(a[2] - th), _mod(b[2] - th)
    sa, sb, ca, cb = math.sin(al), math.sin(be), math.cos(al), math.cos(be)
    cab = math.cos(al - be)
    found: list[tuple[float, list[tuple[str, float]]]] = []

    def add(words: str, t: float, p: float, q: float) -> None:
        mid = ("S", p * r) if words[1] == "S" else (words[1], p)
        found.append(((t + p + q) * r, [(words[0], t), mid, (words[2], q)]))

    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        add("LSL", _mod(-al + tmp), math.sqrt(p2), _mod(be - tmp))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        add("RSR", _mod(al - tmp), math.sqrt(p2), _mod(-be + tmp))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        add("LSR", _mod(-al + tmp), p, _mod(-be + tmp))
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        add("RSL", _mod(al - tmp), p, _mod(be - tmp))
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        p = _mod(2 * math.pi - math.acos(tmp))
        t = _mod(al - math.atan2(ca - cb, d - sa + sb) + p / 2)
        add("RLR", t, p, _mod(al - be - t + p))
    tmp = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(tmp) <= 1:
        p = _mod(2 * math.pi - math.acos(tmp))
        t = _mod(-al - math.atan2(ca - cb, d + sa - sb) + p / 2)
        add("LRL", t, p, _mod(be - al - t + p))
    return [route for _, route in sorted(found, key=lambda f: f[0])]


def attempt(
    rng: np.random.Generator, draw: Callable[[np.random.Generator], T], tries: int = 60
) -> T:
    """Call `draw` until it doesn't raise BuildError."""
    for _ in range(tries):
        try:
            return draw(rng)
        except BuildError:
            continue
    raise BuildError(f"no valid draw in {tries} tries")


def u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def side(rng: np.random.Generator) -> float:
    """+1 or -1: mirror a layout so left and right corners both appear."""
    return 1.0 if rng.random() < 0.5 else -1.0
