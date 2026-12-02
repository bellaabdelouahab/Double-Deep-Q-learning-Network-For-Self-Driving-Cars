"""One-stroke track drawing (design 5.3). No pyglet here: the viewer feeds it world points.

The pen leaves control points CONTROL metres apart and steers towards the mouse like a car,
never turning tighter than the width allows, so bends can't fold the walls. The centre line is
a Catmull-Rom curve through the controls, resampled to SPACING; that smoothed line is checked
for running into another part of the track. The pen goes as far as it can, and if it has boxed
itself in it takes back a few metres and goes round. Closing joins the end to the start along a
curve, redrawing the end if the join would otherwise bend too tight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sdc import geometry as geo
from sdc.sim.track import MIN_WIDTH, OVERLAP_MARGIN, TrackProblem, TrackSpec, find_problems

SPACING = 0.25  # metres between centre-line points, as generated tracks
CONTROL = 0.6  # metres between control points the mouse leaves
PAUSE = 0.3  # seconds the mouse rests for an undo checkpoint
UNDO_LENGTH = 2.0  # metres of stroke per undo step at most
WIDTH_RANGE = (0.8, 4.0)
MIN_CLOSED_LENGTH = 8.0  # metres; shorter loops can't be driven
TURN_MARGIN = 1.6  # the pen's tightest bend, relative to the fold limit of half the width
MAX_STEPS = 400  # pen steps per mouse move
LAZY = 1.2  # metres the pen trails the mouse, which smooths out a shaky hand
BACKTRACK = 6  # control points the pen may take back to get out of a dead end
CLOSE_TRIM = 10.0  # metres of the end that closing may redraw to find a smooth join


@dataclass
class Curve:
    points: np.ndarray  # (n, 2) smoothed centre line
    widths: np.ndarray  # (n,)
    closed: bool


@dataclass
class Stroke:
    width: float = 2.0  # applies to the points added from now on
    controls: list[tuple[float, float]] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)
    closed: bool = False
    cursor: tuple[float, float] | None = None  # last refused point, drawn red
    problems: list[TrackProblem] = field(default_factory=list)
    close_error: str = ""  # why the last close() didn't work
    checkpoints: list[int] = field(default_factory=lambda: [0])  # control counts to undo to
    redo_stack: list[tuple[list[tuple[float, float]], list[float]]] = field(default_factory=list)
    _rested_at: float = 0.0
    _moved_at: float = 0.0

    # --- drawing ---

    def set_width(self, width: float) -> None:
        self.width = float(np.clip(width, *WIDTH_RANGE))

    def add(self, x: float, y: float, now: float = 0.0) -> bool:
        """Steer the stroke towards (x, y). False when it can't move (the preview shows red).

        The pen drives like a car: it moves CONTROL at a time and turns towards the mouse no
        tighter than the width allows, so a sharp flick becomes the tightest legal arc instead
        of a fold. Only running into the track stops it; it goes as far as it can.
        """
        if self.closed:
            return False
        p = (float(x), float(y))
        if self.near_start(*p):
            # back at the start: nothing more to draw, close() joins it
            self.cursor, self.problems = None, []
            return True
        if not self.controls:
            self.controls, self.widths = [p], [self.width]
            self._moved_at = now
            return True
        target = np.array(p)
        base = len(self.controls)
        new = self._steer(base, target)
        if not new:
            self._rest(now)
            return True
        self.close_error = ""
        # the longest part of the move that's valid; usually all of it
        keep = len(new)
        problems = blocked = self._problems(base, new)
        while problems and keep:
            keep //= 2
            problems = self._problems(base, new[:keep]) if keep else []
        if not keep:
            # boxed in: take back a little of the line and go round from there instead
            for back in range(1, min(BACKTRACK, base - 1) + 1):
                retry = self._steer(base - back, target)
                if retry and not self._problems(base - back, retry):
                    base, new, keep = base - back, retry, len(retry)
                    break
        if keep < len(new):
            self.cursor, self.problems = p, blocked
        else:
            self.cursor, self.problems = None, []
        if not keep:
            return False
        self.controls = self.controls[:base] + new[:keep]
        self.widths = self.widths[:base] + [self.width] * keep
        self.checkpoints = [c for c in self.checkpoints if c <= base]
        self.redo_stack.clear()
        self._moved_at = now
        if self.length_since(self.checkpoints[-1]) >= UNDO_LENGTH:
            self.checkpoints.append(len(self.controls))
        return keep == len(new)

    def min_radius(self) -> float:
        """Tightest bend the pen makes: the inner wall needs width / 2, plus some room."""
        return self.width / 2 * TURN_MARGIN

    def _steer(self, base: int, target: np.ndarray) -> list[tuple[float, float]]:
        """Pen steps from control `base - 1` towards the target."""
        pen = np.array(self.controls[base - 1])
        if base > 1:
            d = pen - np.array(self.controls[base - 2])
            heading = math.atan2(d[1], d[0])
        else:
            d = target - pen
            heading = math.atan2(d[1], d[0])  # the first move sets the direction
        radius = self.min_radius()
        max_turn = 2 * math.asin(min(1.0, CONTROL / (2 * radius)))
        new: list[tuple[float, float]] = []
        while float(np.hypot(*(target - pen))) >= LAZY + CONTROL and len(new) < MAX_STEPS:
            d = target - pen
            want = (math.atan2(d[1], d[0]) - heading + math.pi) % (2 * math.pi) - math.pi
            # inside the tightest circle on that side the pen could only go round in circles:
            # wait there until the mouse moves somewhere it can reach
            side = math.copysign(1.0, want)
            centre = pen + radius * side * np.array([-math.sin(heading), math.cos(heading)])
            if float(np.hypot(*(target - centre))) < radius:
                break
            turn = float(np.clip(want, -max_turn, max_turn))
            heading += turn
            pen = pen + CONTROL * np.array([math.cos(heading), math.sin(heading)])
            new.append((float(pen[0]), float(pen[1])))
        return new

    def _problems(self, base: int, new: list[tuple[float, float]]) -> list[TrackProblem]:
        controls = self.controls[:base] + new
        widths = self.widths[:base] + [self.width] * len(new)
        curve = smooth(controls, widths, closed=False)
        if curve is None:
            return []
        # only the end can have changed: the new points plus the spline's reach back
        along = geo.cumulative_length(curve.points, closed=False)
        start = int(np.searchsorted(along, max(along[-1] - (len(new) + 3) * CONTROL, 0.0)))
        return find_problems(curve.points, curve.widths, closed=False, start=start)

    def _rest(self, now: float) -> None:
        # the mouse stayed put long enough: undo comes back to here
        if now - self._moved_at >= PAUSE and self.checkpoints[-1] != len(self.controls):
            self.checkpoints.append(len(self.controls))

    def pause(self) -> None:
        """The button was released: that's a natural undo point."""
        if self.checkpoints[-1] != len(self.controls):
            self.checkpoints.append(len(self.controls))

    def length_since(self, count: int) -> float:
        tail = self.controls[max(count - 1, 0) :]
        return geo.total_length(np.array(tail), closed=False) if len(tail) > 1 else 0.0

    def near_start(self, x: float, y: float) -> bool:
        """Close enough to the start to join it, after a loop long enough to drive."""
        if len(self.controls) < 3 or self.length_since(0) < MIN_CLOSED_LENGTH:
            return False
        snap = self.widths[0] + OVERLAP_MARGIN + CONTROL  # before the walls would touch
        return bool(np.hypot(x - self.controls[0][0], y - self.controls[0][1]) < snap)

    def close(self) -> bool:
        """Join the end to the start from wherever the end is.

        The join is a curve leaving the end and meeting the start in their own directions. If
        that bends too tight, the last few metres are redrawn as part of a longer, gentler join.
        """
        self.close_error = ""
        if self.closed:
            return False
        if self.length_since(0) < MIN_CLOSED_LENGTH:
            self.close_error = f"too short to close: a loop needs {MIN_CLOSED_LENGTH:.0f} m"
            return False
        trim = 0
        while len(self.controls) - trim >= 4 and trim * CONTROL <= CLOSE_TRIM:
            joined = None
            for swing in (1.0, 1.6, 2.2):  # wider swings make room for a sharper change
                joined = joined or self._join(len(self.controls) - trim, swing)
            if joined is not None:
                self.controls, self.widths = joined
                self.closed, self.problems, self.cursor = True, [], None
                self.checkpoints.append(len(self.controls))
                return True
            trim += 1
        kinds = {p.kind for p in self.problems}
        self.close_error = (
            "can't close: the join would cross the track"
            if "overlap" in kinds
            else "can't close: come back more in line with the start"
        )
        return False

    def _join(
        self, keep: int, swing: float = 1.0
    ) -> tuple[list[tuple[float, float]], list[float]] | None:
        controls, widths = self.controls[:keep], self.widths[:keep]
        if self.near_start(*controls[-1]) and keep == len(self.controls):
            controls, widths = controls[:-1], widths[:-1]  # it sits on the start already
        ctrl = np.array(controls)
        last, first = ctrl[-1], ctrl[0]
        gap = float(np.hypot(*(first - last)))
        out_dir, in_dir = unit(ctrl[-1] - ctrl[-2]), unit(ctrl[1] - ctrl[0])
        reach = gap * swing
        steps = math.ceil(gap * (1 + swing) / 2 / CONTROL)  # roughly the curve's length
        bridge = [
            hermite(last, out_dir * reach, first, in_dir * reach, k / steps)
            for k in range(1, steps)
        ]
        controls = controls + [(float(a), float(b)) for a, b in bridge]
        widths = widths + [widths[-1]] * len(bridge)
        curve = smooth(controls, widths, closed=True)
        if curve is None:
            return None
        self.problems = find_problems(curve.points, curve.widths, closed=True)
        return None if self.problems else (controls, widths)

    # --- undo ---

    def undo(self) -> bool:
        """Back to the previous pause (or 2 m back). Undoing a closed loop reopens it."""
        if self.closed:
            self.closed = False
            return True
        if not self.controls:
            return False
        keep = max((c for c in self.checkpoints if c < len(self.controls)), default=0)
        self.redo_stack.append((self.controls[keep:], self.widths[keep:]))
        self.controls, self.widths = self.controls[:keep], self.widths[:keep]
        self.checkpoints = [c for c in self.checkpoints if c <= keep] or [0]
        self.cursor, self.problems = None, []
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        controls, widths = self.redo_stack.pop()
        self.controls += controls
        self.widths += widths
        self.checkpoints.append(len(self.controls))
        return True

    # --- results ---

    def curve(self) -> Curve | None:
        return smooth(self.controls, self.widths, self.closed)

    def to_spec(self, track_id: str) -> TrackSpec:
        curve = self.curve()
        if curve is None:
            raise ValueError("nothing drawn yet")
        return TrackSpec(
            id=track_id,
            centerline=[(float(x), float(y)) for x, y in curve.points],
            width=[float(w) for w in curve.widths],
            closed=curve.closed,
        )

    @classmethod
    def continue_from(cls, spec: TrackSpec) -> Stroke:
        """Reopen a saved open track for more drawing, from its end."""
        if spec.closed:
            raise ValueError("only open tracks can be continued")
        points = np.array(spec.centerline)
        every = max(1, round(CONTROL / SPACING))
        idx = list(range(0, len(points), every))
        if idx[-1] != len(points) - 1:
            idx.append(len(points) - 1)
        stroke = cls(width=spec.width[-1])
        stroke.controls = [(float(x), float(y)) for x, y in points[idx]]
        stroke.widths = [float(spec.width[i]) for i in idx]
        stroke.checkpoints = [0, len(stroke.controls)]
        return stroke


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def hermite(p0: np.ndarray, m0: np.ndarray, p1: np.ndarray, m1: np.ndarray, t: float) -> np.ndarray:
    """Cubic from p0 to p1 leaving along m0 and arriving along m1."""
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1) * p0
        + (t3 - 2 * t2 + t) * m0
        + (-2 * t3 + 3 * t2) * p1
        + (t3 - t2) * m1
    )


def smooth(controls: list[tuple[float, float]], widths: list[float], closed: bool) -> Curve | None:
    """The centre line through the control points, about SPACING apart, with widths along it."""
    if len(controls) < 2:
        return None
    ctrl = np.array(controls)
    samples = max(1, math.ceil(CONTROL / SPACING))
    dense = geo.catmull_rom(ctrl, samples, closed)
    points = geo.resample(dense, SPACING, closed)
    # carry the widths over by arc length along the control polygon
    at_ctrl = geo.cumulative_length(ctrl, closed)
    at_pts = geo.cumulative_length(points, closed)
    frac = at_pts[: len(points)] / max(at_pts[-1], 1e-9)
    ctrl_frac = at_ctrl[: len(ctrl)] / max(at_ctrl[-1], 1e-9)
    w = np.interp(frac, ctrl_frac, np.asarray(widths, dtype=float))
    return Curve(points, np.maximum(w, MIN_WIDTH), closed)
