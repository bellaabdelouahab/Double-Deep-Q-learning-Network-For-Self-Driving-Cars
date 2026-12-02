"""One-stroke track drawing (design 5.3). No pyglet here: the viewer feeds it world points.

The mouse leaves control points about CONTROL metres apart. The centre line is a Catmull-Rom
curve through them, resampled to SPACING, and that smoothed line is what gets validated, since
smoothing moves it. A point that would fold the walls or run into another part of the track is
refused; the stroke waits until the cursor is somewhere valid again, and the join to there is
checked as part of the same curve.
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
    checkpoints: list[int] = field(default_factory=lambda: [0])  # control counts to undo to
    redo_stack: list[tuple[list[tuple[float, float]], list[float]]] = field(default_factory=list)
    _rested_at: float = 0.0
    _moved_at: float = 0.0

    # --- drawing ---

    def set_width(self, width: float) -> None:
        self.width = float(np.clip(width, *WIDTH_RANGE))

    def add(self, x: float, y: float, now: float = 0.0) -> bool:
        """Extend the stroke towards (x, y). False when refused (the preview shows it red)."""
        if self.closed:
            return False
        p = (float(x), float(y))
        if self.near_start(*p):
            # back at the start: nothing more to draw, close() joins it
            self.cursor, self.problems = None, []
            return True
        if self.controls:
            last = np.array(self.controls[-1])
            gap = float(np.hypot(*(np.array(p) - last)))
            if gap < CONTROL:
                self._rest(now)
                return True
            # a fast mouse leaves gaps; fill them so the joining segment is checked too
            steps = math.ceil(gap / CONTROL)
            new = [tuple(last + (np.array(p) - last) * k / steps) for k in range(1, steps + 1)]
        else:
            new = [p]
        controls = self.controls + [(float(a), float(b)) for a, b in new]
        widths = self.widths + [self.width] * len(new)
        curve = smooth(controls, widths, closed=False)
        problems = []
        if curve is not None:
            # only the end can have changed: the new points plus the spline's reach back
            along = geo.cumulative_length(curve.points, closed=False)
            changed = along[-1] - (len(new) + 3) * CONTROL
            start = int(np.searchsorted(along, max(changed, 0.0)))
            problems = find_problems(curve.points, curve.widths, closed=False, start=start)
        if problems:
            self.cursor, self.problems = p, problems
            return False
        self.controls, self.widths = controls, widths
        self.cursor, self.problems = None, []
        self.redo_stack.clear()
        self._moved_at = now
        if self.length_since(self.checkpoints[-1]) >= UNDO_LENGTH:
            self.checkpoints.append(len(self.controls))
        return True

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
        """Join the end to the start. Refused if the loop is too short or the join is invalid."""
        if self.closed or len(self.controls) < 4:
            return False
        controls = list(self.controls)
        if self.near_start(*controls[-1]):
            controls.pop()  # the last point sits on the start; the loop joins there
        widths = self.widths[: len(controls)]
        # bridge the gap at control spacing (or the spline loops there), along a curve that
        # leaves the end and meets the start in their own directions, so the join has no kink
        ctrl = np.array(controls)
        last, first = ctrl[-1], ctrl[0]
        gap = float(np.hypot(*(first - last)))
        steps = math.ceil(gap / CONTROL)
        out_dir, in_dir = unit(ctrl[-1] - ctrl[-2]), unit(ctrl[1] - ctrl[0])
        for k in range(1, steps):
            a, b = hermite(last, out_dir * gap, first, in_dir * gap, k / steps)
            controls.append((float(a), float(b)))
            widths.append(widths[-1])
        curve = smooth(controls, widths, closed=True)
        if curve is None or geo.total_length(curve.points, True) < MIN_CLOSED_LENGTH:
            return False
        problems = find_problems(curve.points, curve.widths, closed=True)
        if problems:
            self.problems = problems
            return False
        self.controls, self.widths = controls, widths
        self.closed, self.problems = True, []
        self.checkpoints.append(len(self.controls))
        return True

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
