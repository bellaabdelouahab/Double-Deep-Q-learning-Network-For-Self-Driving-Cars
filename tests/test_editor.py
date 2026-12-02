import time

import numpy as np
import pytest

from sdc import geometry as geo
from sdc.sim.track import Track, find_problems
from sdc.ui.editor import CONTROL, SPACING, Stroke


def draw(stroke, points, t0=0.0, dt=0.01):
    """Feed mouse positions; returns how many were refused."""
    refused = 0
    for k, (x, y) in enumerate(points):
        refused += not stroke.add(x, y, now=t0 + k * dt)
    return refused


def circle(radius, n=400, turns=1.0, start=0.0):
    t = start + np.linspace(0, 2 * np.pi * turns, n)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


def test_a_drawn_circle_closes_into_a_valid_track():
    s = Stroke(width=2.0)
    ring = circle(10, turns=1.0)
    assert draw(s, ring) == 0  # coming back round to the start is not a collision
    assert s.near_start(*ring[-1])
    assert s.close() and s.closed
    spec = s.to_spec("ring")
    track = Track(spec)
    assert track.length == pytest.approx(2 * np.pi * 10, rel=0.03)
    gaps = geo.segment_lengths(np.array(spec.centerline), closed=True)
    assert gaps.max() < SPACING * 1.5  # evenly resampled
    assert not find_problems(np.array(spec.centerline), np.array(spec.width), closed=True)


def test_crossing_the_track_is_refused_and_drawing_resumes_when_valid():
    s = Stroke(width=2.0)
    draw(s, [(x, 0.0) for x in np.linspace(0, 20, 200)])  # a straight
    draw(s, [(20 + 6 * np.sin(a), 6 - 6 * np.cos(a)) for a in np.linspace(0, np.pi, 100)])
    n = len(s.controls)
    # back across the first straight: refused, the cursor is shown red
    assert draw(s, [(x, 1.0) for x in np.linspace(19, 5, 60)]) > 0
    assert s.cursor is not None and s.problems
    assert len(s.controls) < n + 60
    # away from it again: accepted, and the problems clear
    assert s.add(8, 13)
    assert s.cursor is None and not s.problems
    curve = s.curve()
    assert not find_problems(curve.points, curve.widths, closed=False)


def test_a_sharp_flick_becomes_the_tightest_legal_arc():
    s = Stroke(width=3.0)
    draw(s, [(x, 0.0) for x in np.linspace(0, 10, 100)])
    # the mouse flicks up and back: a 3 m road can't turn on the spot, so it swings round
    assert draw(s, [(10.0, y) for y in np.linspace(0, 8, 30)]) == 0
    assert draw(s, [(x, 8.0) for x in np.linspace(10, 0, 60)]) == 0
    curve = s.curve()
    assert not find_problems(curve.points, curve.widths, closed=False)
    radius = 1 / np.abs(geo.curvature(curve.points, closed=False)).max()
    assert radius >= 1.5  # never tighter than half the width
    assert curve.points[-1][1] > 3  # it swung round instead of folding back


def test_closing_from_the_side_redraws_the_end_into_a_smooth_join():
    s = Stroke(width=2.0)
    # three sides of a square-ish loop, ending beside the start, pointing across it
    path = [(x, 0.0) for x in np.linspace(0, 30, 120)]
    path += [(30.0, y) for y in np.linspace(0, 20, 80)]
    path += [(x, 20.0) for x in np.linspace(30, -6, 140)]
    path += [(-6.0, y) for y in np.linspace(20, 4, 60)]
    assert draw(s, path) == 0
    assert s.close(), s.close_error
    spec = s.to_spec("square")
    assert not find_problems(np.array(spec.centerline), np.array(spec.width), closed=True)


def test_closing_a_short_scribble_says_why():
    s = Stroke()
    draw(s, [(x, 0.0) for x in np.linspace(0, 4, 40)])
    assert not s.close() and "too short" in s.close_error


def test_width_changes_apply_from_that_point_on():
    s = Stroke(width=1.5)
    draw(s, [(x, 0.0) for x in np.linspace(0, 10, 100)])
    s.set_width(3.0)
    draw(s, [(x, 0.0) for x in np.linspace(10, 20, 100)])
    curve = s.curve()
    assert curve.widths[0] == pytest.approx(1.5)
    assert curve.widths[-1] == pytest.approx(3.0)
    s.set_width(100)
    assert s.width == 4.0  # clamped


def test_undo_goes_back_to_the_last_pause_and_redo_returns():
    s = Stroke()
    draw(s, [(x, 0.0) for x in np.linspace(0, 1.9, 20)])
    s.pause()  # released the button
    first = len(s.controls)
    draw(s, [(x, 0.0) for x in np.linspace(2, 3.5, 20)], t0=1.0)
    assert len(s.controls) > first
    assert s.undo() and len(s.controls) == first
    assert s.redo() and len(s.controls) > first
    while s.undo():
        pass
    assert s.controls == []


def test_long_strokes_get_an_undo_point_every_few_metres_or_on_a_rest():
    s = Stroke()
    draw(s, [(x, 0.0) for x in np.linspace(0, 10, 100)])
    assert len(s.checkpoints) >= 4  # at most 2 m per undo step
    s2 = Stroke()
    draw(s2, [(x, 0.0) for x in np.linspace(0, 1, 10)])
    s2.add(1.0, 0.01, now=5.0)  # rested for seconds
    assert s2.checkpoints[-1] == len(s2.controls)


def test_a_fast_mouse_leaves_no_gaps():
    s = Stroke()
    s.add(0, 0)
    assert s.add(10, 0)  # one jump of 10 m
    gaps = np.diff(np.array(s.controls), axis=0)
    assert np.hypot(*gaps.T).max() <= CONTROL + 1e-9


def test_continue_from_end_reopens_an_open_track():
    s = Stroke()
    draw(s, [(x, 0.0) for x in np.linspace(0, 15, 150)])
    spec = s.to_spec("open")
    assert not spec.closed
    again = Stroke.continue_from(spec)
    assert np.allclose(again.controls[-1], spec.centerline[-1])
    assert draw(again, [(15 + x, 0.3 * x) for x in np.linspace(0, 10, 100)]) == 0
    assert again.to_spec("longer").centerline[-1][0] > 20
    with pytest.raises(ValueError):
        Stroke.continue_from(Track(Stroke_closed_ring()).spec)


def Stroke_closed_ring():  # noqa: N802
    s = Stroke()
    draw(s, circle(8, turns=0.97))
    s.close()
    return s.to_spec("ring")


def test_drawing_a_large_track_stays_interactive():
    s = Stroke(width=2.0)
    big = circle(60, n=3000, turns=0.98)  # ~370 m of track
    start = time.perf_counter()
    assert draw(s, big) == 0
    per_point = (time.perf_counter() - start) / len(big)
    assert s.close()
    assert per_point < 0.05, f"{per_point * 1000:.1f} ms per mouse move"
