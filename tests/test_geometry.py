import math

import numpy as np
import pytest

from sdc import geometry as g


def circle(radius: float, n: int, ccw: bool = True) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    if not ccw:
        a = -a
    return np.column_stack([radius * np.cos(a), radius * np.sin(a)])


SQUARE = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)  # counter-clockwise


# --- angles and frames ---


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0, 0),
        (math.pi, math.pi),
        (-math.pi, math.pi),
        (3 * math.pi, math.pi),
        (-0.5, -0.5),
        (2 * math.pi + 0.25, 0.25),
    ],
)
def test_wrap_angle(angle, expected):
    assert g.wrap_angle(angle) == pytest.approx(expected)


def test_wrap_angle_array():
    out = g.wrap_angle([0.0, 4.0, -4.0])
    assert out == pytest.approx([0.0, 4.0 - 2 * math.pi, -4.0 + 2 * math.pi])


def test_to_world_rotates_then_translates():
    # a point 1 m ahead of a car at (2, 3) facing +y ends up at (2, 4)
    out = g.to_world([[1.0, 0.0]], 2.0, 3.0, math.pi / 2)
    assert out[0] == pytest.approx([2.0, 4.0])


def test_to_local_undoes_to_world():
    pts = np.array([[1.0, 2.0], [-3.0, 0.5], [0.0, 0.0]])
    world = g.to_world(pts, 1.5, -2.0, 0.7)
    assert g.to_local(world, 1.5, -2.0, 0.7) == pytest.approx(pts)


# --- segments ---


def test_segments_cross():
    hit = g.segment_intersection([0, 0], [2, 2], [0, 2], [2, 0])
    assert hit == pytest.approx((0.5, 0.5))


def test_segments_miss():
    assert g.segment_intersection([0, 0], [1, 0], [0, 1], [1, 1]) is None
    assert g.segment_intersection([0, 0], [1, 1], [3, 0], [2, 1]) is None


def test_parallel_and_collinear_segments_dont_cross():
    assert g.segment_intersection([0, 0], [1, 0], [0, 1], [1, 1]) is None
    assert g.segment_intersection([0, 0], [2, 0], [1, 0], [3, 0]) is None


def test_segments_touching_at_end_point():
    hit = g.segment_intersection([0, 0], [1, 0], [1, -1], [1, 1])
    assert hit == pytest.approx((1.0, 0.5))


def test_point_segment_distance():
    assert g.point_segment_distance([1, 1], [0, 0], [2, 0]) == pytest.approx(1.0)
    assert g.point_segment_distance([3, 0], [0, 0], [2, 0]) == pytest.approx(1.0)  # past the end
    assert g.point_segment_distance([5, 5], [1, 1], [1, 1]) == pytest.approx(math.hypot(4, 4))


# --- polylines ---


def test_lengths_open_and_closed():
    assert g.total_length(SQUARE, closed=False) == pytest.approx(12)
    assert g.total_length(SQUARE, closed=True) == pytest.approx(16)
    assert g.cumulative_length(SQUARE, closed=True) == pytest.approx([0, 4, 8, 12, 16])


def test_as_points_rejects_bad_shape():
    with pytest.raises(ValueError):
        g.as_points([1.0, 2.0])


def test_remove_duplicates():
    pts = np.array([[0, 0], [0, 0], [1, 0], [1, 1], [0, 0]], dtype=float)
    assert g.remove_duplicates(pts, closed=True) == pytest.approx(
        np.array([[0, 0], [1, 0], [1, 1]])
    )
    assert len(g.remove_duplicates(pts, closed=False)) == 4


def test_resample_closed_is_even():
    pts = g.resample(SQUARE, spacing=1.0, closed=True)
    assert len(pts) == 16
    assert g.segment_lengths(pts, closed=True) == pytest.approx(np.ones(16))


def test_resample_open_keeps_end_points():
    pts = np.array([[0, 0], [3, 0], [3, 2.5]])
    out = g.resample(pts, spacing=1.0, closed=False)
    assert out[0] == pytest.approx([0, 0])
    assert out[-1] == pytest.approx([3, 2.5])
    assert len(out) == 7  # 5.5 m in steps of ~1 m


def test_resample_spacing_is_along_the_path():
    pts = np.array([[0, 0], [1, 0], [2.5, 0], [7, 0]])
    out = g.resample(pts, spacing=1.0, closed=False)
    assert g.segment_lengths(out, closed=False) == pytest.approx(np.ones(7))


def test_resample_rejects_bad_input():
    with pytest.raises(ValueError):
        g.resample(SQUARE, spacing=0, closed=True)
    with pytest.raises(ValueError):
        g.resample([[1, 1], [1, 1]], spacing=1, closed=False)


def test_catmull_rom_passes_through_points():
    pts = np.array([[0, 0], [2, 1], [4, 0], [6, 2]], dtype=float)
    curve = g.catmull_rom(pts, samples_per_segment=8, closed=False)
    assert len(curve) == 3 * 8 + 1
    assert curve[::8] == pytest.approx(pts)


def test_catmull_rom_closed():
    curve = g.catmull_rom(SQUARE, samples_per_segment=5, closed=True)
    assert len(curve) == 20
    assert curve[::5] == pytest.approx(SQUARE)
    # rounded corners: the curve stays close to the square
    assert np.abs(curve).max() < 5


def test_catmull_rom_survives_duplicate_points():
    pts = np.array([[0, 0], [1, 0], [1, 0], [2, 1]], dtype=float)
    curve = g.catmull_rom(pts, samples_per_segment=4, closed=False)
    assert np.isfinite(curve).all()


def test_normals_of_ccw_circle_point_inward():
    pts = circle(5.0, 64)
    n = g.normals(pts, closed=True)
    inward = -pts / np.linalg.norm(pts, axis=1, keepdims=True)
    assert n == pytest.approx(inward, abs=1e-9)


def test_offset_left_shrinks_ccw_circle():
    pts = circle(5.0, 200)
    inner = g.offset(pts, 1.0, closed=True)
    assert np.linalg.norm(inner, axis=1) == pytest.approx(np.full(200, 4.0))


def test_offset_per_point_distance():
    pts = np.array([[0, 0], [1, 0], [2, 0]], dtype=float)
    out = g.offset(pts, [0.5, 1.0, -1.0], closed=False)
    assert out == pytest.approx(np.array([[0, 0.5], [1, 1.0], [2, -1.0]]))


def test_curvature_of_circles():
    assert g.curvature(circle(4.0, 100), closed=True) == pytest.approx(np.full(100, 0.25), rel=1e-3)
    cw = g.curvature(circle(4.0, 100, ccw=False), closed=True)
    assert cw == pytest.approx(np.full(100, -0.25), rel=1e-3)


def test_curvature_of_straight_line_is_zero():
    pts = np.column_stack([np.linspace(0, 10, 11), np.zeros(11)])
    assert g.curvature(pts, closed=False) == pytest.approx(np.zeros(11))


# --- projection ---


def test_projection_on_straight():
    line = np.array([[0, 0], [10, 0]], dtype=float)
    left = g.project_to_polyline([3, 2], line, closed=False)
    assert (left.segment, left.t, left.s) == (0, pytest.approx(0.3), pytest.approx(3))
    assert left.lateral == pytest.approx(2)
    right = g.project_to_polyline([3, -2], line, closed=False)
    assert right.lateral == pytest.approx(-2)
    assert right.distance == pytest.approx(2)


def test_projection_past_the_end_clamps():
    line = np.array([[0, 0], [10, 0]], dtype=float)
    p = g.project_to_polyline([12, 0], line, closed=False)
    assert p.s == pytest.approx(10)
    assert p.point == pytest.approx([10, 0])


def test_projection_arc_length_on_square():
    p = g.project_to_polyline([4.5, 2], SQUARE, closed=True)
    assert p.segment == 1
    assert p.s == pytest.approx(6)
    assert p.lateral == pytest.approx(-0.5)  # outside a ccw loop is on the right


def test_projection_window_stays_on_hairpin_leg():
    # out along y=0, U-turn, back along y=1
    hairpin = np.array([[0, 0], [10, 0], [10, 1], [0, 1]], dtype=float)
    car = [5.0, 0.6]  # nearer the return leg, but we were driving the first one

    unrestricted = g.project_to_polyline(car, hairpin, closed=False)
    assert unrestricted.segment == 2

    tracked = g.project_to_polyline(car, hairpin, closed=False, hint=0, window=0)
    assert tracked.segment == 0
    assert tracked.s == pytest.approx(5)


def test_projection_window_wraps_on_closed():
    p = g.project_to_polyline([0.5, -0.1], SQUARE, closed=True, hint=3, window=1)
    assert p.segment == 0
    assert p.s == pytest.approx(0.5)


def test_polygon_area_sign():
    assert g.polygon_area(SQUARE) == pytest.approx(16)
    assert g.polygon_area(SQUARE[::-1]) == pytest.approx(-16)
