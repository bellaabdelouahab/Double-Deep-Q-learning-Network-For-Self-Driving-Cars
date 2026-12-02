import math

import numpy as np
import pytest

from sdc import geometry as geo
from sdc.settings import SettingsError
from sdc.sim.track import Track, TrackSpec, find_problems
from sdc.sim.track_gen import TrackGenSettings, TrackPool, generate


def ring_spec(radius=10.0, width=2.0, closed=True, **kw) -> TrackSpec:
    a = np.linspace(0, 2 * math.pi, 252, endpoint=False)
    pts = [(radius * math.cos(t), radius * math.sin(t)) for t in a]
    return TrackSpec(id="ring", centerline=pts, width=[width] * len(pts), closed=closed, **kw)


def straight_spec(length=10.0, width=2.0) -> TrackSpec:
    xs = np.linspace(0, length, 41)
    return TrackSpec(
        id="straight", centerline=[(float(x), 0.0) for x in xs], width=[width] * 41, closed=False
    )


@pytest.fixture(scope="module")
def ring() -> Track:
    return Track(ring_spec())


# --- spec ---


@pytest.mark.parametrize(
    "bad",
    [
        {"centerline": [(0, 0), (1, 0)]},  # closed needs 3 points
        {"width": [2.0, 2.0]},
        {"width": [0.1, 2.0, 2.0]},
        {"start_index": 5},
        {"resolution": 0},
    ],
)
def test_spec_rejects_bad_values(bad):
    base = {"id": "t", "centerline": [(0, 0), (5, 0), (5, 5)], "width": [2.0] * 3}
    with pytest.raises(SettingsError):
        TrackSpec(**{**base, **bad})


def test_spec_round_trip(tmp_path):
    spec = ring_spec()
    spec.save(tmp_path / "ring.track.json")
    assert TrackSpec.load(tmp_path / "ring.track.json") == spec


def test_content_hash_ignores_id_but_not_shape():
    spec = ring_spec()
    assert spec.replace(id="other").content_hash() == spec.content_hash()
    assert ring_spec(width=2.5).content_hash() != spec.content_hash()


# --- validation ---


def test_wide_ring_has_no_problems():
    spec = ring_spec()
    assert find_problems(np.array(spec.centerline), np.array(spec.width), closed=True) == []


def test_tight_ring_is_a_knot():
    spec = ring_spec(radius=0.8)
    problems = find_problems(np.array(spec.centerline), np.array(spec.width), closed=True)
    assert problems
    assert {p.kind for p in problems} == {"knot"}


def test_legs_that_squeeze_together_overlap():
    # out along y=0, a legal U-turn, then a return leg that drifts back towards the first
    out_leg = np.column_stack([np.linspace(0, 10, 50, endpoint=False), np.zeros(50)])
    a = np.linspace(-math.pi / 2, math.pi / 2, 20, endpoint=False)
    turn = np.column_stack([10 + 1.2 * np.cos(a), 1.2 + 1.2 * np.sin(a)])
    back = np.column_stack([np.linspace(10, 0, 50), np.linspace(2.4, 1.5, 50)])
    line = geo.resample(np.vstack([out_leg, turn, back]), 0.2, closed=False)

    problems = find_problems(line, np.full(len(line), 2.0), closed=False)
    assert problems
    assert {p.kind for p in problems} == {"overlap"}
    # the gap is 1.5 + 0.09·x, below the 2.1 m clearance only for x < 6.67, far from the U-turn
    assert all(line[p.index][0] < 6.7 for p in problems)


# --- map ---


def test_ring_distance_field(ring):
    res = ring.resolution
    assert ring.distance(np.array([[10.0, 0.0]]))[0] == pytest.approx(1.0, abs=res)
    assert ring.distance(np.array([[0.0, -10.0]]))[0] == pytest.approx(1.0, abs=res)
    assert ring.distance(np.array([[10.8, 0.0]]))[0] == pytest.approx(0.2, abs=res)
    assert ring.distance(np.array([[11.5, 0.0]]))[0] == pytest.approx(-0.5, abs=res)
    assert ring.distance(np.array([[0.0, 0.0]]))[0] < -5  # middle of the inner island


def test_off_map_counts_as_wall(ring):
    assert ring.distance(np.array([[500.0, 0.0]]))[0] < 0


def test_ring_free_area(ring):
    free_area = ring.free.sum() * ring.resolution**2
    assert free_area == pytest.approx(2 * math.pi * 10 * 2, rel=0.03)


def test_open_track_is_closed_off_at_the_ends():
    track = Track(straight_spec())
    assert track.distance(np.array([[5.0, 0.0]]))[0] == pytest.approx(1.0, abs=0.05)
    assert track.distance(np.array([[5.0, 1.5]]))[0] < 0
    assert track.distance(np.array([[11.0, 0.0]]))[0] < 0


def test_distance_takes_many_points(ring):
    pts = np.array([[10.0, 0.0], [0.0, 0.0], [-10.0, 0.0]])
    d = ring.distance(pts)
    assert d.shape == (3,)
    assert d[0] > 0 > d[1] and d[2] > 0


# --- progress ---


def test_progress_wraps_round_the_lap(ring):
    assert ring.progress_delta(ring.length - 0.5, 0.8) == pytest.approx(1.3)
    assert ring.progress_delta(0.8, ring.length - 0.5) == pytest.approx(-1.3)
    assert ring.progress_delta(3.0, 4.0) == pytest.approx(1.0)


def test_project_follows_the_track(ring):
    p = ring.project(np.array([0.0, 10.5]))
    assert p.s == pytest.approx(ring.length / 4, rel=0.01)
    assert p.lateral == pytest.approx(-0.5, abs=0.01)  # outside a ccw loop is the right side
    tracked = ring.project(np.array([0.0, 10.5]), hint=p.segment)
    assert tracked.segment == p.segment


def test_pose_at_start_and_reverse(ring):
    pose = ring.pose_at(0.0)
    assert (pose.x, pose.y) == pytest.approx((10.0, 0.0))
    assert pose.yaw == pytest.approx(math.pi / 2, abs=0.02)
    backwards = ring.pose_at(0.0, direction=-1)
    assert backwards.yaw == pytest.approx(-math.pi / 2, abs=0.02)
    assert ring.start_pose() == pose


def test_pose_at_wraps(ring):
    a, b = ring.pose_at(1.0), ring.pose_at(ring.length + 1.0)
    assert (a.x, a.y) == pytest.approx((b.x, b.y))


def test_gates_span_the_track(ring):
    gates = ring.gates(spacing=5.0)
    assert len(gates) == math.ceil(ring.length / 5.0)
    for left, right in gates:
        assert np.linalg.norm(left - right) == pytest.approx(2.0, rel=0.01)


# --- generator ---


def test_generated_track_is_valid_and_reproducible():
    cfg = TrackGenSettings()
    a = generate(np.random.default_rng(7), cfg)
    b = generate(np.random.default_rng(7), cfg)
    assert a == b
    line, widths = np.array(a.centerline), np.array(a.width)
    assert find_problems(line, widths, closed=True) == []
    assert cfg.width[0] - 1e-9 <= widths.min() and widths.max() <= cfg.width[1] + 1e-9


def test_generated_tracks_turn_both_ways():
    # a plain blob only ever turns left (ccw); dents and chicanes add right turns
    for seed in range(5):
        spec = generate(np.random.default_rng(seed))
        k = geo.curvature(np.array(spec.centerline), closed=True)
        assert (k < -0.05).any() and (k > 0.05).any()


def test_generated_tracks_differ():
    rng = np.random.default_rng(1)
    assert generate(rng).content_hash() != generate(rng).content_hash()


def test_generator_settings_are_checked():
    with pytest.raises(SettingsError):
        TrackGenSettings(width=(2.0, 1.0))
    with pytest.raises(SettingsError):
        TrackGenSettings(points=(3, 5))
    with pytest.raises(SettingsError):
        TrackGenSettings(complexity=1.0)


def test_impossible_settings_give_up():
    cfg = TrackGenSettings(size=1.0, width=(3.0, 3.0), max_attempts=3)
    with pytest.raises(RuntimeError):
        generate(np.random.default_rng(0), cfg)


def test_pool_builds_and_samples():
    extra = Track(ring_spec())
    pool = TrackPool(size=2, seed=3, extra=[extra])
    assert len(pool) == 3
    assert pool.tracks[0].spec.id == "gen-3-0"
    picks = {pool.sample(np.random.default_rng(i)).spec.id for i in range(20)}
    assert picks <= {"gen-3-0", "gen-3-1", "ring"}


def test_compiled_lookup_matches_distance():
    from sdc.sim.field import sdf_at

    track = Track(generate(np.random.default_rng(5)))
    rng = np.random.default_rng(0)
    lo, hi = track.origin - 0.5, track.origin + np.array(track.sdf.shape[::-1]) * 0.05 + 0.5
    pts = rng.uniform(lo, hi, (500, 2))
    ox, oy = track.origin
    compiled = [sdf_at(track.sdf, ox, oy, track.resolution, x, y) for x, y in pts]
    assert compiled == pytest.approx(track.distance(pts))


def test_project_many_matches_project():
    track = Track(generate(np.random.default_rng(5)))
    rng = np.random.default_rng(1)
    pts = track.centerline[rng.integers(len(track.centerline), size=40)]
    pts = pts + rng.normal(0, 0.3, pts.shape)
    seg, s, lateral = track.project_many(pts[:, 0].copy(), pts[:, 1].copy(), np.full(40, -1))
    for i, p in enumerate(pts):
        ref = track.project(p)
        assert (seg[i], s[i], lateral[i]) == pytest.approx((ref.segment, ref.s, ref.lateral))


def test_generated_bends_are_not_tighter_than_min_radius():
    cfg = TrackGenSettings(min_radius=1.3)
    rng = np.random.default_rng(2)
    for _ in range(5):
        line = np.array(generate(rng, cfg).centerline)
        assert 1 / np.abs(geo.curvature(line, closed=True)).max() >= 1.3
