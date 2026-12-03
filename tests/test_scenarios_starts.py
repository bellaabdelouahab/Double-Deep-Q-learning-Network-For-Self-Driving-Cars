"""Start-state, recovery and manoeuvre scenario families: each builds, starts are sane."""

import itertools
import math
import time

import numpy as np
import pytest

from sdc.sim.scenarios import FAMILIES, SKILLS, starts
from sdc.sim.track import Track, find_problems

# this module's builders are named after their families
NAMES = [name for name in FAMILIES if callable(getattr(starts, name, None))]
SEEDS = range(20)


def test_enough_distinct_families():
    assert len(NAMES) >= 30
    notes = [FAMILIES[n].note for n in NAMES]
    assert len(set(NAMES)) == len(NAMES)
    assert len(set(notes)) == len(notes)
    for name in NAMES:
        f = FAMILIES[name]
        assert f.note.strip() and f.skills and set(f.skills) <= set(SKILLS)


@pytest.mark.parametrize("name", NAMES)
def test_builds_valid_scenarios(name):
    for seed in SEEDS:
        t0 = time.perf_counter()
        sc = FAMILIES[name].build(np.random.default_rng(seed))
        assert time.perf_counter() - t0 < 0.5
        assert sc.family == name and sc.note
        spec = sc.track
        assert spec.closed
        line, widths = np.asarray(spec.centerline), np.asarray(spec.width)
        assert not find_problems(line, widths, closed=True)
        st = sc.start
        for lo, hi in (st.s, st.heading, st.lateral, st.speed, st.yaw_rate):
            assert lo <= hi
        assert 0 <= st.s[0] <= st.s[1] <= 1
        assert st.lateral[0] >= -1 and st.lateral[1] <= 1
        assert st.speed[0] >= 0 and st.speed[1] <= 8
        assert -math.pi <= st.heading[0] and st.heading[1] <= 2 * math.pi
        assert abs(st.yaw_rate[0]) <= 6 and abs(st.yaw_rate[1]) <= 6
        assert st.direction in (-1, 0, 1)
        assert sc.stall_seconds is None or 3 <= sc.stall_seconds <= 10
        assert sc.car in (None, "drifter", "red")


def _footprint(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(dx, dy) for dx in np.linspace(-0.45, 0.45, 7) for dy in (-0.25, 0.25)]
    pts += [(dx, dy) for dx in (-0.45, 0.45) for dy in np.linspace(-0.25, 0.25, 5)]
    return [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in pts]


@pytest.mark.parametrize("name", NAMES)
def test_start_poses_are_on_the_road(name):
    """Every corner of the start ranges puts the whole car on the road."""
    for seed in range(3):
        sc = FAMILIES[name].build(np.random.default_rng(seed))
        track = Track(sc.track)
        res = sc.track.resolution
        st = sc.start
        if st.s == (0.0, 1.0):
            places = list(np.linspace(0, 1, 40, endpoint=False))
        else:
            places = list(np.linspace(*st.s, 3))
        for f, heading, lateral in itertools.product(places, st.heading, st.lateral):
            q = track.pose_at(f * track.length, 1)
            i = int(np.argmin(np.hypot(*(track.centerline - [q.x, q.y]).T)))
            off = lateral * track.width[i] / 2
            x, y = q.x - math.sin(q.yaw) * off, q.y + math.cos(q.yaw) * off
            for px, py in _footprint(x, y, q.yaw + heading):
                col = int((px - track.origin[0]) / res)
                row = int((py - track.origin[1]) / res)
                assert track.sdf[row, col] > 0, (name, seed, f, heading, lateral)
