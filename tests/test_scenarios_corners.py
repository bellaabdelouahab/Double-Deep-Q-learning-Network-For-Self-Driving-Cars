import time

import numpy as np
import pytest

from sdc.geometry import curvature
from sdc.sim.scenarios import FAMILIES, SKILLS, corners
from sdc.sim.track import Track, find_problems

SEEDS = 20


def test_families_are_many_named_once_and_described():
    assert len(corners.NAMES) >= 30
    assert len(set(corners.NAMES)) == len(corners.NAMES)
    for name in corners.NAMES:
        fam = FAMILIES[name]
        assert fam.note.strip() and fam.skills and set(fam.skills) <= set(SKILLS)


@pytest.mark.parametrize("name", corners.NAMES)
def test_family_builds_valid_tracks_quickly(name):
    fam = FAMILIES[name]
    lengths = set()
    for seed in range(SEEDS):
        t0 = time.perf_counter()
        sc = fam.build(np.random.default_rng(seed))
        assert time.perf_counter() - t0 < 1.0, f"seed {seed} took too long"
        spec = sc.track
        assert spec.closed and sc.family == name and sc.note == fam.note
        line, widths = np.array(spec.centerline), np.array(spec.width)
        assert not find_problems(line, widths, closed=True)
        assert widths.min() > 0.5 and widths.max() <= 3.0
        lo, hi = sc.start.s
        assert 0.0 <= lo <= hi <= 1.0
        lengths.add(round(len(line)))
        if seed < 2:  # the map: the centre line is road
            track = Track(spec)
            assert track.length > 20
            ij = np.floor((line - track.origin) / spec.resolution).astype(int)
            assert (track.sdf[ij[:, 1], ij[:, 0]] > 0).all()
    assert len(lengths) > SEEDS // 2  # instances differ


def test_narrow_lane_uturn_is_too_narrow_to_turn_in_one_go():
    # the drifter on full lock sweeps ~1.07 m at its outer front corner
    for seed in range(SEEDS):
        sc = FAMILIES["narrow_lane_uturn"].build(np.random.default_rng(seed))
        line = np.array(sc.track.centerline)
        w = np.array(sc.track.width)
        k = np.abs(curvature(line, closed=True))
        i = int(np.argmax(k))
        assert 1 / k[i] + w[i] / 2 < 1.07
