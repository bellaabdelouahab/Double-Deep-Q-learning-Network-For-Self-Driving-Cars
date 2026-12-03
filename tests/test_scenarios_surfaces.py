"""Grip, surface and weather scenario families build valid, varied tracks quickly."""

from __future__ import annotations

import inspect
import time

import numpy as np
import pytest

from sdc.sim.scenarios import FAMILIES, SKILLS, surfaces
from sdc.sim.track import find_problems

# builders are named after their families
OURS = sorted(
    {
        obj.__name__
        for obj in vars(surfaces).values()
        if inspect.isfunction(obj) and obj.__module__ == surfaces.__name__
    }
    & FAMILIES.keys()
)
SEEDS = range(20)


def test_enough_distinct_families() -> None:
    assert len(OURS) >= 30
    assert len(set(OURS)) == len(OURS)
    notes = [FAMILIES[n].note for n in OURS]
    assert all(note.strip() for note in notes)
    assert len(set(notes)) == len(notes)
    for n in OURS:
        assert FAMILIES[n].skills and set(FAMILIES[n].skills) <= set(SKILLS)
        assert "grip" in FAMILIES[n].skills


def test_several_families_favour_drifting() -> None:
    drifters = [n for n in OURS if "drift" in FAMILIES[n].skills]
    assert len(drifters) >= 6


@pytest.mark.parametrize("name", OURS)
def test_family_builds_valid_scenarios(name: str) -> None:
    family = FAMILIES[name]
    shapes = set()
    for seed in SEEDS:
        t = time.perf_counter()
        sc = family.build(np.random.default_rng(seed))
        assert time.perf_counter() - t < 1.0, f"{name} seed {seed} is slow"
        assert sc.family == name and sc.note == family.note and sc.skills == family.skills
        spec = sc.track
        assert spec.closed
        line = np.asarray(spec.centerline)
        widths = np.asarray(spec.width)
        assert not find_problems(line, widths, closed=True), f"{name} seed {seed}: walls touch"
        assert sc.patches, f"{name}: a surface scenario needs patches"
        assert len(sc.patches) <= 80
        for x, y, r, grip in sc.patches:
            assert 0 < grip < 1 and 0 < r <= 10
            d = np.hypot(line[:, 0] - x, line[:, 1] - y)
            i = int(np.argmin(d))
            assert d[i] <= widths[i] / 2 + 0.3, f"{name} seed {seed}: patch off the road"
        shapes.add(round(float(np.sum(widths)), 3))
    assert len(shapes) > 10, f"{name}: instances barely differ"
