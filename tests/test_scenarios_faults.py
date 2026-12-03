"""The faults scenario families: valid, closed tracks, fast to build, real fault settings."""

from __future__ import annotations

import time

import numpy as np
import pytest

from sdc.sim.env import DisturbanceSettings
from sdc.sim.scenarios import FAMILIES, SKILLS, Scenario, faults
from sdc.sim.track import find_problems

NAMES = sorted(name for name, f in FAMILIES.items() if getattr(faults, name, None) is not None)
SEEDS = range(20)


def test_enough_families() -> None:
    assert len(NAMES) >= 30


@pytest.mark.parametrize("name", NAMES)
def test_family_builds_valid_scenarios(name: str) -> None:
    fam = FAMILIES[name]
    assert fam.note.strip()
    assert fam.skills and set(fam.skills) <= set(SKILLS)
    for seed in SEEDS:
        t = time.perf_counter()
        sc = fam.build(np.random.default_rng(seed))
        assert time.perf_counter() - t < 1.0, f"{name} seed {seed} is slow"
        assert isinstance(sc, Scenario)
        assert sc.family == name and sc.note == fam.note
        spec = sc.track
        assert spec.closed
        line, widths = np.array(spec.centerline), np.array(spec.width)
        assert not find_problems(line, widths, closed=True)
        DisturbanceSettings(**sc.disturbances)  # real fields, valid values
        lo, hi = sc.start.s
        assert 0 <= lo <= hi <= 1
        for x, y, r, grip in sc.patches:
            assert r > 0 and 0 <= grip <= 1
            assert np.min(np.hypot(line[:, 0] - x, line[:, 1] - y)) < r  # on the road


def test_mirrored() -> None:
    """Families mirror their layouts: both turning directions appear."""
    sc = [FAMILIES["brake_fade_descent_hairpin"].build(np.random.default_rng(s)) for s in SEEDS]
    signs = set()
    for s in sc:
        c = np.array(s.track.centerline)
        area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
        signs.add(bool(area > 0))
    assert signs == {True, False}


def test_names_and_notes_unique() -> None:
    notes = [FAMILIES[n].note for n in NAMES]
    assert len(set(notes)) == len(notes)
    assert len(set(NAMES)) == len(NAMES)


def test_faults_are_hidden_and_set_in() -> None:
    """Each family with a fault makes it happen for sure (or by chance, for endurance), and
    the overrides are only `DisturbanceSettings` fields."""
    fields = set(DisturbanceSettings.__dataclass_fields__)
    for name in NAMES:
        sc = FAMILIES[name].build(np.random.default_rng(0))
        assert set(sc.disturbances) <= fields
        if "fault" in sc.skills:
            assert DisturbanceSettings(**sc.disturbances).active, name
