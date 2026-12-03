"""Worked example for family authors: a gravel hairpin at the end of a long straight."""

from __future__ import annotations

import numpy as np

from . import Scenario, Start, family
from .build import Path, attempt, side, u


@family(
    "gravel_hairpin",
    skills=("drift", "brake", "grip"),
    note="Rally stage: a long straight into a gravel hairpin; a handbrake turn beats braking",
)
def gravel_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 1.8, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 14, 22)).mark("brake")
        p.arc(turn * 180, u(rng, 1.3, 1.8)).mark("exit")
        p.straight(u(rng, 4, 8))  # out of the hairpin; `close` drives the rest of the lap
        spec, marks = p.close(rng)
        apex = np.mean([marks["brake"].xy, marks["exit"].xy], axis=0)
        return Scenario(
            family="",
            track=spec,
            patches=[(float(apex[0]), float(apex[1]), u(rng, 2.5, 3.5), u(rng, 0.45, 0.65))],
            start=Start(s=(0.0, 0.05), direction=1, speed=(0.0, 3.0)),
            car="drifter",
        )

    return attempt(rng, draw)
