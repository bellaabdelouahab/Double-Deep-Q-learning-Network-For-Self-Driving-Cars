"""A library of driving scenarios: situations a driver meets, each a family of tracks.

A family is a function that, given a random generator, builds one `Scenario`: a closed track
plus what makes the situation (patches of low grip, where and how the car starts, faults).
Every call draws its own geometry, so a family yields as many distinct instances as wanted;
families differ in kind (a hairpin on gravel, a start facing the wrong way), instances in
detail. `generate` builds the library; both simulators train on it like any track pool.

Families register with `@family(...)` in the modules of this package, one per category.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from sdc.sim.track import TrackSpec

# what a family exercises, so a library can be balanced and results broken down
SKILLS = (
    "drift",  # rotate the car with a slide: handbrake, lift-off, power-over
    "brake",  # threshold braking, trail braking, braking on low grip
    "precision",  # narrow gaps, tight lines
    "reverse",  # back up, three-point turns
    "recovery",  # bad start: wrong way, sideways, spinning, off the line
    "grip",  # changing or low grip
    "fault",  # the car misbehaves: pull, brakes, sensitivity, sensors
    "speed",  # long straights, fast sweepers, carrying speed
)


@dataclass(frozen=True)
class Start:
    """How a car starts an episode in this scenario. Ranges are drawn uniformly per episode."""

    s: tuple[float, float] = (0.0, 1.0)  # where along the lap, as a fraction of its length
    direction: int = 0  # +1 or -1 along the centre line; 0 = either
    heading: tuple[float, float] = (0.0, 0.0)  # off the track's direction, radians (pi = backwards)
    lateral: tuple[float, float] = (0.0, 0.0)  # off the centre line, as a fraction of half-width
    speed: tuple[float, float] = (0.0, 0.0)  # m/s forward at the start
    yaw_rate: tuple[float, float] = (0.0, 0.0)  # rad/s, a car already spinning


@dataclass(frozen=True)
class Scenario:
    family: str
    track: TrackSpec  # closed, resolution 0.1 (the library is large; see `RESOLUTION`)
    # low-grip areas: x, y, radius (m), grip factor 0..1 at the centre (gravel ~0.6, wet ~0.7,
    # snow ~0.35, ice ~0.15). The same shape as `surface.patches`
    patches: list[tuple[float, float, float, float]] = field(default_factory=list)
    start: Start = field(default_factory=Start)
    # faults for this scenario, as `DisturbanceSettings` fields (e.g. {"pull": 1.0})
    disturbances: dict[str, object] = field(default_factory=dict)
    stall_seconds: float | None = None  # longer where the way on is to back up first
    car: str | None = None  # a built-in car, if the scenario needs one ("drifter", "red")
    skills: tuple[str, ...] = ()
    note: str = ""  # one line: the real-world situation


Builder = Callable[[np.random.Generator], Scenario]


@dataclass(frozen=True)
class Family:
    name: str
    build: Builder
    skills: tuple[str, ...]
    note: str  # the real-world situation it stands for


FAMILIES: dict[str, Family] = {}
RESOLUTION = 0.1  # metres per map cell for library tracks: 1000 tracks must fit on a GPU


def family(name: str, skills: tuple[str, ...], note: str) -> Callable[[Builder], Builder]:
    """Register a builder. It returns a `Scenario`; `family`, `skills`, `note` are filled in."""
    unknown = set(skills) - set(SKILLS)
    if unknown:
        raise ValueError(f"family {name}: unknown skills {sorted(unknown)}")

    def register(build: Builder) -> Builder:
        if name in FAMILIES:
            raise ValueError(f"family {name} registered twice")

        def built(rng: np.random.Generator) -> Scenario:
            sc = build(rng)
            return Scenario(
                family=name,
                track=sc.track,
                patches=sc.patches,
                start=sc.start,
                disturbances=sc.disturbances,
                stall_seconds=sc.stall_seconds,
                car=sc.car,
                skills=skills,
                note=note,
            )

        FAMILIES[name] = Family(name, built, skills, note)
        return build

    return register


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
