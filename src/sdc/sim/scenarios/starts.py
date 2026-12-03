"""Scenario families: start states, recovery, manoeuvres (see the package docstring, build.py).

Every family here is about where and how the car starts: facing the wrong way, nose in a wall,
sideways, spinning, too fast, stuck where the corner ahead can't be made from standstill.
Starts are drawn along the track's own direction (`direction=1`), so the heading offset says
how the car is turned from the way it should go (pi = facing backwards, positive = turned
left) and a positive lateral offset is to the left of that direction.

The car is 0.9 x 0.5 m. Its centre is the pose; `_reach` is how far it sticks out sideways
at a heading, which is what places a car a set gap from a wall. A lane narrower than the car's
diagonal (1.03 m) can't be turned around in at all; the red car (24 degrees of lock) needs about
2.9 m for a U-turn and sweeps a 1.63 m radius with its outer front corner, the drifter (45 degrees)
about 1.6 m and 1.07 m.
"""

from __future__ import annotations

import math

import numpy as np

from sdc.sim.track import TrackSpec

from . import Scenario, Start, family
from .build import Path, attempt, side, u

HALF_LENGTH, HALF_WIDTH = 0.45, 0.25
DIAGONAL = 2 * math.hypot(HALF_LENGTH, HALF_WIDTH)  # a lane narrower than this: no turning round
PI = math.pi


def _reach(heading: float) -> float:
    """How far the car sticks out sideways from its centre, turned `heading` off the track."""
    return HALF_LENGTH * abs(math.sin(heading)) + HALF_WIDTH * abs(math.cos(heading))


def _max_reach(headings: tuple[float, float]) -> float:
    return max(_reach(h) for h in np.linspace(headings[0], headings[1], 25))


def _span(a: float, b: float) -> tuple[float, float]:
    return (min(a, b), max(a, b))


def _lap(spec: TrackSpec) -> float:
    p = np.asarray(spec.centerline)
    d = np.diff(np.vstack([p, p[:1]]), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _at(spec: TrackSpec, a: float, b: float) -> tuple[float, float]:
    """Metres along the lap (a..b) as the fraction `Start.s` wants."""
    lap = _lap(spec)
    return (a % lap / lap, b % lap / lap) if b - a < lap else (0.0, 1.0)


def _by_wall(
    width: float, wall: float, headings: tuple[float, float], gap: tuple[float, float]
) -> tuple[float, float]:
    """Lateral offsets that leave the car `gap` metres from the wall on side `wall` (+1 left)."""
    half = width / 2
    reach = _max_reach(headings)
    return _span(wall * (half - reach - gap[1]) / half, wall * (half - reach - gap[0]) / half)


def _bound(width: float, headings: tuple[float, float], spare: float = 0.08) -> float:
    """The largest lateral fraction either side that keeps a car at these headings `spare` metres
    off both walls."""
    half = width / 2
    return max(0.0, (half - _max_reach(headings) - spare) / half)


# --- facing the wrong way -------------------------------------------------------------


@family(
    "wrong_way_wide_road",
    skills=("recovery", "drift"),
    note="Stopped facing the wrong way on a wide road: U-turn or handbrake spin, then drive on",
)
def wrong_way_wide_road(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 3.0, 4.0)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 10, 14))
        p.arc(side(rng) * 90, u(rng, 4, 6)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = (PI - 0.2, PI + 0.2)
        b = min(0.3, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(s=_at(spec, a, a + 5), direction=1, heading=heading, lateral=(-b, b)),
            stall_seconds=5.0,
        )

    return attempt(rng, draw)


@family(
    "narrow_lane_reverse_to_bay",
    skills=("reverse", "recovery", "precision"),
    note="Wrong way in a lane too narrow to turn: reverse its whole length to a passing bay",
)
def narrow_lane_reverse_to_bay(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        lane = u(rng, 0.92, 1.0)  # under the car's diagonal: it can't be turned round in here
        p = Path(width=2.2)
        p.straight(3, width=lane).straight(0.5).mark("in")
        p.straight(u(rng, 4, 7)).arc(side(rng) * u(rng, 15, 35), u(rng, 5, 8))
        p.straight(u(rng, 2, 4))
        p.straight(1.5, width=u(rng, 3.2, 3.6)).straight(u(rng, 3, 4)).straight(2, width=2.2)
        p.straight(3)
        spec, marks = p.close(rng)
        a = marks["in"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, a + 0.6, a + 2.0),
                direction=1,
                heading=(PI - 0.04, PI + 0.04),
                lateral=(-0.05, 0.05),
            ),
            stall_seconds=8.0,
        )

    return attempt(rng, draw)


@family(
    "reverse_through_chicane",
    skills=("reverse", "precision", "recovery"),
    note="Facing back up a one-car chicane: reverse through the S-bends, turn round beyond",
)
def reverse_through_chicane(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        lane = u(rng, 0.95, 1.02)
        t, r, a = side(rng), u(rng, 1.8, 2.4), u(rng, 40, 55)
        p = Path(width=2.2)
        p.straight(3, width=lane).straight(0.5).mark("in").straight(u(rng, 1.5, 2.5))
        p.curve([t * a, -2 * t * a, t * a], [r, r, r]).straight(u(rng, 1.0, 2.0))
        p.straight(1.5, width=u(rng, 3.2, 3.6)).straight(u(rng, 3, 4)).straight(2, width=2.2)
        p.straight(3)
        spec, marks = p.close(rng)
        s = marks["in"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s + 0.6, s + 1.2),
                direction=1,
                heading=(PI - 0.04, PI + 0.04),
                lateral=(-0.05, 0.05),
            ),
            stall_seconds=8.0,
        )

    return attempt(rng, draw)


@family(
    "reverse_round_corner",
    skills=("reverse", "precision"),
    note="Driving-test 'reverse round a corner': back a car round a tight bend in a narrow lane",
)
def reverse_round_corner(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        lane = u(rng, 0.95, 1.02)
        p = Path(width=2.2)
        p.straight(3, width=lane).straight(0.5).mark("in").straight(u(rng, 1.5, 3))
        p.arc(side(rng) * u(rng, 80, 100), u(rng, 1.3, 1.8)).straight(u(rng, 2, 3))
        p.straight(1.5, width=u(rng, 3.2, 3.6)).straight(u(rng, 3, 4)).straight(2, width=2.2)
        p.straight(3)
        spec, marks = p.close(rng)
        s = marks["in"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s + 0.6, s + 1.2),
                direction=1,
                heading=(PI - 0.04, PI + 0.04),
                lateral=(-0.05, 0.05),
            ),
            stall_seconds=8.0,
        )

    return attempt(rng, draw)


@family(
    "cul_de_sac_bulb",
    skills=("reverse", "recovery"),
    note="Wrong way in a narrow lane with a turning circle just behind: go back to it, turn round",
)
def cul_de_sac_bulb(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        lane = u(rng, 0.92, 1.0)
        p = Path(width=2.2)
        p.straight(2).straight(1.0, width=u(rng, 3.4, 3.8)).straight(u(rng, 2.5, 3.0))
        p.straight(1.0, width=lane).straight(u(rng, 1.0, 2.0)).mark("car")
        p.straight(u(rng, 14, 18)).straight(1.5, width=2.2).straight(2)
        p.arc(side(rng) * 90, u(rng, 4, 5))
        spec, marks = p.close(rng)
        s = marks["car"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.3, s + 0.3),
                direction=1,
                heading=(PI - 0.04, PI + 0.04),
                lateral=(-0.05, 0.05),
            ),
            stall_seconds=8.0,
        )

    return attempt(rng, draw)


@family(
    "three_point_turn",
    skills=("reverse", "precision", "recovery"),
    note="Facing the wrong way on a street too narrow to U-turn: three-point (K) turn",
)
def three_point_turn(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.5, 1.9)  # the red car needs ~2.9 m to U-turn, ~1.1 m to shunt round
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 8, 12))
        p.arc(side(rng) * 60, u(rng, 4, 6)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = (PI - 0.1, PI + 0.1)
        b = min(0.15, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(s=_at(spec, a, a + 4), direction=1, heading=heading, lateral=(-b, b)),
            stall_seconds=8.0,
            car="red",
        )

    return attempt(rng, draw)


@family(
    "wrong_way_on_bend",
    skills=("recovery", "reverse"),
    note="Facing the wrong way halfway round a long bend: turn round toward the outside's room",
)
def wrong_way_on_bend(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.6, 3.0)
        a, t, r = u(rng, 140, 180), side(rng), u(rng, 2.6, 3.4)
        p = Path(width=w)
        p.straight(u(rng, 3, 5)).arc(t * a / 2, r).mark("mid").arc(t * a / 2, r).straight(3)
        spec, marks = p.close(rng)
        s = marks["mid"].s
        heading = (PI - 0.15, PI + 0.15)
        b = min(0.2, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.5, s + 0.5), direction=1, heading=heading, lateral=(-b, b)
            ),
            stall_seconds=6.0,
            car="red",
        )

    return attempt(rng, draw)


@family(
    "bootlegger_turn",
    skills=("drift", "recovery"),
    note="Rolling the wrong way at speed: bootlegger (handbrake 180) and drive off the right way",
)
def bootlegger_turn(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.6, 3.4)
        p = Path(width=w)
        p.straight(u(rng, 3, 5)).straight(u(rng, 14, 18)).mark("end")
        p.arc(side(rng) * 90, u(rng, 4, 5)).straight(3)
        spec, marks = p.close(rng)
        s = marks["end"].s
        heading = (PI - 0.08, PI + 0.08)
        b = min(0.2, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 3, s - 1),
                direction=1,
                heading=heading,
                lateral=(-b, b),
                speed=(3.0, 6.0),
            ),
            car="drifter",
        )

    return attempt(rng, draw)


# --- stuck: the way on starts by backing up ---------------------------------------------


@family(
    "nose_in_wall",
    skills=("reverse", "recovery"),
    note="After a crash, stopped with the nose against the wall: reverse out, straighten, go",
)
def nose_in_wall(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.6, 2.2), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 6, 10))
        p.arc(side(rng) * 90, u(rng, 3, 5)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = _span(t * (PI / 2 - 0.35), t * (PI / 2 + 0.25))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, a + 0.5, a + 2.5),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, t, heading, (0.04, 0.15)),
            ),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


@family(
    "missed_turn",
    skills=("reverse", "recovery"),
    note="Went straight on at a corner: stopped at the outside wall pointing off; back up, turn in",
)
def missed_turn(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t, r = u(rng, 1.8, 2.2), side(rng), u(rng, 2.0, 2.6)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).arc(t * 45, r).mark("mid").arc(t * 45, r).straight(4)
        spec, marks = p.close(rng)
        s = marks["mid"].s
        # the car kept the heading it had before the corner: pointing out of it
        heading = _span(-t * 0.75, -t * 1.2)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.2, s + 0.2),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, -t, heading, (0.12, 0.25)),
            ),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


@family(
    "sideways_across_road",
    skills=("recovery", "reverse", "precision"),
    note="Stalled sideways across a narrow road after a spin: shuffle forward and back to line up",
)
def sideways_across_road(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.55, 1.9), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 6, 10))
        p.arc(side(rng) * 90, u(rng, 3, 5)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = _span(t * (PI / 2 - 0.15), t * (PI / 2 + 0.15))
        b = min(0.06, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(s=_at(spec, a + 0.5, a + 3), direction=1, heading=heading, lateral=(-b, b)),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


@family(
    "crooked_in_alley",
    skills=("reverse", "precision"),
    note="Wedged diagonally in a one-car alley: see-saw forward and back until it lines up",
)
def crooked_in_alley(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        alley, t = u(rng, 1.12, 1.25), side(rng)
        p = Path(width=2.2)
        p.straight(3, width=alley).straight(0.5).mark("in").straight(u(rng, 5, 8))
        p.straight(1.5, width=2.2).arc(side(rng) * 90, u(rng, 4, 5)).straight(2)
        spec, marks = p.close(rng)
        s = marks["in"].s
        heading = _span(t * 0.55, t * 0.75)
        b = min(0.05, _bound(alley, heading, 0.03))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s + 0.8, s + 2.0), direction=1, heading=heading, lateral=(-b, b)
            ),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


@family(
    "parallel_park_exit",
    skills=("reverse", "precision"),
    note="Parked tight at the kerb behind an obstacle: back up a little, pull out on full lock",
)
def parallel_park_exit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.6, 1.9), side(rng)  # t: the kerb the car is parked against
        r, a = u(rng, 1.3, 1.6), u(rng, 32, 40)
        p = Path(width=w)
        p.straight(u(rng, 5, 7)).mark("jog")
        # the road steps away from the kerb: its wall comes in across the car's nose
        p.arc(-t * a, r).arc(t * a, r).straight(u(rng, 4, 6))
        spec, marks = p.close(rng)
        s = marks["jog"].s
        heading = (-0.03, 0.03)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - HALF_LENGTH - 0.45, s - HALF_LENGTH - 0.2),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, t, heading, (0.05, 0.12)),
            ),
            stall_seconds=6.0,
            car="red",
        )

    return attempt(rng, draw)


@family(
    "boxed_in_at_corner",
    skills=("reverse", "precision"),
    note="Stopped on the inside right at a tight corner the car can't turn from: back up, go wide",
)
def boxed_in_at_corner(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.6, 1.9), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).mark("entry").arc(t * 90, u(rng, max(1.0, w / 2 + 0.1), 1.2))
        p.straight(4)
        spec, marks = p.close(rng)
        s = marks["entry"].s
        heading = (-0.05, 0.05)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - HALF_LENGTH - 0.3, s - HALF_LENGTH),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, t, heading, (0.05, 0.15)),
            ),
            stall_seconds=6.0,
            car="red",
        )

    return attempt(rng, draw)


@family(
    "impossible_hairpin",
    skills=("reverse", "precision"),
    note="A switchback tighter than the car's turning circle: stop, reverse, take it in two goes",
)
def impossible_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        # outer wall within ~1.5 m of the centre: the red car's outer front corner sweeps 1.63 m
        w = u(rng, 1.25, 1.4)
        r = u(rng, w / 2 + 0.05, 0.8)
        p = Path(width=w)
        p.straight(u(rng, 6, 8)).mark("entry").arc(side(rng) * u(rng, 135, 155), r)
        p.straight(3).straight(1.5, width=2.0).straight(2)
        spec, marks = p.close(rng)
        s = marks["entry"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 3.5, s - 2.0), direction=1, lateral=(-0.1, 0.1), speed=(0.0, 1.5)
            ),
            stall_seconds=8.0,
            car="red",
        )

    return attempt(rng, draw)


@family(
    "spun_at_apex",
    skills=("recovery", "reverse"),
    note="Spun at the apex, stopped pointing back and into the corner: reverse out, turn round",
)
def spun_at_apex(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t, r = u(rng, 2.0, 2.6), side(rng), u(rng, 2.2, 3.0)
        a = u(rng, 120, 160)
        p = Path(width=w)
        p.straight(u(rng, 5, 8)).arc(t * a / 2, r).mark("apex").arc(t * a / 2, r).straight(4)
        spec, marks = p.close(rng)
        s = marks["apex"].s
        heading = _span(t * (PI - 0.8), t * (PI - 0.35))
        b = min(0.15, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.3, s + 0.3), direction=1, heading=heading, lateral=(-b, b)
            ),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


# --- moving and out of shape ---------------------------------------------------------------


@family(
    "spin_on_straight",
    skills=("recovery", "drift"),
    note="Spinning at speed on a straight (hit a bump, lifted mid-slide): catch it or ride it out",
)
def spin_on_straight(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 2.4, 3.0), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 14, 18))
        p.arc(side(rng) * 90, u(rng, 4, 5)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = (-0.1, 0.1)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, a, a + 3),
                direction=1,
                heading=heading,
                lateral=(-0.2, 0.2),
                speed=(2.5, 5.0),
                yaw_rate=_span(t * 2.5, t * 4.5),
            ),
            car="drifter",
        )

    return attempt(rng, draw)


@family(
    "oversteer_on_exit",
    skills=("drift", "recovery"),
    note="Tail steps out mid-corner on the power: counter-steer, hold the slide, don't spin",
)
def oversteer_on_exit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t, r = u(rng, 2.2, 2.8), side(rng), u(rng, 3.0, 5.0)
        a = u(rng, 90, 120)
        p = Path(width=w)
        p.straight(u(rng, 5, 8)).arc(t * a / 2, r).mark("mid").arc(t * a / 2, r).straight(5)
        spec, marks = p.close(rng)
        s = marks["mid"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.3, s + 0.3),
                direction=1,
                heading=_span(t * 0.1, t * 0.35),
                lateral=(-0.2, 0.2),
                speed=(3.5, 5.5),
                yaw_rate=_span(t * 1.5, t * 3.0),
            ),
            car="drifter",
        )

    return attempt(rng, draw)


@family(
    "fishtail",
    skills=("recovery", "speed"),
    note="Fishtailing at speed, the tail swinging back: damp it without over-correcting",
)
def fishtail(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 2.4, 3.0), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 16, 20))
        p.arc(side(rng) * 90, u(rng, 4, 5)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, a, a + 3),
                direction=1,
                heading=_span(t * 0.15, t * 0.35),
                lateral=(-0.15, 0.15),
                speed=(5.0, 7.0),
                yaw_rate=_span(-t * 1.0, -t * 2.0),
            ),
        )

    return attempt(rng, draw)


@family(
    "skid_toward_wall",
    skills=("recovery", "brake"),
    note="Rolling with the nose pointed at the barrier: steer away or brake before the hit",
)
def skid_toward_wall(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 2.0, 2.6), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a").straight(u(rng, 10, 14))
        p.arc(side(rng) * 90, u(rng, 4, 5)).straight(3)
        spec, marks = p.close(rng)
        a = marks["a"].s
        heading = _span(t * 0.25, t * 0.45)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, a, a + 3),
                direction=1,
                heading=heading,
                lateral=_span(0.0, t * 0.2),
                speed=(2.0, 3.5),
            ),
        )

    return attempt(rng, draw)


@family(
    "kerb_rejoin",
    skills=("recovery", "precision"),
    note="Ran wide at a corner exit, on the kerb pointing off: rejoin without spearing across",
)
def kerb_rejoin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.8, 2.3), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 5, 7)).arc(t * u(rng, 70, 100), u(rng, 2.5, 4.0)).mark("exit")
        p.straight(5).arc(-t * 60, u(rng, 3, 5)).straight(3)
        spec, marks = p.close(rng)
        s = marks["exit"].s
        heading = _span(-t * 0.1, -t * 0.3)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s, s + 0.5),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, -t, heading, (0.08, 0.25)),
                speed=(3.0, 5.0),
            ),
        )

    return attempt(rng, draw)


@family(
    "runoff_rejoin",
    skills=("recovery", "brake"),
    note="Overshot a braking point into the run-off area: scrub speed and rejoin the track",
)
def runoff_rejoin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t, wide = u(rng, 1.9, 2.2), side(rng), u(rng, 3.4, 3.8)
        r = u(rng, wide / 2 + 0.4, wide / 2 + 1.2)
        p = Path(width=w)
        p.straight(u(rng, 8, 10)).arc(t * 45, r, width=wide).mark("runoff")
        p.arc(t * 45, r, width=w).straight(4)
        spec, marks = p.close(rng)
        s = marks["runoff"].s
        heading = _span(-t * 0.45, -t * 0.85)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.2, s + 0.2),
                direction=1,
                heading=heading,
                lateral=_by_wall(wide, -t, heading, (0.15, 0.4)),
                speed=(1.0, 2.5),
            ),
        )

    return attempt(rng, draw)


@family(
    "donut_exit",
    skills=("drift", "recovery"),
    note="Circling in a slide on an open pad (any heading): unwind it and exit the right way",
)
def donut_exit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        pad, t = u(rng, 4.5, 5.5), side(rng)
        p = Path(width=2.4)
        p.straight(2).straight(1.0, width=pad).straight(u(rng, 2.5, 3.5)).mark("pad")
        p.straight(u(rng, 2.5, 3.5)).straight(1.0, width=2.4).straight(3)
        p.arc(side(rng) * 90, u(rng, 4, 5))
        spec, marks = p.close(rng, radius=4.5)
        s = marks["pad"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.3, s + 0.3),
                direction=1,
                heading=(-PI, PI),
                lateral=(-0.15, 0.15),
                speed=(1.5, 2.5),
                yaw_rate=_span(t * 2.5, t * 3.5),
            ),
            car="drifter",
        )

    return attempt(rng, draw)


@family(
    "dropped_anywhere",
    skills=("recovery",),
    note="Put down anywhere on a twisty track at any angle: work out which way is forward and go",
)
def dropped_anywhere(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.4, 3.0)
        p = Path(width=w)
        p.straight(u(rng, 2, 4))
        for _ in range(3):
            p.arc(side(rng) * u(rng, 40, 100), u(rng, 3, 5)).straight(u(rng, 2, 4))
        spec, _ = p.close(rng)
        heading = (-PI, PI)
        b = min(0.3, _bound(w, heading))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=(0.0, 1.0), direction=1, heading=heading, lateral=(-b, b), speed=(0.0, 1.5)
            ),
            stall_seconds=6.0,
        )

    return attempt(rng, draw)


# --- launches and arrivals -----------------------------------------------------------------


@family(
    "hairpin_too_fast",
    skills=("brake", "drift"),
    note="Arriving at a hairpin far too fast, a few metres out: brake hard or throw it sideways",
)
def hairpin_too_fast(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.9, 2.3)
        p = Path(width=w)
        p.straight(u(rng, 10, 14)).mark("brake").arc(side(rng) * 180, u(rng, 1.6, 2.2))
        p.straight(u(rng, 4, 6))
        spec, marks = p.close(rng)
        s = marks["brake"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 7, s - 4), direction=1, lateral=(-0.2, 0.2), speed=(6.5, 8.0)
            ),
            car="drifter",
        )

    return attempt(rng, draw)


@family(
    "wrong_side_into_corner",
    skills=("brake", "precision"),
    note="Forced onto the inside line approaching a corner at speed: brake, take the tight line",
)
def wrong_side_into_corner(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 2.2, 2.6), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 9, 12)).mark("turn").arc(t * u(rng, 80, 110), u(rng, 2.0, 3.0))
        p.straight(5)
        spec, marks = p.close(rng)
        s = marks["turn"].s
        heading = (-0.05, 0.05)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 5, s - 3),
                direction=1,
                heading=heading,
                lateral=_by_wall(w, t, heading, (0.1, 0.25)),
                speed=(4.5, 6.5),
            ),
        )

    return attempt(rng, draw)


@family(
    "apex_restart",
    skills=("precision",),
    note="Restart from standstill at the apex of a hairpin (stalled or spun): drive out cleanly",
)
def apex_restart(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t, r = u(rng, 1.8, 2.2), side(rng), u(rng, 1.4, 1.9)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).arc(t * 90, r).mark("apex").arc(t * 90, r).straight(u(rng, 4, 6))
        spec, marks = p.close(rng)
        s = marks["apex"].s
        heading = _span(-t * 0.1, t * 0.15)
        b = _bound(w, heading)
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 0.2, s + 0.2),
                direction=1,
                heading=heading,
                lateral=_span(t * 0.1, t * min(0.45, b)),
            ),
        )

    return attempt(rng, draw)


@family(
    "hillclimb_launch",
    skills=("precision", "brake"),
    note="Hill-climb start: launch from standstill straight into tight switchbacks a car-length on",
)
def hillclimb_launch(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 1.8, 2.1), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 2.0, 2.8)).mark("go").straight(u(rng, 0.8, 1.5))
        p.arc(t * u(rng, 100, 120), u(rng, 1.3, 1.7)).straight(u(rng, 1.5, 2.5))
        p.arc(-t * u(rng, 130, 150), u(rng, 1.3, 1.7)).straight(u(rng, 1.5, 2.5))
        p.arc(t * u(rng, 90, 110), u(rng, 1.4, 1.8)).straight(3)
        spec, marks = p.close(rng)
        s = marks["go"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(s=_at(spec, s - 0.6, s), direction=1, lateral=(-0.1, 0.1)),
        )

    return attempt(rng, draw)


@family(
    "rolling_start",
    skills=("speed", "precision"),
    note="Rolling start at racing speed into fast sweepers: find the line already flat out",
)
def rolling_start(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, t = u(rng, 2.2, 2.8), side(rng)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("go").straight(u(rng, 2, 4))
        p.curve(
            [t * u(rng, 35, 50), -t * u(rng, 60, 80), t * u(rng, 35, 50)],
            [u(rng, 6, 9), u(rng, 6, 9), u(rng, 6, 9)],
        )
        p.straight(5)
        spec, marks = p.close(rng)
        s = marks["go"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(s=_at(spec, s - 3, s), direction=1, lateral=(-0.2, 0.2), speed=(6.0, 8.0)),
        )

    return attempt(rng, draw)


@family(
    "pivot_hairpin",
    skills=("drift", "precision"),
    note="Narrow hairpin tighter than full lock, approached at pace: handbrake pivot through it",
)
def pivot_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.1, 1.3)
        r = w / 2 + u(rng, 0.05, 0.15)
        p = Path(width=w)
        p.straight(u(rng, 7, 9)).mark("entry").arc(side(rng) * u(rng, 130, 150), r)
        p.straight(3).straight(1.5, width=2.0).straight(2)
        spec, marks = p.close(rng)
        s = marks["entry"].s
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s - 6, s - 4), direction=1, lateral=(-0.1, 0.1), speed=(2.5, 4.5)
            ),
            stall_seconds=5.0,
            car="drifter",
        )

    return attempt(rng, draw)


@family(
    "pinch_point_crooked",
    skills=("precision",),
    note="Stopped crooked in a one-car gap (gate, bridge, bollards): straighten without a touch",
)
def pinch_point_crooked(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        gap, t = u(rng, 0.85, 0.95), side(rng)
        length = u(rng, 2.5, 3.5)
        p = Path(width=2.2)
        p.straight(u(rng, 3, 5)).straight(1.5, width=gap).mark("in").straight(length)
        p.straight(1.5, width=2.2).straight(3).arc(side(rng) * 90, u(rng, 4, 5))
        spec, marks = p.close(rng)
        s = marks["in"].s
        heading = _span(t * 0.06, t * 0.14)
        b = min(0.08, _bound(gap, heading, 0.04))
        return Scenario(
            family="",
            track=spec,
            start=Start(
                s=_at(spec, s + 1.0, s + 1.5),
                direction=1,
                heading=heading,
                lateral=_span(-t * b, 0.0),
            ),
            stall_seconds=5.0,
        )

    return attempt(rng, draw)
