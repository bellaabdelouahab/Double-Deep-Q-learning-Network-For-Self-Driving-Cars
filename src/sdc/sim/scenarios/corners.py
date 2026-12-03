"""Scenario families: corners and track geometry (see the package docstring and build.py).

Each family is a kind of corner a driver meets: motorsport (hairpins, chicanes, esses,
double apexes, tightening and opening radii), rally (switchbacks, junction corners, flicks),
gymkhana (pylon loops, slaloms, boxes), and the street (roundabouts, city junctions, lanes
too narrow to turn round in). Sizes are for the 1:10 car: 0.9 m long, 0.5 m wide, 0.54 m
wheelbase, the drifter turns on a 0.54 m radius and holds about sqrt(0.55 g r) on grip, so a
2 m corner is ~3.3 m/s and a 0.8 m hairpin ~2.1 m/s. Several families put a hairpin near
that minimum radius at the end of a long straight, where rotating the car with a slide is
faster than braking down to grip speed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sdc.sim.track import TrackSpec, find_problems

from . import Builder, Scenario, Start, family
from .build import BuildError, Mark, Path, attempt, side, u

NAMES: list[str] = []  # the families this module registers, in order

TIGHT = 0.56  # smallest radius drawn, as a fraction of the width (walls fold at 0.5)


def corner(name: str, skills: tuple[str, ...], note: str) -> Callable[[Builder], Builder]:
    NAMES.append(name)
    return family(name, skills, note)


def tight(
    w: float, lo: float = 1.0, hi: float = 1.0, rng: np.random.Generator | None = None
) -> float:
    """A radius at least the tightest legal bend for width `w`, scaled by lo..hi."""
    f = lo if rng is None else u(rng, lo, hi)
    return max(TIGHT * w, 0.5 * w + 0.06) * f


def close(
    p: Path, rng: np.random.Generator | None, radius: float = 4.0
) -> tuple[TrackSpec, dict[str, Mark]]:
    """`p.close`, but first reject a drawn part that already runs into itself: cheap, where a
    return leg is tried many ways before giving up."""
    if find_problems(np.array(p.points), np.array(p.widths), closed=False):
        raise BuildError("the drawn part runs into itself")
    return p.close(rng, radius=radius)


def away(p: Path, t: float, rng: np.random.Generator) -> Path:
    """Out of a hairpin turned `t` (+1 left): bend away from the road that led in, so the two
    legs share a wall only at the hairpin and not all along."""
    return p.straight(u(rng, 0.8, 1.5)).arc(-t * u(rng, 45, 75), u(rng, 2.0, 3.0))


def before(mark: Mark, lo: float, hi: float) -> tuple[float, float]:
    """Start fractions `hi`..`lo` metres before a mark (never before the lap's start)."""
    total = mark.s / max(mark.fraction, 1e-9)
    return (max(0.0, (mark.s - hi) / total), max(0.0, (mark.s - lo) / total))


def scenario(
    spec: TrackSpec,
    start: Start | None = None,
    car: str | None = None,
    stall: float | None = None,
) -> Scenario:
    return Scenario(
        family="",
        track=spec,
        start=start or Start(s=(0.0, 0.03), direction=1),
        car=car,
        stall_seconds=stall,
    )


# --- motorsport ------------------------------------------------------------------


@corner(
    "monaco_hairpin",
    skills=("drift", "brake", "precision"),
    note="Street circuit (Monaco's Fairmont): a short kink, then the slowest, narrowest hairpin",
)
def monaco_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.5, 1.9)
        p = Path(width=w)
        p.straight(u(rng, 8, 12)).arc(-t * u(rng, 20, 35), u(rng, 4, 6)).straight(u(rng, 3, 5))
        p.mark("brake").arc(t * u(rng, 170, 190), tight(w, 1.05, 1.3, rng))
        away(p, t, rng).straight(u(rng, 4, 7))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["brake"], 6, 12), direction=1, speed=(2, 5)))

    return attempt(rng, draw)


@corner(
    "turn_one_braking",
    skills=("brake", "speed"),
    note="End of the main straight: brake from top speed into a wide 90-degree Turn 1",
)
def turn_one_braking(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.4, 3.0)
        p = Path(width=w)
        p.straight(u(rng, 24, 32)).mark("brake").arc(side(rng) * u(rng, 80, 100), u(rng, 2.0, 3.2))
        p.straight(u(rng, 6, 10))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(3, 7)))

    return attempt(rng, draw)


@corner(
    "double_apex",
    skills=("brake", "speed"),
    note="Double-apex corner (Suzuka's Spoon): two 90s of one radius split by a short straight",
)
def double_apex(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 2.0, 2.6)
        r = u(rng, 2.0, 3.0)
        p = Path(width=w)
        p.straight(u(rng, 12, 18)).mark("in")
        p.arc(t * u(rng, 80, 95), r).straight(u(rng, 1.5, 3.5)).arc(t * u(rng, 80, 95), r)
        p.straight(u(rng, 8, 12))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 6, 12), direction=1, speed=(2, 5)))

    return attempt(rng, draw)


@corner(
    "decreasing_radius",
    skills=("brake", "drift"),
    note="Tightening corner (a trap): it opens fast and closes up, braking deep into the turn",
)
def decreasing_radius(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.8, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 14, 20)).mark("in")
        p.curve([t * u(rng, 30, 45), t * u(rng, 35, 50), t * u(rng, 50, 70)],
                [u(rng, 6, 8), u(rng, 3.2, 4.2), tight(w, 1.1, 1.5, rng)])  # fmt: skip
        p.straight(u(rng, 5, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 6, 12), direction=1, speed=(3, 6)))

    return attempt(rng, draw)


@corner(
    "increasing_radius",
    skills=("drift", "speed"),
    note="Opening corner (Monza's Parabolica): tight entry that widens onto a long straight",
)
def increasing_radius(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 2.0, 2.6)
        p = Path(width=w)
        p.straight(u(rng, 10, 14)).mark("in")
        p.curve([t * u(rng, 50, 70), t * u(rng, 40, 60), t * u(rng, 30, 50)],
                [tight(w, 1.3, 1.7, rng), u(rng, 3.5, 4.5), u(rng, 7, 9)])  # fmt: skip
        p.straight(u(rng, 16, 22))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 5, 9), direction=1, speed=(2, 4)))

    return attempt(rng, draw)


@corner(
    "first_chicane",
    skills=("brake", "precision"),
    note="Chicane at the end of a long straight (Monza's Rettifilo): brake hard, flick right-left",
)
def first_chicane(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.8, 2.4)
        a = u(rng, 60, 85)
        p = Path(width=w)
        p.straight(u(rng, 20, 28)).mark("brake")
        p.arc(t * a, tight(w, 1.0, 1.4, rng)).straight(u(rng, 0.3, 1.5))
        p.arc(-t * a, tight(w, 1.0, 1.4, rng)).straight(u(rng, 10, 14))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(3, 7)))

    return attempt(rng, draw)


@corner(
    "bus_stop_chicane",
    skills=("precision", "brake"),
    note="Bus-stop chicane (old Spa): two chicanes back to back, right-left then left-right",
)
def bus_stop_chicane(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.6, 2.2)
        a = u(rng, 45, 70)
        p = Path(width=w)
        p.straight(u(rng, 14, 20)).mark("in")
        for sign in (t, -t):
            p.arc(sign * a, tight(w, 1.1, 1.6, rng)).arc(-sign * a, tight(w, 1.1, 1.6, rng))
            p.straight(u(rng, 2, 4))
        p.straight(u(rng, 4, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 6, 12), direction=1, speed=(2, 5)))

    return attempt(rng, draw)


@corner(
    "fast_esses",
    skills=("speed", "precision"),
    note="High-speed esses (Maggotts-Becketts): flowing left-right changes of direction at pace",
)
def fast_esses(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 10, 14)).mark("in")
        for i in range(int(rng.integers(4, 7))):
            p.arc((t if i % 2 == 0 else -t) * u(rng, 30, 55), u(rng, 4.0, 7.0))
        p.straight(u(rng, 6, 10))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 4, 10), direction=1, speed=(3, 6)))

    return attempt(rng, draw)


@corner(
    "karussell",
    skills=("grip", "drift"),
    note="Carousel bowl (Nordschleife Karussell): one long constant-radius turn held for 200+ deg",
)
def karussell(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        p = Path(width=u(rng, 1.6, 2.1))
        p.straight(u(rng, 10, 14)).mark("in").arc(t * u(rng, 200, 235), u(rng, 2.3, 3.2))
        p.arc(-t * u(rng, 25, 45), u(rng, 4, 6)).straight(u(rng, 4, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 4, 9), direction=1, speed=(2, 4)))

    return attempt(rng, draw)


@corner(
    "flat_out_kink",
    skills=("speed",),
    note="Eau Rouge-style flat-out left-right-left kinks at the bottom of a long straight",
)
def flat_out_kink(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 14, 20)).mark("in")
        a = u(rng, 18, 30)
        p.arc(t * a, u(rng, 6, 9)).arc(-t * 2 * a, u(rng, 6, 9)).arc(t * a, u(rng, 7, 10))
        p.straight(u(rng, 12, 18))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 8, 14), direction=1, speed=(4, 7)))

    return attempt(rng, draw)


@corner(
    "fast_sweeper",
    skills=("speed", "grip"),
    note="Fast sweeper (Suzuka's 130R): one long corner taken near top speed on the grip limit",
)
def fast_sweeper(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.2, 3.0))
        p.straight(u(rng, 14, 20)).mark("in").arc(side(rng) * u(rng, 70, 100), u(rng, 8, 12))
        p.straight(u(rng, 10, 14))
        spec, m = close(p, rng, radius=6.0)
        return scenario(spec, Start(s=before(m["in"], 8, 14), direction=1, speed=(4, 7)))

    return attempt(rng, draw)


@corner(
    "corkscrew",
    skills=("brake", "precision"),
    note="Laguna Seca's Corkscrew: a blind tight left that drops straight into a tighter right",
)
def corkscrew(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.7, 2.2)
        p = Path(width=w)
        p.straight(u(rng, 16, 22)).mark("brake")
        p.arc(t * u(rng, 60, 80), u(rng, 1.8, 2.5)).straight(u(rng, 0.0, 0.8) + 0.2)
        p.arc(-t * u(rng, 90, 120), tight(w, 1.1, 1.4, rng)).straight(u(rng, 8, 12))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["brake"], 8, 14), direction=1, speed=(3, 6)))

    return attempt(rng, draw)


@corner(
    "fast_then_tight",
    skills=("brake",),
    note="Two corners one way (Suzuka's Degner): a quick kink then a tight 90 straight after it",
)
def fast_then_tight(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.8, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 12, 18)).mark("in").arc(t * u(rng, 40, 60), u(rng, 5, 7))
        p.straight(u(rng, 2.5, 5)).arc(t * u(rng, 80, 100), tight(w, 1.3, 1.8, rng))
        p.straight(u(rng, 8, 12))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 6, 12), direction=1, speed=(3, 6)))

    return attempt(rng, draw)


@corner(
    "dirt_oval",
    skills=("drift", "speed"),
    note="Short dirt-track oval: flat out down the straights, slide the car round both ends",
)
def dirt_oval(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        r = u(rng, 2.5, 4.0)
        straight = u(rng, 12, 20)
        p = Path(width=u(rng, 2.4, 3.0))
        p.straight(straight).arc(t * 180, r).straight(straight)
        spec, _ = close(p, None, radius=r)  # the other end: the same 180 back to the start
        return scenario(spec, Start(direction=1, speed=(2, 5)), car="drifter")

    return attempt(rng, draw)


@corner(
    "kart_infield",
    skills=("precision", "brake"),
    note="Karting track infield: tight hairpins and 90s strung together by very short straights",
)
def kart_infield(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.5, 2.0)
        p = Path(width=w)
        p.straight(u(rng, 8, 12)).mark("in")
        t = side(rng)
        for _ in range(int(rng.integers(4, 6))):
            angle = float(rng.choice([90.0, 120.0, 150.0, 180.0]))
            p.arc(t * angle, tight(w, 1.2, 2.2, rng)).straight(u(rng, 2.0, 4.0))
            t = t if angle < 150 and rng.random() < 0.3 else -t
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 4, 8), direction=1, speed=(1, 3)))

    return attempt(rng, draw)


# --- rally -----------------------------------------------------------------------


@corner(
    "switchbacks",
    skills=("drift", "brake", "precision"),
    note="Mountain switchbacks (Stelvio, Col de Turini): a ladder of hairpins, alternating sides",
)
def switchbacks(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.4, 1.9)
        r = tight(w, 1.1, 1.4, rng)
        p = Path(width=w)
        p.straight(u(rng, 8, 12)).mark("in")
        for i in range(int(rng.integers(3, 6))):
            p.arc((t if i % 2 == 0 else -t) * 180, r).straight(u(rng, 4, 7))
        spec, m = close(p, rng)
        return scenario(
            spec, Start(s=before(m["in"], 3, 7), direction=1, speed=(1, 3)), car="drifter"
        )

    return attempt(rng, draw)


@corner(
    "square_junction",
    skills=("drift", "brake"),
    note="Rally stage through a village: a fast road ends in a square 90 at a narrow junction",
)
def square_junction(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.3, 1.7)
        p = Path(width=w)
        p.straight(u(rng, 18, 26)).mark("brake")
        p.arc(side(rng) * u(rng, 85, 95), tight(w, 1.0, 1.15, rng)).straight(u(rng, 8, 12))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(3, 6)), car="drifter")

    return attempt(rng, draw)


@corner(
    "acute_junction",
    skills=("drift", "brake"),
    note="Rally 'square plus': a junction turned back 135 deg on itself, tighter than a square",
)
def acute_junction(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.4, 1.8)
        p = Path(width=w)
        p.straight(u(rng, 16, 24)).mark("brake")
        p.arc(side(rng) * u(rng, 125, 145), tight(w, 1.0, 1.2, rng)).straight(u(rng, 8, 12))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(3, 6)), car="drifter")

    return attempt(rng, draw)


@corner(
    "gravel_pendulum_hairpin",
    skills=("drift",),
    note="Gravel hairpin taken with a Scandinavian flick: feint away, then swing the tail in",
)
def gravel_pendulum_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.8, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 14, 20)).mark("in").arc(-t * u(rng, 15, 25), u(rng, 3, 4.5))
        p.arc(t * u(rng, 165, 195), tight(w, 1.0, 1.25, rng))
        away(p, t, rng).straight(u(rng, 5, 8))
        spec, m = close(p, rng)
        return scenario(
            spec, Start(s=before(m["in"], 8, 14), direction=1, speed=(3, 6)), car="drifter"
        )

    return attempt(rng, draw)


@corner(
    "handbrake_hairpin",
    skills=("drift", "brake"),
    note="Hairpin at near the car's minimum radius after a long straight: pull the handbrake",
)
def handbrake_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.25, 1.5)
        p = Path(width=w)
        p.straight(u(rng, 20, 28)).mark("brake").arc(t * 180, tight(w, 1.0, 1.15, rng))
        away(p, t, rng).straight(u(rng, 6, 10))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(3, 7)), car="drifter")

    return attempt(rng, draw)


@corner(
    "mountain_pass",
    skills=("precision", "brake"),
    note="Narrow mountain road: an irregular run of blind bends of every radius and angle",
)
def mountain_pass(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.3, 1.7)
        p = Path(width=w)
        p.straight(u(rng, 6, 10)).mark("in")
        t = side(rng)
        for _ in range(int(rng.integers(5, 8))):
            p.arc(t * u(rng, 40, 150), u(rng, tight(w, 1.1), 5.0)).straight(u(rng, 0.5, 4))
            t = -t if rng.random() < 0.75 else t
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 2, 6), direction=1, speed=(1, 3)))

    return attempt(rng, draw)


@corner(
    "narrow_bridge",
    skills=("precision", "brake"),
    note="Single-lane bridge just after a bend: the road pinches to barely wider than the car",
)
def narrow_bridge(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.0, 2.6)
        narrow = u(rng, 0.8, 1.0)
        p = Path(width=w)
        p.straight(u(rng, 10, 14)).arc(side(rng) * u(rng, 45, 80), u(rng, 2.5, 4))
        p.straight(u(rng, 1.0, 2.5)).straight(u(rng, 0.8, 1.5), width=narrow).mark("bridge")
        p.straight(u(rng, 4, 7)).straight(u(rng, 0.8, 1.5), width=w).straight(u(rng, 4, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["bridge"], 10, 16), direction=1, speed=(2, 4)))

    return attempt(rng, draw)


# --- gymkhana --------------------------------------------------------------------


@corner(
    "pylon_spin",
    skills=("drift", "precision"),
    note="Gymkhana pylon spin: loop right round a cone, tighter than grip allows at speed",
)
def pylon_spin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.2, 1.4)
        a = u(rng, 15, 22)  # a flick away to open the neck of the loop
        p = Path(width=w)
        p.straight(u(rng, 12, 18)).mark("in").arc(-t * a, u(rng, 1.3, 1.8))
        p.arc(t * (180 + 2 * a), w * u(rng, 0.7, 0.8)).arc(-t * a, u(rng, 1.3, 1.8))
        p.straight(u(rng, 6, 10))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(2, 5)), car="drifter")

    return attempt(rng, draw)


@corner(
    "cone_slalom",
    skills=("precision", "drift"),
    note="Gymkhana slalom: weave through a line of cones, rotating the car at each one",
)
def cone_slalom(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.4, 1.8)
        a = u(rng, 70, 100)  # heading swing between cones
        r = u(rng, 1.4, 2.0)
        p = Path(width=w)
        p.straight(u(rng, 8, 12)).mark("in").arc(t * a / 2, r)
        for _ in range(int(rng.integers(5, 8))):
            t = -t
            p.arc(t * a, r)
        p.arc(-t * a / 2, r).straight(u(rng, 5, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 4, 8), direction=1, speed=(2, 4)))

    return attempt(rng, draw)


@corner(
    "box_180",
    skills=("drift", "brake", "precision"),
    note="Khana '180 into a box': charge into a narrow coned box, spin the car round, drive out",
)
def box_180(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.2, 2.8)
        box = u(rng, 1.1, 1.25)
        t = side(rng)
        p = Path(width=w)
        p.straight(u(rng, 10, 16)).straight(1.0, width=box).straight(u(rng, 2.0, 3.0)).mark("box")
        p.arc(t * 180, tight(box, 1.0, 1.05, rng)).straight(0.3).arc(-t * 90, u(rng, 1.5, 2.0))
        p.straight(1.0, width=w).straight(u(rng, 4, 8))
        spec, _ = close(p, rng)
        return scenario(spec, Start(s=(0.0, 0.05), direction=1, speed=(2, 5)), car="drifter")

    return attempt(rng, draw)


@corner(
    "drift_transition",
    skills=("drift", "speed"),
    note="Formula Drift course: fast initiation into a long sweeper, then a flick to the other way",
)
def drift_transition(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        p = Path(width=u(rng, 2.4, 3.0))
        p.straight(u(rng, 16, 22)).mark("in").arc(t * u(rng, 100, 140), u(rng, 3.5, 5.0))
        p.straight(u(rng, 0.5, 2.0)).arc(-t * u(rng, 80, 110), u(rng, 2.5, 3.5))
        p.straight(u(rng, 6, 10))
        spec, m = close(p, rng)
        return scenario(
            spec, Start(s=before(m["in"], 10, 16), direction=1, speed=(4, 7)), car="drifter"
        )

    return attempt(rng, draw)


# --- street ----------------------------------------------------------------------


@corner(
    "roundabout",
    skills=("precision",),
    note="Roundabout: deflect onto the ring, go round past one or more exits, peel off at yours",
)
def roundabout(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)  # -1 drives clockwise (left-hand traffic)
        d = u(rng, 35, 55)
        exit_angle = float(rng.choice([90.0, 180.0, 270.0]))  # first, second, third exit
        p = Path(width=u(rng, 1.4, 1.8))
        p.straight(u(rng, 8, 12)).mark("in").arc(-t * d, u(rng, 1.8, 2.4))
        p.arc(t * (exit_angle + 2 * d), u(rng, 2.6, 3.6)).arc(-t * d, u(rng, 1.8, 2.4))
        p.straight(u(rng, 6, 10))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 3, 7), direction=1, speed=(1, 3)))

    return attempt(rng, draw)


@corner(
    "city_blocks",
    skills=("precision", "brake"),
    note="Driving across town: right-angle turns at street junctions, one block apart",
)
def city_blocks(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 1.3, 1.8)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).mark("in")
        t = side(rng)
        for _ in range(int(rng.integers(3, 6))):
            p.arc(t * 90, tight(w, 1.1, 1.5, rng)).straight(u(rng, 3.5, 7))
            t = -t if rng.random() < 0.7 else t
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 2, 5), direction=1, speed=(1, 3)))

    return attempt(rng, draw)


@corner(
    "narrow_lane_uturn",
    skills=("reverse", "precision", "drift"),
    note="U-turn on a lane narrower than the turning circle: a three-point turn or handbrake spin",
)
def narrow_lane_uturn(rng: np.random.Generator) -> Scenario:
    # the drifter sweeps ~1.07 m at its outer front corner on full lock; the end of this lane
    # is at most ~1.0 m (w + 0.1) from the turn's centre: no way round forwards in one go
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 0.8, 0.9)
        p = Path(width=w)
        p.straight(u(rng, 8, 12)).mark("in").arc(t * 180, (w + 0.2) / 2)
        away(p, t, rng).straight(u(rng, 5, 8))
        spec, m = close(p, rng)
        return scenario(
            spec, Start(s=before(m["in"], 3, 6), direction=1, speed=(0, 1.5)), "drifter", 20.0
        )

    return attempt(rng, draw)


@corner(
    "narrow_alley_turn",
    skills=("precision", "reverse"),
    note="Right-angle turn between buildings in an alley barely wider than the car",
)
def narrow_alley_turn(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 0.85, 1.0)
        p = Path(width=w)
        p.straight(u(rng, 6, 10)).mark("in")
        p.arc(side(rng) * 90, tight(w, 1.0, 1.1, rng)).straight(u(rng, 4, 8))
        spec, m = close(p, rng)
        return scenario(
            spec, Start(s=before(m["in"], 2, 5), direction=1, speed=(0, 1.5)), stall=15.0
        )

    return attempt(rng, draw)


@corner(
    "double_lane_change",
    skills=("speed", "precision"),
    note="Moose test (ISO 3888 double lane change): swerve a lane over at speed and back again",
)
def double_lane_change(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        a = u(rng, 25, 35)
        offset = u(rng, 1.0, 1.4)  # one lane over
        r = offset / (2 * (1 - np.cos(np.radians(a))))
        p = Path(width=u(rng, 1.1, 1.35))
        p.straight(u(rng, 14, 20)).mark("in").arc(t * a, r).arc(-t * a, r)
        p.straight(u(rng, 1.0, 2.5)).arc(-t * a, r).arc(t * a, r).straight(u(rng, 8, 12))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 8, 14), direction=1, speed=(3, 6)))

    return attempt(rng, draw)


@corner(
    "motorway_off_ramp",
    skills=("brake",),
    note="Motorway off-ramp: peel off a fast road onto a loop that keeps tightening for 200 deg",
)
def motorway_off_ramp(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.5, 1.9)
        p = Path(width=w)
        p.straight(u(rng, 16, 22)).mark("off").arc(-t * u(rng, 15, 25), u(rng, 6, 9))
        p.curve([t * u(rng, 60, 75), t * u(rng, 60, 75), t * u(rng, 60, 75)],
                [u(rng, 4.5, 5.5), u(rng, 3.2, 4.0), u(rng, 2.3, 2.9)])  # fmt: skip
        p.straight(u(rng, 4, 8))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["off"], 8, 14), direction=1, speed=(4, 7)))

    return attempt(rng, draw)


@corner(
    "pit_lane_entry",
    skills=("brake", "precision"),
    note="Pit-lane entry: dive off the racing line at speed into a narrow, kinked lane",
)
def pit_lane_entry(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        lane = u(rng, 1.0, 1.25)
        a = u(rng, 25, 40)
        w = u(rng, 2.6, 3.0)
        p = Path(width=w)
        p.straight(u(rng, 16, 22)).mark("in").arc(t * a, u(rng, 2.5, 3.5), width=lane)
        p.arc(-t * a, u(rng, 2.5, 3.5)).straight(u(rng, 8, 12))
        p.arc(-t * a / 2, u(rng, 3, 4)).arc(t * a / 2, u(rng, 3, 4), width=w)  # rejoin
        p.straight(u(rng, 2, 4))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 8, 14), direction=1, speed=(4, 7)))

    return attempt(rng, draw)


@corner(
    "pinched_apex",
    skills=("precision",),
    note="A corner with a parked van at the apex: the road pinches just where the line wants to go",
)
def pinched_apex(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        t = side(rng)
        w = u(rng, 1.8, 2.4)
        pinch = u(rng, 0.9, 1.1)
        r = u(rng, 2.0, 3.0)
        a = u(rng, 80, 110)
        p = Path(width=w)
        p.straight(u(rng, 10, 14)).mark("in").arc(t * a * 0.35, r).arc(t * a * 0.1, r, width=pinch)
        p.arc(t * a * 0.1, r).arc(t * a * 0.1, r, width=w).arc(t * a * 0.35, r)
        p.straight(u(rng, 6, 10))
        spec, m = close(p, rng)
        return scenario(spec, Start(s=before(m["in"], 5, 9), direction=1, speed=(2, 4)))

    return attempt(rng, draw)
