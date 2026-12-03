"""Scenario families: grip, surface and weather (see the package docstring and build.py).

Each family stands for a situation where the road itself changes how the car behaves: rally
surfaces (gravel, mud, sand, snow, ice), weather (rain, standing water, frost, a drying line)
and hazards (oil, diesel, wet paint, leaves, gravel washed across). Patches are painted along
the drawn part of the lap with `paint`: a row of overlapping circles a set distance off the
centre line. A patch's grip fades back to 1 at its edge, so painted areas overlap heavily and
the factor at the centres is a little lower than the surface's own (dry tarmac is 1; wet
~0.7, gravel ~0.6, mud ~0.45, snow ~0.35, ice ~0.15).

Where the surface is loose or frozen and the corners tight, the car is the drifter: rotating it
with the handbrake or a flick is the quicker way round, braking to a crawl the slower one.
"""

from __future__ import annotations

import math

import numpy as np

from sdc.sim.track import TrackSpec

from . import Scenario, Start, family
from .build import Mark, Path, attempt, side, u

Patch = tuple[float, float, float, float]

# grip factors at a patch's centre, as (low, high) ranges to draw from
WET = (0.62, 0.75)
GRAVEL = (0.5, 0.65)
MUD = (0.4, 0.5)
SAND = (0.45, 0.6)
SNOW = (0.3, 0.4)
ICE = (0.12, 0.2)
OIL = (0.12, 0.25)


class _Line:
    """The closed centre line of a built track, to find points by distance along the lap."""

    def __init__(self, spec: TrackSpec):
        self.points = np.asarray(spec.centerline, dtype=np.float64)
        self.widths = np.asarray(spec.width, dtype=np.float64)
        loop = np.vstack([self.points, self.points[:1]])
        steps = np.hypot(*np.diff(loop, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(steps)])
        self.length = float(self.s[-1])

    def at(self, s: float, offset: float = 0.0) -> tuple[float, float, float]:
        """(x, y, heading) at `s` metres along the lap, `offset` half-widths to the left."""
        s = s % self.length
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        i = min(max(i, 0), len(self.points) - 1)
        a, b = self.points[i], self.points[(i + 1) % len(self.points)]
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        x, y = a + (b - a) * f
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        half = float(self.widths[i]) / 2
        return (
            float(x - math.sin(heading) * offset * half),
            float(y + math.cos(heading) * offset * half),
            heading,
        )


def paint(
    line: _Line,
    s0: float,
    s1: float,
    grip: float,
    radius: float,
    offset: float = 0.0,
    step: float | None = None,
) -> list[Patch]:
    """Circles of `radius` every `step` metres (default: half the radius) from `s0` to `s1`
    along the lap, `offset` half-widths left of the centre line (negative: right)."""
    step = radius * 0.5 if step is None else step
    n = round(abs(s1 - s0) / step)
    rows: list[Patch] = []
    for i in range(n + 1):
        x, y, _ = line.at(s0 + (s1 - s0) * i / max(n, 1), offset)
        rows.append((x, y, radius, grip))
    return rows


def cover(line: _Line, s0: float, s1: float, grip: float) -> list[Patch]:
    """The whole width of the road from `s0` to `s1`, edge to edge."""
    half = float(np.max(line.widths)) / 2
    return paint(line, s0, s1, grip, radius=half * 2.2, step=half * 0.9)


def g(rng: np.random.Generator, surface: tuple[float, float]) -> float:
    return u(rng, *surface)


def run_up(m: Mark, before: float = 0.02) -> tuple[float, float]:
    """A start just before a mark, as a lap fraction range."""
    return (max(m.fraction - before, 0.0), m.fraction)


# --------------------------------------------------------------------- rain and water


@family(
    "wet_braking_zone",
    skills=("brake", "grip"),
    note="Rain on the braking zone of a fast straight into a tight bend: brake earlier, softer",
)
def wet_braking_zone(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 1.8, 2.4))
        p.straight(u(rng, 8, 12)).mark("wet").straight(u(rng, 7, 11)).mark("turn")
        p.arc(turn * u(rng, 100, 140), u(rng, 1.8, 2.6)).straight(u(rng, 4, 7))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["wet"].s, m["turn"].s + 1.0, g(rng, WET))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 5.0)))

    return attempt(rng, draw)


@family(
    "puddle_mid_corner",
    skills=("grip", "precision"),
    note="A deep puddle mid-corner aquaplanes the tyres: steer round it or cross it straight",
)
def puddle_mid_corner(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 8, 14)).mark("in")
        p.arc(turn * u(rng, 40, 60), u(rng, 4, 6)).mark("mid")
        p.arc(turn * u(rng, 40, 60), u(rng, 4, 6)).straight(u(rng, 4, 8))
        spec, m = p.close(rng)
        x, y, _ = _Line(spec).at(m["mid"].s, turn * u(rng, -0.5, 0.6))
        puddle = (x, y, u(rng, 0.8, 1.2), u(rng, 0.12, 0.25))
        return Scenario("", spec, [puddle], Start(s=run_up(m["in"], 0.06), direction=1,
                                                  speed=(3.0, 5.0)))  # fmt: skip

    return attempt(rng, draw)


@family(
    "drying_line",
    skills=("grip", "precision"),
    note="A drying track after rain: a dry line down the middle of the esses, wet either side",
)
def drying_line(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 2.6, 3.2)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).mark("a")
        for k in range(3):
            p.arc(turn * (-1) ** k * u(rng, 50, 80), u(rng, 3.5, 5))
        p.straight(u(rng, 3, 5)).mark("b")
        spec, m = p.close(rng)
        line, grip = _Line(spec), g(rng, WET) - 0.1
        patches = [
            *paint(line, m["a"].s, m["b"].s, grip, 0.9, offset=0.75, step=0.8),
            *paint(line, m["a"].s, m["b"].s, grip, 0.9, offset=-0.75, step=0.8),
        ]
        return Scenario("", spec, patches, Start(s=run_up(m["a"]), direction=1))

    return attempt(rng, draw)


@family(
    "split_mu_braking",
    skills=("brake", "grip"),
    note="Hard braking with one side on a wet painted shoulder: the car pulls; keep it straight",
)
def split_mu_braking(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, slick = side(rng), side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 8, 12)).mark("brake").straight(u(rng, 7, 10)).mark("turn")
        p.arc(turn * u(rng, 80, 120), u(rng, 2.0, 3.0)).straight(u(rng, 4, 7))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = paint(line, m["brake"].s, m["turn"].s, u(rng, 0.25, 0.4), 0.6, slick * 0.6)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(3.0, 6.0)))

    return attempt(rng, draw)


@family(
    "gutter_water",
    skills=("grip", "precision"),
    note="Rain drains to one side of the road: the inside of one bend, the outside of the next",
)
def gutter_water(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, gutter = side(rng), side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 3, 5)).mark("a")
        for k in range(4):
            p.arc(turn * (-1) ** k * u(rng, 60, 90), u(rng, 2.8, 4)).straight(u(rng, 1, 3))
        p.mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = paint(line, m["a"].s, m["b"].s, u(rng, 0.45, 0.6), 0.9, gutter * 0.7, 0.8)
        return Scenario("", spec, patches, Start(s=run_up(m["a"]), direction=1))

    return attempt(rng, draw)


@family(
    "water_across_straight",
    skills=("speed", "grip"),
    note="A stream runs across a fast straight: aquaplaning at speed; hold the wheel straight",
)
def water_across_straight(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 12, 18)).mark("water").straight(u(rng, 8, 12))
        p.arc(turn * u(rng, 60, 90), u(rng, 3, 5)).straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        grip = u(rng, 0.08, 0.2)
        patches = [
            *paint(line, m["water"].s, m["water"].s + u(rng, 0.8, 2.0), grip, 0.8, 0.5),
            *paint(line, m["water"].s, m["water"].s + u(rng, 0.8, 2.0), grip, 0.8, -0.5),
        ]
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(4.0, 7.0)))

    return attempt(rng, draw)


@family(
    "wet_fast_sweeper",
    skills=("speed", "grip", "drift"),
    note="A long fast sweeper in the rain: lift mid-corner and the rear steps out; stay smooth",
)
def wet_fast_sweeper(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 8, 12)).mark("in")
        p.arc(turn * u(rng, 120, 180), u(rng, 6, 9)).mark("out").straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["in"].s - 2.0, m["out"].s + 1.0, g(rng, WET) - 0.08)
        return Scenario("", spec, patches, Start(s=run_up(m["in"], 0.06), direction=1,
                                                  speed=(4.0, 6.5)))  # fmt: skip

    return attempt(rng, draw)


@family(
    "local_shower",
    skills=("grip",),
    note="A shower over one part of the circuit only: some corners wet, the rest still dry",
)
def local_shower(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.0, 2.6))
        for _ in range(3):
            p.straight(u(rng, 3, 7)).arc(side(rng) * u(rng, 40, 100), u(rng, 3, 5))
        spec, _ = p.close(rng)
        line = _Line(spec)
        clouds = []
        for _ in range(int(rng.integers(1, 3))):
            x, y, _ = line.at(u(rng, 0, line.length))
            clouds.append((x, y, u(rng, 5, 9), u(rng, 0.45, 0.6)))
        return Scenario("", spec, clouds)

    return attempt(rng, draw)


# --------------------------------------------------------------------- hazards


@family(
    "oil_at_apex",
    skills=("grip", "precision"),
    note="An oil spill at the apex of a bend: take a wider line or cross it without steering",
)
def oil_at_apex(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        r = u(rng, 3, 4.5)
        p = Path(width=u(rng, 2.4, 3.0))
        p.straight(u(rng, 8, 12)).mark("in")
        p.arc(turn * u(rng, 45, 60), r).mark("apex").arc(turn * u(rng, 45, 60), r)
        p.straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        x, y, _ = _Line(spec).at(m["apex"].s, turn * u(rng, 0.3, 0.6))
        oil = (x, y, u(rng, 0.6, 0.9), g(rng, OIL))
        return Scenario("", spec, [oil], Start(s=run_up(m["in"], 0.06), direction=1,
                                               speed=(2.0, 4.0)))  # fmt: skip

    return attempt(rng, draw)


@family(
    "diesel_trail",
    skills=("grip", "precision"),
    note="A lorry leaked diesel through the bends: a thin slick trail weaving across the lane",
)
def diesel_trail(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.4, 3.0))
        p.straight(u(rng, 3, 5)).mark("a")
        for k in range(3):
            p.arc(turn * (-1) ** k * u(rng, 50, 80), u(rng, 3, 4.5)).straight(u(rng, 1, 3))
        p.mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        grip, wave, phase = g(rng, OIL), u(rng, 5, 9), u(rng, 0, 2 * math.pi)
        patches: list[Patch] = []
        s = m["a"].s
        while s < m["b"].s:
            off = 0.7 * math.sin(2 * math.pi * (s - m["a"].s) / wave + phase)
            patches += paint(line, s, s, grip, 0.35, off)
            s += 0.45
        return Scenario("", spec, patches, Start(s=run_up(m["a"]), direction=1))

    return attempt(rng, draw)


@family(
    "zebra_crossing_braking",
    skills=("brake", "grip"),
    note="Braking for a town junction over wet painted stripes and a manhole cover",
)
def zebra_crossing_braking(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 8, 12)).mark("stripes").straight(u(rng, 5, 7)).mark("turn")
        p.arc(turn * 90, u(rng, 1.8, 2.5)).straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        line = _Line(spec)
        paint_grip = u(rng, 0.35, 0.5)
        patches: list[Patch] = []
        for k in range(int(rng.integers(4, 7))):  # stripes across the lane
            s = m["stripes"].s + 0.6 * k
            for off in (-0.66, 0.0, 0.66):
                patches += paint(line, s, s, paint_grip, 0.35, off)
        for _ in range(int(rng.integers(1, 3))):  # manhole covers
            s = u(rng, m["stripes"].s + 3.5, m["turn"].s)
            patches += paint(line, s, s, u(rng, 0.3, 0.45), 0.35, u(rng, -0.6, 0.6))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 4.0)))

    return attempt(rng, draw)


@family(
    "wet_kerbs",
    skills=("grip", "precision"),
    note="Wet painted kerbs on the inside of the corners: clip them at the apex and the car slides",
)
def wet_kerbs(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 6, 9))
        p.mark("a1").arc(turn * u(rng, 70, 100), u(rng, 3, 4)).mark("b1")
        p.straight(u(rng, 4, 7))
        p.mark("a2").arc(-turn * u(rng, 70, 100), u(rng, 3, 4)).mark("b2")
        p.straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line, grip = _Line(spec), u(rng, 0.25, 0.4)
        patches = [
            *paint(line, m["a1"].s, m["b1"].s, grip, 0.35, turn * 0.9, step=0.4),
            *paint(line, m["a2"].s, m["b2"].s, grip, 0.35, -turn * 0.9, step=0.4),
        ]
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(1.0, 3.0)))

    return attempt(rng, draw)


@family(
    "leaves_on_sweeper",
    skills=("grip",),
    note="Autumn: wet leaves scattered over a tree-lined sweeper, a slippery spot here and there",
)
def leaves_on_sweeper(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 5, 8)).mark("a")
        p.arc(turn * u(rng, 50, 80), u(rng, 5, 7)).arc(-turn * u(rng, 30, 60), u(rng, 5, 8))
        p.straight(u(rng, 3, 5)).mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches: list[Patch] = []
        for _ in range(int(rng.integers(12, 22))):
            s = u(rng, m["a"].s, m["b"].s)
            patches += paint(line, s, s, u(rng, 0.35, 0.6), u(rng, 0.3, 0.7), u(rng, -0.9, 0.9))
        return Scenario("", spec, patches, Start(s=run_up(m["a"]), direction=1,
                                                  speed=(2.0, 4.0)))  # fmt: skip

    return attempt(rng, draw)


@family(
    "gravel_on_exit",
    skills=("grip",),
    note="Gravel washed onto the outside of a corner exit: feed the power in gently, keep it tight",
)
def gravel_on_exit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 6, 10)).mark("in")
        p.arc(turn * u(rng, 80, 120), u(rng, 2.5, 3.5)).mark("exit")
        p.straight(u(rng, 8, 12))
        spec, m = p.close(rng)
        line, s = _Line(spec), m["exit"].s
        patches = paint(line, s - 1.5, s + u(rng, 3, 5), g(rng, GRAVEL), 0.8, -turn * 0.55)
        return Scenario("", spec, patches, Start(s=run_up(m["in"], 0.05), direction=1))

    return attempt(rng, draw)


@family(
    "gravel_verge",
    skills=("grip", "precision"),
    note="A fast bend with a loose gravel verge on the outside: run wide and the grip is gone",
)
def gravel_verge(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.6, 3.2))
        p.straight(u(rng, 10, 14)).mark("in")
        p.arc(turn * u(rng, 90, 140), u(rng, 4, 6)).mark("out").straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = paint(line, m["in"].s + 1, m["out"].s + 3, u(rng, 0.4, 0.55), 0.6, -turn)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(3.0, 5.0)))

    return attempt(rng, draw)


@family(
    "slippery_launch",
    skills=("speed", "grip"),
    note="Pulling away from a wet painted grid box: too much throttle and the wheels just spin",
)
def slippery_launch(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 3, 4)).mark("box").straight(u(rng, 12, 18))
        p.arc(turn * u(rng, 60, 100), u(rng, 3, 5)).straight(u(rng, 3, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, 0.0, m["box"].s + 0.5, u(rng, 0.2, 0.4))
        return Scenario("", spec, patches, Start(s=(0.0, 0.005), direction=1))

    return attempt(rng, draw)


# --------------------------------------------------------------------- frost and ice


@family(
    "bridge_black_ice",
    skills=("grip", "speed", "brake"),
    note="Black ice on a narrow bridge after a fast straight, a bend just beyond: brake before it",
)
def bridge_black_ice(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 2.2, 2.8)
        p = Path(width=w)
        p.straight(u(rng, 12, 18)).straight(1.0, width=w * 0.7).mark("on")
        p.straight(u(rng, 4, 6)).mark("off").straight(1.0, width=w).straight(u(rng, 1.5, 3))
        p.arc(turn * u(rng, 60, 100), u(rng, 2.5, 3.5)).straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = paint(line, m["on"].s - 0.5, m["off"].s + 0.5, g(rng, ICE), 1.0, step=0.5)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(4.0, 7.0)))

    return attempt(rng, draw)


@family(
    "frost_in_shade",
    skills=("grip",),
    note="A long bend half in sun, half in shade where the frost stays: grip goes mid-corner",
)
def frost_in_shade(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        r = u(rng, 3.5, 5)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 8, 12)).mark("in")
        p.arc(turn * u(rng, 60, 80), r).mark("shade").arc(turn * u(rng, 60, 90), r).mark("out")
        p.straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["shade"].s + 1.0, m["out"].s + 2.0, u(rng, 0.2, 0.3))
        return Scenario("", spec, patches, Start(s=run_up(m["in"], 0.06), direction=1,
                                                  speed=(2.0, 4.0)))  # fmt: skip

    return attempt(rng, draw)


@family(
    "frosty_turn_in",
    skills=("brake", "grip"),
    note="Frost at the turn-in of a dry corner: trail-brake there and the front washes out",
)
def frosty_turn_in(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 12, 16)).mark("turn")
        p.arc(turn * u(rng, 80, 110), u(rng, 2.5, 3.5)).straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        line, s = _Line(spec), m["turn"].s
        patches = paint(line, s - 1.5, s + 1.5, g(rng, ICE), 1.0, -turn * 0.3)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(3.0, 6.0)))

    return attempt(rng, draw)


@family(
    "sunlit_apex",
    skills=("grip", "drift"),
    note="An icy corner where only the apex is sunlit and dry: brake and rotate on that one spot",
)
def sunlit_apex(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        r = u(rng, 2.0, 3.0)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 8, 12)).mark("in")
        p.arc(turn * u(rng, 60, 75), r).mark("apex").arc(turn * u(rng, 60, 75), r).mark("out")
        p.straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line, ice = _Line(spec), g(rng, SNOW) - 0.1
        dry = u(rng, 1.2, 1.8)  # metres either side of the apex
        patches = [
            *cover(line, m["in"].s - 6, m["apex"].s - dry - 1.5, ice),
            *cover(line, m["apex"].s + dry + 1.5, m["out"].s + 3, ice),
            *paint(line, m["apex"].s - dry, m["apex"].s + dry, ice, 0.6, -turn * 0.7),
        ]
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 4.0)),
                        car="drifter")  # fmt: skip

    return attempt(rng, draw)


@family(
    "frozen_hairpin",
    skills=("drift", "brake", "grip"),
    note="A dry road into a hairpin glazed with ice: scrub speed on the dry, pivot on the ice",
)
def frozen_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 2.0, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 14, 20)).mark("turn")
        p.arc(turn * u(rng, 160, 180), u(rng, w / 2 + 0.2, 1.8)).mark("out").straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["turn"].s - u(rng, 0.5, 2.5), m["out"].s + 1.5, g(rng, ICE))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 5.0)),
                        car="drifter")  # fmt: skip

    return attempt(rng, draw)


@family(
    "ice_skid_pad",
    skills=("drift", "grip"),
    note="Winter driving school: a polished ice circle; hold a steady drift lap after lap",
)
def ice_skid_pad(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.4, 3.0))
        p.arc(side(rng) * 360, u(rng, 3.5, 5.5))
        spec, _ = p._finish("scenario")  # already a loop: no return leg
        line = _Line(spec)
        patches = paint(line, 0.0, line.length, g(rng, ICE), 1.6, step=1.0)
        return Scenario("", spec, patches, Start(direction=1, speed=(0.0, 3.0)), car="drifter")

    return attempt(rng, draw)


@family(
    "ice_racing_oval",
    skills=("drift", "speed", "grip"),
    note="Ice racing on a frozen-lake oval: sideways through both ends, flat out on the straights",
)
def ice_racing_oval(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, r, straight = side(rng), u(rng, 3, 5), u(rng, 12, 20)
        p = Path(width=u(rng, 2.6, 3.4))
        p.straight(straight).arc(turn * 180, r).straight(straight).arc(turn * 180, r)
        spec, _ = p._finish("scenario")  # already a loop: no return leg
        line = _Line(spec)
        patches = paint(line, 0.0, line.length, g(rng, ICE), 2.0, step=1.6)
        return Scenario("", spec, patches, Start(direction=1, speed=(0.0, 4.0)), car="drifter")

    return attempt(rng, draw)


@family(
    "frozen_lake_slalom",
    skills=("drift", "grip"),
    note="A slalom on lake ice: swing the car pendulum-style from one drift into the next",
)
def frozen_lake_slalom(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.6, 3.2))
        p.straight(u(rng, 6, 9)).mark("a")
        n = int(rng.integers(5, 8))
        p.arc(turn * u(rng, 30, 45), u(rng, 2.5, 3.5))
        for k in range(1, n):
            p.arc(turn * (-1) ** k * u(rng, 70, 90), u(rng, 2.5, 3.5))
        p.straight(u(rng, 3, 5)).mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["a"].s - 3, m["b"].s, g(rng, ICE))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(1.0, 3.0)),
                        car="drifter")  # fmt: skip

    return attempt(rng, draw)


# --------------------------------------------------------------------- snow


@family(
    "scandinavian_flick",
    skills=("drift", "grip"),
    note="A snowy S into a hairpin: flick away, then back, and the swing carries the car round",
)
def scandinavian_flick(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 2.0, 2.6)
        p = Path(width=w)
        p.straight(u(rng, 12, 16)).mark("flick")
        p.arc(-turn * u(rng, 30, 45), u(rng, 3, 4.5))
        p.arc(turn * u(rng, 170, 200), u(rng, w / 2 + 0.2, 2.0)).mark("out")
        p.straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["flick"].s - 5, m["out"].s + 3, g(rng, SNOW))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 5.0)),
                        car="drifter")  # fmt: skip

    return attempt(rng, draw)


@family(
    "snowy_switchbacks",
    skills=("drift", "grip"),
    note="A mountain pass in snow: hairpin after hairpin linked by short straights",
)
def snowy_switchbacks(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        r = u(rng, 1.8, 2.3)
        p = Path(width=u(rng, 1.8, 2.2))
        p.straight(u(rng, 6, 9)).mark("a")
        for k in range(3):
            p.arc(turn * (-1) ** k * 180, r).straight(u(rng, 6, 9))
        p.mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["a"].s - 3, m["b"].s, g(rng, SNOW))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1), car="drifter")

    return attempt(rng, draw)


@family(
    "snow_tightening_bend",
    skills=("drift", "grip"),
    note="A snowy bend that tightens: commit to a drift early and tighten it with the throttle",
)
def snow_tightening_bend(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 10, 14)).mark("in")
        p.curve([turn * u(rng, 45, 60)] * 3, [u(rng, 5, 6), u(rng, 3.2, 4), u(rng, 1.8, 2.3)])
        p.mark("out").straight(u(rng, 5, 7))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["in"].s - 4, m["out"].s + 3, g(rng, SNOW))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 5.0)),
                        car="drifter")  # fmt: skip

    return attempt(rng, draw)


@family(
    "cleared_inside_line",
    skills=("grip", "precision"),
    note="Snow ploughed off the inside of a long bend only: the outside half is still snow",
)
def cleared_inside_line(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.6, 3.2))
        p.straight(u(rng, 6, 9)).mark("in")
        p.arc(turn * u(rng, 120, 170), u(rng, 3.5, 5)).mark("out").straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = paint(line, m["in"].s - 3, m["out"].s + 3, g(rng, SNOW), 0.9, -turn * 0.6, 0.8)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 4.0)))

    return attempt(rng, draw)


# --------------------------------------------------------------------- rally surfaces


@family(
    "tarmac_to_gravel_stage",
    skills=("grip", "speed"),
    note="A mixed rally stage: tarmac bends, then a gravel section, then tarmac again",
)
def tarmac_to_gravel_stage(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 5, 8)).arc(turn * u(rng, 60, 90), u(rng, 3, 4)).straight(u(rng, 3, 5))
        p.mark("gravel")
        p.arc(-turn * u(rng, 60, 90), u(rng, 3, 4)).straight(u(rng, 3, 5))
        p.arc(turn * u(rng, 60, 90), u(rng, 3, 4)).straight(2.0).mark("tarmac")
        p.straight(u(rng, 3, 5)).arc(-turn * u(rng, 40, 70), u(rng, 3, 4))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["gravel"].s, m["tarmac"].s, g(rng, GRAVEL))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1))

    return attempt(rng, draw)


@family(
    "muddy_esses",
    skills=("drift", "grip"),
    note="Forest rally in the wet: tight esses in deep mud; the car slides however you drive it",
)
def muddy_esses(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 1.8, 2.3))
        p.straight(u(rng, 6, 9)).mark("a")
        for k in range(4):
            p.arc(turn * (-1) ** k * u(rng, 80, 110), u(rng, 1.6, 2.4)).straight(u(rng, 1.5, 3))
        p.mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["a"].s - 2, m["b"].s + 1, g(rng, MUD))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1), car="drifter")

    return attempt(rng, draw)


@family(
    "gravel_square_corners",
    skills=("drift", "precision", "grip"),
    note="A town rally stage on gravel: square junction turns; handbrake round each one",
)
def gravel_square_corners(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        w = u(rng, 1.8, 2.2)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).mark("a")
        for k in (1, -1, 1, 1):
            p.arc(turn * k * 90, u(rng, w / 2 + 0.2, 1.6)).straight(u(rng, 5, 8))
        p.mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["a"].s - 3, m["b"].s, g(rng, GRAVEL))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1), car="drifter")

    return attempt(rng, draw)


@family(
    "sand_across_road",
    skills=("speed", "grip"),
    note="A fast desert road with sand blown across it in bands: each one slides the car a little",
)
def sand_across_road(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 5, 7)).mark("a")
        p.arc(turn * u(rng, 15, 30), u(rng, 8, 12)).straight(u(rng, 6, 9))
        p.arc(-turn * u(rng, 15, 30), u(rng, 8, 12)).straight(u(rng, 4, 6)).mark("b")
        spec, m = p.close(rng)
        line = _Line(spec)
        patches: list[Patch] = []
        skew = u(rng, -1.5, 1.5)  # metres the band drifts along the road across its width
        for _ in range(int(rng.integers(3, 6))):
            s = u(rng, m["a"].s, m["b"].s)
            for off in (-0.8, -0.27, 0.27, 0.8):
                patches += paint(line, s + skew * off, s + skew * off, g(rng, SAND), 0.6, off)
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(4.0, 7.0)))

    return attempt(rng, draw)


@family(
    "wet_cobbled_chicane",
    skills=("grip", "precision"),
    note="An old-town chicane on wet cobblestones: slippery everywhere, change direction gently",
)
def wet_cobbled_chicane(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4))
        p.straight(u(rng, 8, 12)).mark("a")
        a, r = u(rng, 50, 70), u(rng, 2.0, 2.6)
        p.arc(turn * a, r).straight(u(rng, 0.5, 1.5)).arc(-turn * 2 * a, r)
        p.straight(u(rng, 0.5, 1.5)).arc(turn * a, r).mark("b").straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        line = _Line(spec)
        patches = cover(line, m["a"].s - 2, m["b"].s + 2, u(rng, 0.45, 0.6))
        return Scenario("", spec, patches, Start(s=(0.0, 0.03), direction=1, speed=(2.0, 4.0)))

    return attempt(rng, draw)
