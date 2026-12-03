"""Scenario families: car faults, failing sensors and demanding situations.

Each family pairs a fault with the stretch of road where it matters most: a puncture on a
fast sweeper, brake fade at the bottom of a long straight into a hairpin, LiDAR blinded in a
narrow tunnel. The car starts near the beginning of the drawn part (`go`), so a fault with
an early onset (`onset`, in seconds of the default episode) sets in where it bites. The
faults are `DisturbanceSettings` fields; the policy never sees them and has to infer them
from how the car responds. A few families are demanding situations without a fault: an
emergency lane change, the moose test, a roadworks contraflow.

The car is 1:10 scale (0.9 m long, 0.5 m wide, 8 m/s top speed); the geometry is in metres.
"""

from __future__ import annotations

import math

import numpy as np

from sdc.sim.track import TrackSpec, find_problems

from . import Scenario, Start, family
from .build import BuildError, Mark, Path, attempt, dubins, side, u

EPISODE = 60.0  # the default `episode_seconds`: onsets are given in seconds of it

Patch = tuple[float, float, float, float]


def onset(lo: float, hi: float) -> tuple[float, float]:
    """When a fault sets in, `lo`..`hi` seconds into the episode, as `start` fractions."""
    return (lo / EPISODE, hi / EPISODE)


def go(speed: tuple[float, float] = (2.0, 4.0)) -> Start:
    """Start at the beginning of the drawn part, driving into it."""
    return Start(s=(0.0, 0.01), direction=1, speed=speed)


def patch(rng: np.random.Generator, at: Mark | tuple[float, float], r: tuple[float, float],
          grip: tuple[float, float]) -> Patch:  # fmt: skip
    x, y = at.xy if isinstance(at, Mark) else at
    return (float(x), float(y), u(rng, *r), u(rng, *grip))


def middle(a: Mark, b: Mark) -> tuple[float, float]:
    return ((a.xy[0] + b.xy[0]) / 2, (a.xy[1] + b.xy[1]) / 2)


def lane_change(p: Path, offset: float, length: float) -> Path:
    """Move sideways by `offset` (left positive) over `length` metres ahead: two arcs."""
    a = 2 * math.atan2(abs(offset), length)
    r = length / (2 * math.sin(a))
    if r < p.width / 2 + 0.2:
        raise BuildError("lane change too sharp for the width")
    turn = math.copysign(math.degrees(a), offset)
    return p.arc(turn, r).arc(-turn, r)


def make(spec: TrackSpec, **kw: object) -> Scenario:
    return Scenario(family="", track=spec, **kw)  # type: ignore[arg-type]


# --- steering pull: punctures, crosswind, bent steering ---------------------------------


@family(
    "puncture_fast_sweeper",
    skills=("fault", "speed"),
    note="A front tyre punctures entering a long fast sweeper: the car pulls mid-corner",
)
def puncture_fast_sweeper(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.0, 2.4))
        p.straight(u(rng, 8, 12)).arc(side(rng) * u(rng, 140, 200), u(rng, 6, 9))
        p.straight(u(rng, 4, 8))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            disturbances={"pull": 1.0, "pull_size": (0.12, 0.25), "start": onset(1.5, 3.0)},
        )

    return attempt(rng, draw)


@family(
    "slow_puncture_oval",
    skills=("fault", "speed"),
    note="A slow puncture on a fast oval: a slight pull that sets in some laps in",
)
def slow_puncture_oval(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.6))
        p.straight(u(rng, 14, 20)).arc(turn * 180, u(rng, 4, 6)).straight(u(rng, 10, 16))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=Start(s=(0.0, 1.0), direction=1, speed=(2.0, 5.0)),
            disturbances={"pull": 1.0, "pull_size": (0.03, 0.08), "start": onset(10, 35)},
        )

    return attempt(rng, draw)


@family(
    "crosswind_bridge",
    skills=("fault", "precision", "speed"),
    note="A gust of crosswind halfway across a long, narrow, exposed bridge",
)
def crosswind_bridge(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.0, 2.4)
        p = Path(width=w)
        p.straight(u(rng, 4, 6)).straight(u(rng, 2, 3), width=u(rng, 1.3, 1.6))
        p.straight(u(rng, 10, 16)).straight(u(rng, 2, 3), width=w)
        p.arc(side(rng) * u(rng, 60, 100), u(rng, 3, 5))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            disturbances={"pull": 1.0, "pull_size": (0.1, 0.22), "start": onset(1.8, 3.5)},
        )

    return attempt(rng, draw)


@family(
    "kerb_strike_mid_corner",
    skills=("fault", "precision"),
    note="Clipping a kerb mid-way round a long carousel bends a track rod: a sudden pull",
)
def kerb_strike_mid_corner(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 1.8, 2.2))
        p.straight(u(rng, 5, 8)).arc(side(rng) * u(rng, 170, 210), u(rng, 2.6, 3.4))
        p.straight(u(rng, 4, 7))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((2.5, 4.0)),
            disturbances={"pull": 1.0, "pull_size": (0.15, 0.3), "start": onset(2.5, 4.0)},
        )

    return attempt(rng, draw)


@family(
    "blowout_at_speed",
    skills=("fault", "speed"),
    note="A tyre blows out at top speed on a long straight: a violent pull to hold and slow",
)
def blowout_at_speed(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.2, 2.8))
        p.straight(u(rng, 25, 32)).arc(side(rng) * u(rng, 90, 150), u(rng, 3, 4.5))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((5.0, 7.0)),
            disturbances={"pull": 1.0, "pull_size": (0.3, 0.45), "start": onset(1.0, 2.5)},
        )

    return attempt(rng, draw)


@family(
    "puncture_on_gravel",
    skills=("fault", "grip"),
    note="A puncture on a gravel corner: the pull and the loose surface together",
)
def puncture_on_gravel(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.0, 2.4))
        p.straight(u(rng, 8, 12)).mark("in")
        p.arc(side(rng) * u(rng, 90, 140), u(rng, 3, 4)).mark("out").straight(u(rng, 4, 7))
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[patch(rng, middle(m["in"], m["out"]), (3.0, 4.0), (0.55, 0.65))],
            start=go((2.5, 4.0)),
            disturbances={"pull": 1.0, "pull_size": (0.1, 0.22), "start": onset(1.5, 3.0)},
        )

    return attempt(rng, draw)


@family(
    "toll_booth_pull",
    skills=("fault", "precision"),
    note="Steering knocked out of alignment just before a narrow toll-booth gate",
)
def toll_booth_pull(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.0, 2.6)
        p = Path(width=w)
        p.straight(u(rng, 6, 9)).straight(u(rng, 2, 3), width=u(rng, 1.0, 1.2))
        p.straight(u(rng, 1.2, 2.0)).straight(u(rng, 2, 3), width=w).straight(u(rng, 3, 5))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((1.5, 3.0)),
            disturbances={"pull": 1.0, "pull_size": (0.08, 0.2), "start": onset(0.5, 1.8)},
        )

    return attempt(rng, draw)


# --- steering and throttle response ------------------------------------------------------


@family(
    "worn_steering_mountain",
    skills=("fault", "precision"),
    note="Worn steering (it turns less than asked) on a narrow, twisty mountain road",
)
def worn_steering_mountain(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 1.6, 2.0)).straight(3)
        for i in range(int(rng.integers(4, 7))):
            p.arc(turn * (-1) ** i * u(rng, 70, 120), u(rng, 1.6, 2.6)).straight(u(rng, 1.5, 3))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go(),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.5, 0.7),
                "throttle_gain": (0.95, 1.05),
                "start": onset(0, 0.5),
            },
        )

    return attempt(rng, draw)


@family(
    "twitchy_steering_fast",
    skills=("fault", "speed"),
    note="Oversensitive steering on a high-speed section with gentle kinks",
)
def twitchy_steering_fast(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4))
        p.straight(u(rng, 12, 18)).arc(turn * u(rng, 15, 30), u(rng, 8, 12))
        p.straight(u(rng, 6, 10)).arc(-turn * u(rng, 15, 30), u(rng, 8, 12)).straight(6)
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((4.0, 6.0)),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (1.5, 2.0),
                "throttle_gain": (0.95, 1.05),
                "start": onset(0, 2),
            },
        )

    return attempt(rng, draw)


@family(
    "chicane_entry_fault",
    skills=("fault", "precision"),
    note="The steering or throttle response changes just as the car turns into a chicane",
)
def chicane_entry_fault(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, r = side(rng), u(rng, 2.0, 2.6)
        p = Path(width=u(rng, 1.8, 2.2))
        p.straight(u(rng, 10, 14)).curve([turn * 60, -turn * 120, turn * 60], [r, r, r])
        p.straight(u(rng, 5, 8))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.6, 1.5),
                "throttle_gain": (0.7, 1.4),
                "start": onset(2.0, 3.0),
            },
        )

    return attempt(rng, draw)


@family(
    "unfamiliar_car_slalom",
    skills=("fault", "precision"),
    note="A hire car never driven before through a cone slalom: steering and throttle unknown",
)
def unfamiliar_car_slalom(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, r = side(rng), u(rng, 2.0, 2.6)
        p = Path(width=u(rng, 1.8, 2.2)).straight(u(rng, 4, 6))
        a = u(rng, 45, 65)
        p.arc(turn * a / 2, r)
        swings = int(rng.integers(4, 7))
        for i in range(swings):
            p.arc(-turn * (-1) ** i * a, r)
        p.arc(turn * (-1) ** (swings - 1) * a / 2, r)  # straighten out
        p.straight(u(rng, 3, 5))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((1.0, 2.5)),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.6, 1.6),
                "throttle_gain": (0.6, 1.6),
                "start": onset(0, 0),
            },
        )

    return attempt(rng, draw)


@family(
    "towing_heavy_load",
    skills=("fault", "brake"),
    note="Towing a heavy load on a winding road: slow to accelerate and slow to stop",
)
def towing_heavy_load(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4))
        p.straight(u(rng, 10, 14)).arc(turn * u(rng, 80, 110), u(rng, 2.5, 3.5))
        p.straight(u(rng, 6, 9)).arc(-turn * u(rng, 80, 110), u(rng, 2.5, 3.5))
        p.straight(u(rng, 6, 9))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((0.0, 2.0)),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.95, 1.05),
                "throttle_gain": (0.35, 0.6),
                "start": onset(0, 0),
            },
        )

    return attempt(rng, draw)


@family(
    "sticky_throttle_switchbacks",
    skills=("fault", "precision"),
    note="A sticking throttle (too much power for the pedal) down a staircase of hairpins",
)
def sticky_throttle_switchbacks(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn, r = side(rng), u(rng, 1.7, 2.1)
        p = Path(width=u(rng, 1.7, 2.0)).straight(u(rng, 3, 5))
        leg = u(rng, 4, 6)
        p.arc(turn * 180, r).straight(leg).arc(-turn * 180, r).straight(leg)
        p.arc(turn * 180, r).straight(u(rng, 3, 5))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go(),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.95, 1.05),
                "throttle_gain": (1.4, 1.8),
                "start": onset(0, 1),
            },
        )

    return attempt(rng, draw)


@family(
    "traction_control_failure",
    skills=("fault", "grip", "drift"),
    note="Traction control fails on a wet circuit: the usual throttle spins the rear on exits",
)
def traction_control_failure(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 5, 8))
        exits = []
        for i in range(3):
            p.arc(turn * (1 if i != 1 else -1) * u(rng, 90, 130), u(rng, 2.0, 2.8))
            p.straight(u(rng, 1.0, 1.5)).mark(f"exit{i}").straight(u(rng, 4, 7))
            exits.append(f"exit{i}")
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[patch(rng, m[e], (2.5, 3.5), (0.6, 0.72)) for e in exits],
            start=go(),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (0.95, 1.05),
                "throttle_gain": (1.5, 2.0),
                "start": onset(0, 1),
            },
        )

    return attempt(rng, draw)


@family(
    "overboosted_steering_snow",
    skills=("fault", "grip"),
    note="Overboosted power steering on a snowy sweeper: small inputs, big slides",
)
def overboosted_steering_snow(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.2, 2.6))
        p.straight(u(rng, 6, 9)).mark("a").arc(side(rng) * u(rng, 70, 90), u(rng, 5, 7))
        p.mark("b").arc(side(rng) * u(rng, 30, 60), u(rng, 5, 7)).mark("c")
        p.straight(u(rng, 4, 6))
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[
                patch(rng, middle(m["a"], m["b"]), (3.5, 4.5), (0.3, 0.45)),
                patch(rng, middle(m["b"], m["c"]), (3.0, 4.0), (0.3, 0.45)),
            ],
            start=go(),
            disturbances={
                "sensitivity": 1.0,
                "steer_gain": (1.4, 1.8),
                "throttle_gain": (0.95, 1.05),
                "start": onset(0, 1),
            },
        )

    return attempt(rng, draw)


# --- brakes ------------------------------------------------------------------------------


@family(
    "brake_fade_descent_hairpin",
    skills=("fault", "brake"),
    note="Brake fade at the bottom of a long descent, just before the hairpin",
)
def brake_fade_descent_hairpin(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 1.9, 2.3))
        p.straight(u(rng, 18, 26)).arc(side(rng) * 180, u(rng, 1.4, 2.0)).straight(u(rng, 4, 7))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            disturbances={
                "brake_failure": 1.0,
                "brake_kept": (0.25, 0.45),
                "start": onset(2.0, 3.5),
            },
        )

    return attempt(rng, draw)


@family(
    "total_brake_failure_runoff",
    skills=("fault", "brake"),
    note="Total brake failure at speed: scrub it off by lifting and sweeping a wide area",
)
def total_brake_failure_runoff(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w = u(rng, 2.0, 2.4)
        p = Path(width=w).straight(u(rng, 12, 18))
        p.straight(u(rng, 3, 4), width=u(rng, 3.6, 4.4))
        p.arc(side(rng) * u(rng, 130, 180), u(rng, 4.0, 5.5)).straight(u(rng, 3, 4), width=w)
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            disturbances={
                "brake_failure": 1.0,
                "brake_kept": (0.0, 0.1),
                "start": onset(0.5, 2.0),
            },
        )

    return attempt(rng, draw)


@family(
    "sticking_caliper",
    skills=("fault", "brake"),
    note="A sticking brake caliper: weaker brakes and a pull, into a hairpin",
)
def sticking_caliper(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 1.9, 2.3))
        p.straight(u(rng, 14, 20)).arc(side(rng) * u(rng, 150, 180), u(rng, 1.6, 2.2))
        p.straight(u(rng, 5, 8))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((2.0, 4.0)),
            disturbances={
                "pull": 1.0,
                "pull_size": (0.08, 0.18),
                "brake_failure": 1.0,
                "brake_kept": (0.4, 0.6),
                "start": onset(0.5, 2.0),
            },
        )

    return attempt(rng, draw)


@family(
    "city_brake_fade",
    skills=("fault", "brake", "precision"),
    note="Brakes overheat in stop-start city driving: block after block of right angles",
)
def city_brake_fade(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 1.8, 2.2)).straight(u(rng, 5, 7))
        for d in (1, -1, -1, 1):
            p.arc(turn * d * 90, u(rng, 1.3, 1.8)).straight(u(rng, 4, 6))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go(),
            disturbances={
                "brake_failure": 1.0,
                "brake_kept": (0.45, 0.7),
                "start": onset(4, 10),
            },
        )

    return attempt(rng, draw)


@family(
    "handbrake_fade_gymkhana",
    skills=("fault", "drift", "brake"),
    note="The handbrake cable stretches mid-gymkhana: rotate the car with lift-off and power",
)
def handbrake_fade_gymkhana(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 8, 11))
        p.arc(turn * 180, u(rng, 1.4, 1.8)).straight(u(rng, 5, 7))
        p.arc(-turn * u(rng, 120, 180), u(rng, 1.6, 2.2)).straight(u(rng, 4, 6))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((2.0, 4.0)),
            car="drifter",
            disturbances={
                "brake_failure": 1.0,
                "brake_kept": (0.1, 0.3),
                "start": onset(2.5, 4.5),
            },
        )

    return attempt(rng, draw)


# --- sensors -----------------------------------------------------------------------------


@family(
    "lidar_blinded_tunnel",
    skills=("fault", "precision"),
    note="The LiDAR loses most beams in a narrow, gently curving tunnel",
)
def lidar_blinded_tunnel(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, turn = u(rng, 2.0, 2.4), side(rng)
        p = Path(width=w).straight(u(rng, 4, 6)).straight(2, width=u(rng, 1.3, 1.6))
        p.arc(turn * u(rng, 30, 60), u(rng, 5, 8)).arc(-turn * u(rng, 30, 60), u(rng, 5, 8))
        p.straight(u(rng, 2, 4)).straight(2, width=w).straight(3)
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go(),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 0.0,
                "hidden_beams": (0.5, 0.8),
                "start": onset(1.0, 2.0),
            },
        )

    return attempt(rng, draw)


@family(
    "speedometer_offramp",
    skills=("fault", "brake"),
    note="The speed sensor dies on the motorway, just before a tightening exit ramp",
)
def speedometer_offramp(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 16, 22))
        p.curve([turn * 50, turn * 60, turn * 70], [u(rng, 5, 6), u(rng, 3, 3.6), u(rng, 1.8, 2.2)])
        p.straight(u(rng, 4, 6))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((4.0, 6.0)),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 1.0,
                "hidden_beams": (0.0, 0.0),
                "start": onset(0.5, 2.0),
            },
        )

    return attempt(rng, draw)


@family(
    "rain_on_known_circuit",
    skills=("fault", "grip"),
    note="Rain on a familiar circuit: wet corners, and spray blinds part of the LiDAR",
)
def rain_on_known_circuit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 8, 12))
        corners = []
        for i in range(3):
            p.mark(f"in{i}").arc(turn * (1 if i != 1 else -1) * u(rng, 70, 120), u(rng, 2.5, 4))
            p.mark(f"out{i}").straight(u(rng, 4, 8))
            corners.append(i)
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[
                patch(rng, middle(m[f"in{i}"], m[f"out{i}"]), (2.5, 3.5), (0.62, 0.75))
                for i in corners
            ],
            start=Start(s=(0.0, 1.0), direction=1, speed=(0.0, 3.0)),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 0.0,
                "hidden_beams": (0.2, 0.45),
                "start": onset(0, 5),
            },
        )

    return attempt(rng, draw)


@family(
    "sun_glare_corner_exit",
    skills=("fault", "speed"),
    note="Low sun glare at a corner exit blinds the LiDAR down the straight that follows",
)
def sun_glare_corner_exit(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(3)
        p.arc(turn * u(rng, 80, 110), u(rng, 3.5, 4.5)).straight(u(rng, 12, 16))
        p.arc(turn * u(rng, 80, 120), u(rng, 3, 4))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((2.0, 3.5)),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 0.0,
                "hidden_beams": (0.8, 0.95),
                "start": onset(2.0, 3.0),
            },
        )

    return attempt(rng, draw)


@family(
    "gyro_loss_mid_drift",
    skills=("fault", "drift"),
    note="The IMU and wheel-speed readings drop out as the car slides into a drift corner",
)
def gyro_loss_mid_drift(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.2, 2.6)).straight(u(rng, 9, 12))
        p.arc(turn * u(rng, 150, 210), u(rng, 2.5, 3.5)).straight(u(rng, 3, 5))
        p.arc(-turn * u(rng, 60, 100), u(rng, 3, 4))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=go((3.0, 5.0)),
            car="drifter",
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 1.0,
                "hidden_beams": (0.0, 0.0),
                "start": onset(1.8, 3.0),
            },
        )

    return attempt(rng, draw)


@family(
    "wheel_sensor_ice_braking",
    skills=("fault", "grip", "brake"),
    note="A wheel-speed sensor fails on an icy braking zone: brake without knowing the speed",
)
def wheel_sensor_ice_braking(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 10, 13))
        p.mark("ice").straight(u(rng, 4, 6)).arc(side(rng) * 90, u(rng, 2.0, 2.8))
        p.straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[patch(rng, m["ice"], (2.5, 3.2), (0.15, 0.3))],
            start=go((3.0, 5.0)),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 1.0,
                "hidden_beams": (0.0, 0.0),
                "start": onset(0.5, 1.5),
            },
        )

    return attempt(rng, draw)


@family(
    "sensor_brownout",
    skills=("fault",),
    note="An electrical brownout: motion readings and much of the LiDAR go at once",
)
def sensor_brownout(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        turn = side(rng)
        p = Path(width=u(rng, 2.0, 2.4)).straight(u(rng, 8, 12))
        p.arc(turn * u(rng, 80, 120), u(rng, 3, 4)).straight(u(rng, 5, 8))
        p.arc(-turn * u(rng, 50, 80), u(rng, 3, 5)).straight(u(rng, 4, 6))
        spec, _ = p.close(rng)
        return make(
            spec,
            start=Start(s=(0.0, 1.0), direction=1, speed=(1.0, 3.0)),
            disturbances={
                "hidden": 1.0,
                "hidden_motion": 1.0,
                "hidden_beams": (0.4, 0.7),
                "start": onset(2, 8),
            },
        )

    return attempt(rng, draw)


# --- several faults, long runs -----------------------------------------------------------


def long_lap(rng: np.random.Generator, p: Path, corners: int) -> Path:
    """A long lap of mixed corners: they share most of a full turn, so the lap stays convex
    and closes, and some come as esses (a flick the other way first)."""
    turn = side(rng)
    shares = rng.dirichlet(np.full(corners, 4.0)) * u(rng, 290, 320)
    for a in shares:
        p.straight(u(rng, 3, 7))
        if rng.random() < 0.3:
            flick = u(rng, 30, 50)
            p.arc(-turn * flick, u(rng, 2.5, 4)).arc(turn * (a + flick), u(rng, 2.5, 4))
        else:
            p.arc(turn * a, u(rng, 2.5, 6))
    return p.straight(u(rng, 3, 6))


def close_first(p: Path, rng: np.random.Generator) -> TrackSpec:
    """`close` on the shortest return only, or BuildError: for long laps, where checking
    every other return `close` would try costs more than drawing a new lap."""
    r = u(rng, 3.6, 5.2)
    x, y = p.points[0]
    (x1, y1) = p.points[1]
    routes = dubins((*p.xy, p.heading), (x, y, math.atan2(y1 - y, x1 - x)), r)
    if not routes:
        raise BuildError("no return")
    trial = p.copy()
    for kind, amount in routes[0]:
        if amount <= 1e-6:
            continue
        if kind == "S":
            trial.straight(amount)
        else:
            trial.arc(math.degrees(amount) * (1 if kind == "L" else -1), r)
    if find_problems(np.array(trial.points[:-1]), np.array(trial.widths[:-1]), closed=True):
        raise BuildError("the return runs into the lap")
    spec, _ = p.close(None, radius=r)  # the same return, now known to fit
    return spec


@family(
    "endurance_late_fault",
    skills=("fault", "speed"),
    note="A long endurance run: something on the car fails late, when it's least expected",
)
def endurance_late_fault(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = long_lap(rng, Path(width=u(rng, 2.0, 2.4)), int(rng.integers(6, 9)))
        spec = close_first(p, rng)
        return make(
            spec,
            start=Start(s=(0.0, 1.0), direction=1, speed=(0.0, 3.0)),
            disturbances={
                "pull": 0.5,
                "brake_failure": 0.5,
                "sensitivity": 0.5,
                "hidden": 0.5,
                "start": (0.5, 0.9),
            },
        )

    return attempt(rng, draw)


@family(
    "limp_home",
    skills=("fault", "recovery"),
    note="Limping home with a damaged car: it pulls, steers less and has little power",
)
def limp_home(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = long_lap(rng, Path(width=u(rng, 2.0, 2.4)), int(rng.integers(4, 7)))
        spec = close_first(p, rng)
        return make(
            spec,
            start=Start(s=(0.0, 1.0), direction=1),
            disturbances={
                "pull": 1.0,
                "pull_size": (0.05, 0.15),
                "sensitivity": 1.0,
                "steer_gain": (0.6, 0.8),
                "throttle_gain": (0.45, 0.7),
                "start": onset(0, 0.5),
            },
        )

    return attempt(rng, draw)


# --- demanding situations ----------------------------------------------------------------


@family(
    "emergency_lane_change",
    skills=("precision", "speed"),
    note="Something blocks the lane at the end of a fast straight: change lanes, don't brake",
)
def emergency_lane_change(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        p = Path(width=u(rng, 1.6, 2.0)).straight(u(rng, 14, 20))
        lane_change(p, side(rng) * u(rng, 1.5, 2.5), u(rng, 3.5, 5))
        p.straight(u(rng, 5, 8))
        spec, _ = p.close(rng)
        return make(spec, start=go((4.0, 6.0)))

    return attempt(rng, draw)


@family(
    "moose_test",
    skills=("precision", "speed"),
    note="The moose test (ISO 3888-2, scaled): swerve out and straight back in at speed",
)
def moose_test(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        d = side(rng) * u(rng, 1.2, 1.8)
        p = Path(width=u(rng, 1.4, 1.7)).straight(u(rng, 12, 16))
        lane_change(p, d, u(rng, 3.0, 4.0)).straight(u(rng, 1.1, 1.6))
        lane_change(p, -d, u(rng, 3.0, 4.0)).straight(u(rng, 4, 6))
        spec, _ = p.close(rng)
        return make(spec, start=go((4.0, 6.0)))

    return attempt(rng, draw)


@family(
    "evasive_swerve_wet",
    skills=("precision", "grip"),
    note="A child steps out on a wet road: a quick swerve on the wet and back to the lane",
)
def evasive_swerve_wet(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        d = side(rng) * u(rng, 0.9, 1.3)
        p = Path(width=u(rng, 1.8, 2.2)).straight(u(rng, 10, 14)).mark("a")
        lane_change(p, d, u(rng, 2.2, 3.0))
        lane_change(p, -d, u(rng, 2.2, 3.0)).mark("b").straight(u(rng, 5, 8))
        spec, m = p.close(rng)
        return make(
            spec,
            patches=[patch(rng, middle(m["a"], m["b"]), (3.5, 4.5), (0.6, 0.72))],
            start=go((3.0, 5.0)),
        )

    return attempt(rng, draw)


@family(
    "roadworks_contraflow",
    skills=("precision",),
    note="Roadworks: a long single-lane contraflow, narrow and shifted across the road",
)
def roadworks_contraflow(rng: np.random.Generator) -> Scenario:
    def draw(rng: np.random.Generator) -> Scenario:
        w, narrow = u(rng, 2.0, 2.4), u(rng, 1.2, 1.4)
        p = Path(width=w).straight(u(rng, 5, 8)).straight(2, width=narrow)
        d = side(rng) * u(rng, 0.8, 1.2)
        p.straight(u(rng, 2, 4))
        lane_change(p, d, u(rng, 2.5, 3.5)).straight(u(rng, 4, 7))
        lane_change(p, -d, u(rng, 2.5, 3.5)).straight(u(rng, 2, 3))
        p.straight(2, width=w).straight(3)
        spec, _ = p.close(rng)
        return make(spec, start=go())

    return attempt(rng, draw)
