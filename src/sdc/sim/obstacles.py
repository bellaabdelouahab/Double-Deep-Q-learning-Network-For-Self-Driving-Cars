"""Things on the track that aren't walls: a box, a cone, a person. The LiDAR sees them and
touching one is a crash, but they aren't part of the track's shape, so a driver can't learn
where they are, only how to handle them. With a speed they walk about, turning at random,
back the way they came as often as not."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.track import Track


@dataclass(frozen=True)
class ObstacleSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    per_10m: float = 0.0  # obstacles per 10 m of track; 0 = none
    radius: tuple[float, float] = (0.15, 0.35)  # metres
    every_seconds: float = 10.0  # a new layout this often, so none is learnt by heart
    clear: float = 4.0  # metres kept free around every car when a layout is drawn
    speed: tuple[float, float] = (0.0, 0.0)  # m/s each obstacle walks at; 0 = standing
    turn_seconds: float = 2.0  # on average, how long one walks before picking a new heading
    # pedestrians: each walks straight across the road and back, never turning at random
    crossing: bool = False
    # a walker whose next step comes this close (m) to a car's centre waits instead, as people
    # don't walk into a car; 0: they walk on regardless, so a stopped car still gets hit
    wait_distance: float = 0.0
    # a crossing walker who reaches the far side stays on the kerb this long before crossing
    # back, so the road is clear between crossings; 0: they pace back and forth non-stop
    curb_seconds: float = 0.0
    # the car is told where the nearest this many people are and how they walk, as a real
    # car's perception stack reports tracked objects; LiDAR alone misses small ones between
    # its beams. 0: LiDAR only
    sense: int = 0
    # training only (JAX): a curriculum of how many people. Each episode a car gets a random
    # share of the full count, up to a ceiling that starts at `crowd_start` and rises by
    # `crowd_step` at each log while the training crash rate is below `crowd_hold`. Easy
    # episodes keep coming, so what the car learnt without people isn't lost. 1: off
    crowd_start: float = 1.0
    crowd_step: float = 0.1
    crowd_hold: float = 0.5

    def validate(self) -> None:
        if self.per_10m < 0 or self.every_seconds <= 0 or self.clear < 0:
            raise SettingsError("obstacles: per_10m and clear >= 0, every_seconds > 0")
        if not 0 < self.radius[0] <= self.radius[1]:
            raise SettingsError("obstacles radius must be 0 < low <= high")
        if not (0 <= self.crowd_start <= 1 and 0 < self.crowd_step <= 1 and self.crowd_hold > 0):
            raise SettingsError("obstacles: crowd_start in [0, 1], crowd_step in (0, 1]")
        if self.wait_distance < 0 or self.curb_seconds < 0 or self.sense < 0:
            raise SettingsError("obstacles: wait_distance and curb_seconds can't be negative")
        if not 0 <= self.speed[0] <= self.speed[1] or self.turn_seconds <= 0:
            raise SettingsError("obstacles: speed 0 <= low <= high, turn_seconds > 0")


PERSON = 5  # inputs per sensed person: ahead, left (car frame), their velocity, the gap
SENSE_RANGE = 5.0  # metres; people further than this aren't reported
WALK_SCALE = 2.0  # m/s that reads as 1


def sensed(discs: Array, velocity: Array, x: Array, y: Array, yaw: Array, count: int) -> Array:
    """(cars, count * PERSON): the `count` people nearest each car within SENSE_RANGE,
    nearest first, in the car's frame: ahead and left / SENSE_RANGE, their walking velocity
    / WALK_SCALE, and the gap to them / SENSE_RANGE. Empty slots read (1, 0, 0, 0, 1)."""
    n = len(x)
    out = np.tile([1.0, 0.0, 0.0, 0.0, 1.0], (n, count))
    if len(discs) == 0 or count == 0:
        return out
    ex = discs[None, :, 0] - x[:, None]
    ey = discs[None, :, 1] - y[:, None]
    gap = np.hypot(ex, ey) - discs[None, :, 2]  # (n, k)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    fwd, left = c * ex + s * ey, -s * ex + c * ey
    vf = c * velocity[None, :, 0] + s * velocity[None, :, 1]
    vl = -s * velocity[None, :, 0] + c * velocity[None, :, 1]
    order = np.argsort(gap, axis=1, kind="stable")[:, :count]
    rows = np.arange(n)[:, None]
    g = gap[rows, order]
    seen = g < SENSE_RANGE
    vals = np.stack(
        [
            np.where(seen, fwd[rows, order] / SENSE_RANGE, 1.0),
            np.where(seen, left[rows, order] / SENSE_RANGE, 0.0),
            np.where(seen, vf[rows, order] / WALK_SCALE, 0.0),
            np.where(seen, vl[rows, order] / WALK_SCALE, 0.0),
            np.where(seen, np.maximum(g, 0.0) / SENSE_RANGE, 1.0),
        ],
        axis=2,
    )  # (n, m, PERSON)
    out[:, : vals.shape[1] * PERSON] = vals.reshape(n, -1)
    return out


REACT = 0.2  # seconds before the brakes bite, as RSS's response time
DANGER_MARGIN = 0.1  # metres


def danger_term(
    discs: Array, velocity: Array, x: Array, y: Array, yaw: Array, vx: Array,
    length: float, width: float, brake: float,
) -> Array:  # fmt: skip
    """1 for each car a person could reach the path of before the car can stop, else 0 (after
    Responsibility-Sensitive Safety, Shalev-Shwartz et al. 2017): the car's stopping distance
    ahead, widened on each side by how far the person walks in the time it takes to stop.
    Being near people who can't get in the way costs nothing."""
    n = len(x)
    if len(discs) == 0:
        return np.zeros(n)
    v = np.maximum(vx, 0.0)
    stop = v * REACT + v**2 / (2 * brake)  # (n,)
    t = REACT + v / brake
    ex = discs[None, :, 0] - x[:, None]
    ey = discs[None, :, 1] - y[:, None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    fwd, left = c * ex + s * ey, -s * ex + c * ey
    r = discs[None, :, 2]
    reach = np.hypot(velocity[:, 0], velocity[:, 1])[None] * t[:, None]
    ahead = (fwd > 0) & (fwd < length / 2 + stop[:, None] + r + DANGER_MARGIN)
    beside = np.abs(left) < width / 2 + r + reach + DANGER_MARGIN
    return ((ahead & beside & (r > 0)).any(axis=1)).astype(np.float64)


def lay_obstacles(
    track: Track,
    count: int,
    radius: tuple[float, float],
    rng: np.random.Generator,
    avoid: Array | None = None,
    clear: float = 4.0,
) -> Array:
    """(count, 3) discs of x, y, radius, each pushed to one side so a car can pass on the
    other, none within `clear` metres of the `avoid` points (k, 2)."""
    avoid = np.zeros((0, 2)) if avoid is None else np.asarray(avoid).reshape(-1, 2)
    discs: list[tuple[float, float, float]] = []
    tries = 0
    while len(discs) < count and tries < 20 * count:
        tries += 1
        s = float(rng.uniform(0, track.length))
        pose = track.pose_at(s)
        half = float(np.interp(s, track._s[: len(track.width)], track.width)) / 2
        side = float(rng.choice([-1.0, 1.0])) * half * 0.4  # the gap is on the other side
        x = pose.x - math.sin(pose.yaw) * side
        y = pose.y + math.cos(pose.yaw) * side
        if len(avoid) and np.hypot(avoid[:, 0] - x, avoid[:, 1] - y).min() < clear:
            continue
        discs.append((x, y, float(rng.uniform(*radius))))
    return np.array(discs, dtype=np.float64).reshape(-1, 3)


def headings(speed: tuple[float, float], rng: np.random.Generator, k: int) -> Array:
    """(k, 2) velocities: a random direction at a speed from the range."""
    angle = rng.uniform(-math.pi, math.pi, k)
    v = rng.uniform(*speed, k)
    return np.column_stack([v * np.cos(angle), v * np.sin(angle)])


def across(
    track: Track, discs: Array, speed: tuple[float, float], rng: np.random.Generator
) -> Array:
    """(k, 2) velocities straight across the road where each disc stands, either way."""
    k = len(discs)
    if k == 0:
        return np.zeros((0, 2))
    yaw = np.array([track.pose_at(track.project(d[:2]).s).yaw for d in discs])
    v = rng.uniform(*speed, k) * rng.choice([-1.0, 1.0], k)
    return np.column_stack([-np.sin(yaw) * v, np.cos(yaw) * v])


def walk(
    track: Track,
    discs: Array,
    velocity: Array,
    s: ObstacleSettings,
    dt: float,
    rng: np.random.Generator,
    cars: Array | None = None,
    pause: Array | None = None,
) -> None:
    """Move the discs one step in place; one that would touch a wall turns back instead, one
    that would come within `wait_distance` of a car (`cars` (n, 2) x, y) waits, and now and
    then one picks a new heading, back the way it came as often as not. `pause` (k,) is the
    seconds each crossing walker still stays on the kerb; updated in place."""
    if len(discs) == 0 or s.speed[1] == 0:
        return
    if not s.crossing:
        turning = rng.random(len(discs)) < dt / s.turn_seconds
        velocity[turning] = headings(s.speed, rng, int(turning.sum()))
    ahead = discs[:, :2] + velocity * dt
    blocked = track.distance(ahead) < discs[:, 2]
    velocity[blocked] *= -1
    resting = np.zeros(len(discs), bool)
    if pause is not None and len(pause):
        resting = pause > 0
        pause[:] = np.maximum(pause - dt, 0.0)
        if s.crossing:
            pause[blocked] = s.curb_seconds
    waiting = np.zeros(len(discs), bool)
    if s.wait_distance > 0 and cars is not None and len(cars):
        near = np.hypot(ahead[:, None, 0] - cars[None, :, 0], ahead[:, None, 1] - cars[None, :, 1])
        waiting = near.min(axis=1) < discs[:, 2] + s.wait_distance
    move = ~blocked & ~waiting & ~resting
    discs[move, :2] = ahead[move]
