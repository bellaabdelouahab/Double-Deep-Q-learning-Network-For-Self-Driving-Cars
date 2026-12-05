"""BatchedEnv: N cars on one track, stepped together on arrays.

Cars don't see or hit each other. Each runs its own episode and is reset as soon as it ends;
the observation it ended on is returned separately as `final_obs`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, ClassVar, Literal

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim import gates, rewards
from sdc.sim.car import Car
from sdc.sim.collision import clearance, outline_samples
from sdc.sim.gates import GateSettings
from sdc.sim.lidar import Lidar, LidarSettings
from sdc.sim.obstacles import (
    PERSON,
    ObstacleSettings,
    across,
    danger_term,
    headings,
    lay_obstacles,
    sensed,
    walk,
)
from sdc.sim.physics import (
    STOP_SPEED,
    CarState,
    Controls,
    drift_params,
    grip_params,
    rear_slip_angle,
    step_drift,
    step_grip,
)
from sdc.sim.rewards import DriftSettings, RewardWeights
from sdc.sim.surface import SurfaceSettings, grip_at, patches
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackPool

# reference car for scaling the context inputs (the built-in red car)
REF_LENGTH, REF_WIDTH, REF_MASS, REF_SPEED = 0.9, 0.5, 9.45, 8.0
OBS_LIMIT = 5.0  # observations are scaled to about -1..1 and clipped to this
ACCEL_SCALE = 10.0  # m/s², about 1 g

STEER_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
THROTTLE_LEVELS = (1.0, 0.0, -1.0)
DISCRETE_ACTIONS = np.array(
    [(s, t, h) for s in STEER_LEVELS for t in THROTTLE_LEVELS for h in (0.0, 1.0)]
)

# draws reward weights (k, len(rewards.TERMS)) and drift on/off (k,) for k cars starting an episode
ContextSampler = Callable[[np.random.Generator, int], tuple[Array, Array]]


def onset_steps(s: EnvSettings, d: DisturbanceSettings | None = None) -> tuple[int, int]:
    """First and last agent step a disturbance can set in at; never the episode's first.
    `d`: the disturbances in force, if not the settings' (a scenario's overrides)."""
    lo, hi = (d or s.disturbances).start
    return max(1, round(lo * s.max_steps)), max(1, round(hi * s.max_steps))


FELT = 6  # the readings memory keeps: speed, sideways speed, yaw rate, steer, throttle, handbrake


def extra_inputs(s: EnvSettings) -> int:
    """How many inputs follow the 'sim' observation's own: grip ahead, the next gate, the
    nearest people, then memory."""
    gate = gates.SIGNAL if s.gates.per_10m > 0 and s.gates.signal else 0
    people = PERSON * s.obstacles.sense if s.obstacles.per_10m > 0 else 0
    return len(s.surface_ahead) + gate + people + FELT * s.memory + seen_size(s) * s.seen_memory


def seen_size(s: EnvSettings) -> int:
    """What `seen_memory` keeps of each past observation: the LiDAR scan and the nearest people."""
    people = PERSON * s.obstacles.sense if s.obstacles.per_10m > 0 else 0
    return s.lidar.beams + people


def seen_part(s: EnvSettings, obs: Any, concatenate: Any = np.concatenate) -> Any:
    """The (cars, seen_size) columns of `obs` that `seen_memory` keeps: scan, then people.
    `concatenate` is numpy's or jax.numpy's."""
    b = s.lidar.beams
    people = seen_size(s) - b
    if not people:
        return obs[:, :b]
    gate = gates.SIGNAL if s.gates.per_10m > 0 and s.gates.signal else 0
    start = b + 8 + len(s.surface_ahead) + gate  # the "sim" observation's own come first
    return concatenate([obs[:, :b], obs[:, start : start + people]], axis=1)


def motion_inputs(s: EnvSettings) -> int:
    """How many motion readings follow the LiDAR in the observation."""
    return 3 if s.observation == "sim" else 4


def start_poses(
    track: Track, s: Array, direction: Array, heading: Array, lateral: Array, car_width: float
) -> tuple[Array, Array, Array]:
    """Car poses (x, y, yaw) at arc lengths `s` facing `direction` along the track, turned by
    `heading` and moved `lateral` half-widths to the left of that direction; kept off the
    walls by half the car's width."""
    i = np.clip(np.searchsorted(track._s, np.mod(s, track.length), side="right") - 1, 0,
                len(track.centerline) - 1)  # fmt: skip
    poses = [track.pose_at(float(a), int(d)) for a, d in zip(s, direction, strict=True)]
    x, y, yaw = (np.array([getattr(q, k) for q in poses]) for k in ("x", "y", "yaw"))
    room = np.maximum(track.width[i] / 2 - car_width / 2 - 0.05, 0.0)
    off = np.clip(lateral * track.width[i] / 2, -room, room)
    x, y = x - np.sin(yaw) * off, y + np.cos(yaw) * off
    yaw = np.mod(yaw + heading + math.pi, 2 * math.pi) - math.pi
    return x, y, yaw


class End(IntEnum):
    NONE = 0
    CRASH = 1
    SPIN = 2
    STALL = 3
    FINISHED = 4  # reached the end of an open track
    TIME = 5  # the only truncation


@dataclass(frozen=True)
class RandomiseSettings(Settings):
    """Domain randomisation (design section 16): each episode draws its car's numbers from
    these ranges, as factors on the profile's, and its own sensor noise and delays."""

    SCHEMA: ClassVar[int] = 1

    mass: tuple[float, float] = (1.0, 1.0)
    grip: tuple[float, float] = (1.0, 1.0)  # tyre friction
    power: tuple[float, float] = (1.0, 1.0)  # acceleration and braking
    steer_rate: tuple[float, float] = (1.0, 1.0)
    lidar_noise: tuple[float, float] | None = None  # None: the LiDAR's own setting
    extra_action_delay: int = 0  # up to this many steps on top of `action_delay`
    extra_observation_delay: int = 0
    # spread of each car's constant IMU offset (gyro and accelerometer), in observation units;
    # a real IMU reads a little off zero at rest, and differently on every unit
    imu_bias: float = 0.0

    def validate(self) -> None:
        for name in ("mass", "grip", "power", "steer_rate"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise SettingsError(f"randomise.{name} must be 0 < low <= high")
        if self.lidar_noise is not None and not 0 <= self.lidar_noise[0] <= self.lidar_noise[1]:
            raise SettingsError("randomise.lidar_noise must be 0 <= low <= high")
        if self.extra_action_delay < 0 or self.extra_observation_delay < 0:
            raise SettingsError("extra delays can't be negative")
        if self.imu_bias < 0:
            raise SettingsError("randomise.imu_bias can't be negative")

    @property
    def active(self) -> bool:
        return self != RandomiseSettings()


PULL, BRAKE_FAILURE, SENSITIVITY, HIDDEN = range(4)  # columns of `BatchedEnv.disturb_at`
NEVER = np.iinfo(np.int32).max  # onset step of a disturbance that doesn't happen


@dataclass(frozen=True)
class DisturbanceSettings(Settings):
    """Faults that set in mid-episode and last to its end, so a policy has to notice that the
    car changed and adapt. Each kind happens in an episode with its own probability, from a
    random step in `start` (fractions of the episode). Nothing about them is in the
    observation or the context: the policy has to infer them from how the car responds.
    """

    SCHEMA: ClassVar[int] = 1

    start: tuple[float, float] = (0.1, 0.7)  # onset, as a fraction of episode_seconds
    # the steering is off-centre: this much is added to it, to one side or the other
    pull: float = 0.0
    pull_size: tuple[float, float] = (0.05, 0.25)
    # the brakes fade: braking (negative throttle while rolling forward, and the handbrake)
    # keeps only this fraction of its force
    brake_failure: float = 0.0
    brake_kept: tuple[float, float] = (0.2, 0.6)
    # the steering and throttle respond more or less than they should: factors on each
    sensitivity: float = 0.0
    steer_gain: tuple[float, float] = (0.6, 1.5)
    throttle_gain: tuple[float, float] = (0.6, 1.5)
    # sensor dropout: inputs read zero. The motion readings (speed, sideways speed, yaw rate,
    # and the accelerometer in the hardware observation) go with probability `hidden_motion`,
    # and a random share of the LiDAR beams in `hidden_beams`
    hidden: float = 0.0
    hidden_motion: float = 0.5
    hidden_beams: tuple[float, float] = (0.1, 0.5)

    def validate(self) -> None:
        if not 0 <= self.start[0] <= self.start[1] <= 1:
            raise SettingsError("disturbances.start must be 0 <= low <= high <= 1")
        for name in ("pull", "brake_failure", "sensitivity", "hidden", "hidden_motion"):
            if not 0 <= getattr(self, name) <= 1:
                raise SettingsError(f"disturbances.{name} is a probability, 0..1")
        ranges = {
            "pull_size": (0.0, 1.0),
            "brake_kept": (0.0, 1.0),
            "steer_gain": (0.0, math.inf),
            "throttle_gain": (0.0, math.inf),
            "hidden_beams": (0.0, 1.0),
        }
        for name, (low, high) in ranges.items():
            lo, hi = getattr(self, name)
            if not low <= lo <= hi <= high:
                raise SettingsError(f"disturbances.{name} must be {low} <= low <= high <= {high}")

    @property
    def active(self) -> bool:
        return max(self.pull, self.brake_failure, self.sensitivity, self.hidden) > 0


@dataclass(frozen=True)
class EnvSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    cars: int = 16
    physics_hz: int = 200
    agent_hz: int = 20
    episode_seconds: float = 60.0
    stall_seconds: float = 3.0
    stall_progress: float = 0.3  # metres of new progress that reset the stall timer
    drift: bool = False
    blend_speed: float = 1.5
    observation: Literal["sim", "hardware"] = "sim"
    action_delay: int = 0  # agent steps between choosing an action and it taking effect
    observation_delay: int = 0  # agent steps the observation lags behind the world
    # standard deviation of the noise on the speed, sideways speed and yaw rate readings
    # (wheel encoder and IMU), as a fraction of their full scale
    motion_noise: float = 0.0
    random_start: bool = True
    both_directions: bool = True
    collision_spacing: float = 0.02
    # metres ahead along the car's heading where the policy reads the road's grip, as a
    # camera sees ice, wet or gravel coming; () reads none. 0 is under the car
    surface_ahead: tuple[float, ...] = ()
    # past readings of speed, sideways speed, yaw rate, steering, throttle and handbrake in
    # the observation, `memory_every` agent steps apart, newest first: what the car felt
    # a moment ago, so it can tell it is sliding more than it steers
    memory: int = 0
    memory_every: int = 2
    # past LiDAR scans and sensed people, the same `memory_every` steps apart, newest first:
    # what the car saw a moment ago, so it can tell where things are moving and remember what
    # just went out of sight
    seen_memory: int = 0
    lidar: LidarSettings = field(default_factory=LidarSettings)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    drift_reward: DriftSettings = field(default_factory=DriftSettings)
    randomise: RandomiseSettings = field(default_factory=RandomiseSettings)
    surface: SurfaceSettings = field(default_factory=SurfaceSettings)
    obstacles: ObstacleSettings = field(default_factory=ObstacleSettings)
    gates: GateSettings = field(default_factory=GateSettings)
    disturbances: DisturbanceSettings = field(default_factory=DisturbanceSettings)

    def validate(self) -> None:
        if self.cars < 1:
            raise SettingsError("need at least one car")
        if self.agent_hz <= 0 or self.physics_hz % self.agent_hz:
            raise SettingsError("physics_hz must be a multiple of agent_hz")
        if self.episode_seconds <= 0 or self.stall_seconds <= 0:
            raise SettingsError("episode_seconds and stall_seconds must be positive")
        if self.action_delay < 0 or self.observation_delay < 0 or self.motion_noise < 0:
            raise SettingsError("delays and motion_noise can't be negative")
        if self.memory < 0 or self.seen_memory < 0 or self.memory_every < 1:
            raise SettingsError("memory can't be negative and memory_every must be at least 1")
        if (
            self.memory or self.seen_memory or self.surface_ahead or self.gates.per_10m
        ) and self.observation != "sim":
            raise SettingsError("surface_ahead, gates and memory are for the 'sim' observation")

    @property
    def substeps(self) -> int:
        return self.physics_hz // self.agent_hz

    @property
    def max_steps(self) -> int:
        return round(self.episode_seconds * self.agent_hz)


@dataclass
class Step:
    obs: np.ndarray  # (cars, obs_size) float32, after any resets
    reward: Array  # (cars,), terms combined with the env's weights
    terms: Array  # (cars, len(rewards.TERMS))
    terminated: np.ndarray
    truncated: np.ndarray
    final_obs: np.ndarray  # the observation each car ended its episode on (rows of done cars)
    end: np.ndarray  # End reason per car
    episode_steps: np.ndarray  # length of the episode that just ended, else steps so far
    episode_progress: Array  # metres along the track in the episode that just ended


class BatchedEnv:
    discs: Array = np.zeros((0, 3))  # obstacles: x, y, radius (sim/obstacles.py)
    disc_velocity: Array = np.zeros((0, 2))
    disc_pause: Array = np.zeros(0)
    last_controls: Array  # (cars, 3) the actions applied last step

    def __init__(
        self,
        car: Car,
        tracks: Track | TrackPool,
        settings: EnvSettings | None = None,
        seed: int | None = None,
    ) -> None:
        self.settings = s = settings or EnvSettings()
        self.car = car
        self.params = car.params()
        self.grip = grip_params(self.params)
        self.drift = drift_params(self.params, s.blend_speed)
        self.tracks = tracks
        self.rng = np.random.default_rng(seed)
        self.n = s.cars
        self.dt = 1.0 / s.physics_hz
        self.agent_dt = 1.0 / s.agent_hz
        self.samples = outline_samples(car.footprint, s.collision_spacing)
        self.lidar = Lidar(s.lidar, mount=(float(np.max(car.footprint[:, 0])), 0.0))
        self.scan_every = max(1, round(s.agent_hz / s.lidar.scan_hz))
        self.weights = s.rewards.vector()
        # None: every car drives with `weights` and `settings.drift`; set, each episode draws
        # its own (the generalist, design section 8)
        self.sampler: ContextSampler | None = None
        p = self.params
        beta = math.atan(p.lr / p.wheelbase * math.tan(p.max_steer))
        self.max_yaw_rate = p.max_speed * math.sin(beta) / p.lr
        self._car_part = self._make_car_context()
        self.obs_size = s.lidar.beams + (8 if s.observation == "sim" else 7) + extra_inputs(s)
        self.track: Track = tracks if isinstance(tracks, Track) else tracks.tracks[0]
        self.patches = patches(self.track, s.surface)
        self.gates = gates.layout(self.track, s.gates, s.agent_hz)
        self.gate_phase = np.zeros(len(self.gates))
        self._overridden: tuple[object, object, DisturbanceSettings] | None = None
        self._allocate()

    # --- public ---

    def set_rewards(self, weights: RewardWeights) -> None:
        """Change every car's reward weights mid-run; the context (what the policy sees)
        follows."""
        self.weights = weights.vector()
        self.car_weights[:] = self.weights

    @property
    def context(self) -> Array:
        """Settings the model is conditioned on, (cars, context_size)."""
        w = self.car_weights / np.abs(self.car_weights).sum(axis=1, keepdims=True)
        drift = np.where(self.car_drift, 1.0, -1.0)[:, None]
        car = np.repeat(self._car_part[None], self.n, axis=0)
        if self.settings.randomise.active:  # the car's mass and grip, as drawn
            p = self.params
            car[:, 2] = p.mass * self.car_factors[:, 0] / REF_MASS - 1
            if self.settings.observation == "sim":
                car[:, 3] = p.mu * self.car_factors[:, 1] - 1
        return np.hstack([car, drift, w]).astype(np.float32)

    @property
    def disturbances(self) -> DisturbanceSettings:
        """The faults in force: the settings', with the track's scenario's overrides."""
        d, sc = self.settings.disturbances, self.track.scenario
        if sc is None or not sc.disturbances:
            return d
        o = self._overridden
        if o is None or o[0] is not d or o[1] is not sc:
            o = self._overridden = (d, sc, d.replace(**sc.disturbances))
        return o[2]

    @property
    def stall_seconds(self) -> float:
        """How long a car may go without progress: the scenario's, else the settings'."""
        sc = self.track.scenario
        if sc is not None and sc.stall_seconds is not None:
            return sc.stall_seconds
        return self.settings.stall_seconds

    @property
    def context_size(self) -> int:
        return len(self._car_part) + 1 + len(rewards.TERMS)

    def reset(self, seed: int | None = None, track: Track | None = None) -> np.ndarray:
        """Start every car on a fresh episode. Picks a new track from the pool unless given."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if track is not None:
            self.track = track
        elif isinstance(self.tracks, TrackPool):
            self.track = self.tracks.sample(self.rng)
        self.patches = patches(self.track, self.settings.surface)
        self.gates = gates.layout(self.track, self.settings.gates, self.settings.agent_hz)
        self.gate_phase = self.rng.uniform(0, 1, len(self.gates))
        self.agent_steps = 0
        self.discs, self.disc_velocity = np.zeros((0, 3)), np.zeros((0, 2))
        self.disc_pause = np.zeros(0)
        self._allocate()
        self._reset_cars(np.ones(self.n, dtype=bool))
        if len(self.gates):  # a gate where a car starts is just opening
            near = (
                np.hypot(
                    self.gates.posts[:, None, :, 0] - self.state.x[None, :, None],
                    self.gates.posts[:, None, :, 1] - self.state.y[None, :, None],
                ).min(axis=(1, 2))
                < gates.START_CLEAR
            )
            self.gate_phase[near] = 0.0
        if self.settings.obstacles.per_10m > 0:
            self._lay_obstacles()
        if self.settings.obstacles.per_10m > 0 or len(self.gates):
            self._observe(np.ones(self.n, dtype=bool))  # see them from the start
        return self._delayed_obs()

    def world_discs(self) -> Array:
        """The obstacles and the posts of the gates closed now: everything but the walls."""
        if not len(self.gates):
            return self.discs
        shut = ~gates.is_open(self.gates, self.gate_phase, np.float64(self.agent_steps))
        return np.vstack([self.discs, gates.closed_posts(self.gates, ~shut)])

    def _lay_obstacles(self) -> None:
        """A new obstacle layout, clear of where the cars are now."""
        o, st = self.settings.obstacles, self.state
        count = round(o.per_10m * self.track.length / 10)
        here = np.column_stack([st.x, st.y])
        self.discs = lay_obstacles(self.track, count, o.radius, self.rng, here, o.clear)
        self.disc_velocity = (
            across(self.track, self.discs, o.speed, self.rng)
            if o.crossing
            else headings(o.speed, self.rng, len(self.discs))
        )
        self.disc_pause = np.zeros(len(self.discs))

    def step(self, actions: Array) -> Step:
        """Apply (cars, 3) actions: steer -1..1, throttle -1..1, handbrake 0..1."""
        s, p, n = self.settings, self.params, self.n
        actions = np.clip(np.asarray(actions, dtype=np.float64).reshape(n, 3), -1, 1)
        actions[:, 2] = np.maximum(actions[:, 2], 0)
        self._actions.append(actions)
        applied = self._delayed(self._actions, self.action_delays)
        controls = Controls(applied[:, 0].copy(), applied[:, 1].copy(), np.zeros(n))
        controls.handbrake[:] = applied[:, 2]  # proportional: a hard pull locks the rear
        if self.disturbances.active:  # what reaches the wheels; the policy sees what it chose
            self._disturb(controls)

        here = np.column_stack([self.state.x, self.state.y])
        walk(
            self.track, self.discs, self.disc_velocity, s.obstacles, self.agent_dt, self.rng, here,
            self.disc_pause,
        )  # fmt: skip
        world = self.world_discs()
        crash = np.zeros(n, dtype=bool)
        drifting = self.car_drift
        mixed = drifting.any() and not drifting.all()
        drift_p = self.car_drift_p
        if len(self.patches) and drifting.any():  # grip drops on a patch; checked per step
            drift_p = drift_p.copy()
            drift_p[:, 5] *= grip_at(self.patches, self.state.x, self.state.y)
        if mixed:
            gripping = ~drifting
            drift_controls, grip_controls = controls.subset(drifting), controls.subset(gripping)
        for _ in range(s.substeps):
            if mixed:  # each model steps its own cars
                part = self.state.subset(drifting)
                step_drift(part, drift_controls, drift_p[drifting], self.dt)
                self.state.assign(drifting, part)
                part = self.state.subset(gripping)
                step_grip(part, grip_controls, self.car_grip_p[gripping], self.dt)
                self.state.assign(gripping, part)
            elif drifting.all():
                step_drift(self.state, controls, drift_p, self.dt)
            else:
                step_grip(self.state, controls, self.car_grip_p, self.dt)
            hit = clearance(self.track, self.samples, self.state, world) <= 0
            if hit.any():
                # stop the crashed cars where they hit instead of letting them drive on
                st = self.state
                st.vx[hit] = st.vy[hit] = st.yaw_rate[hit] = 0.0
                crash |= hit
        jerk = rewards.jerk_term(applied, self.last_controls)
        self.last_controls: np.ndarray = applied
        # what an IMU feels: the change of the body velocity plus the turning of the frame
        st = self.state
        self.accel[:, 0] = (st.vx - self._last_v[:, 0]) / self.agent_dt - st.vy * st.yaw_rate
        self.accel[:, 1] = (st.vy - self._last_v[:, 1]) / self.agent_dt + st.vx * st.yaw_rate
        self._last_v[:] = np.column_stack([st.vx, st.vy])

        progress = self._update_progress()
        danger = danger_term(
            self.discs, self.disc_velocity, st.x, st.y, st.yaw, st.vx, p.length, p.width,
            p.max_brake,
        )  # fmt: skip
        self.steps += 1
        self.agent_steps += 1
        o = s.obstacles
        if o.per_10m > 0 and self.agent_steps % max(1, round(o.every_seconds / self.agent_dt)) == 0:
            self._lay_obstacles()

        body_slip = np.abs(np.arctan2(self.state.vy, np.abs(self.state.vx) + 1e-9))
        spin = (body_slip > math.radians(s.drift_reward.spin_deg)) & (self.state.vx > s.blend_speed)
        stall = self.stall_time >= self.stall_seconds
        finished = np.zeros(n, dtype=bool)
        if not self.track.closed:
            remaining = np.where(self.direction > 0, self.track.length - self.s, self.s)
            finished = remaining <= self.params.length  # mirrors the start, a car length in

        end = np.full(n, End.NONE, dtype=np.int64)
        end[finished] = End.FINISHED
        end[stall] = End.STALL
        end[spin] = End.SPIN
        end[crash] = End.CRASH
        terminated = end != End.NONE
        truncated = ~terminated & (self.steps >= s.max_steps)
        end[truncated] = End.TIME

        terms = np.zeros((n, len(rewards.TERMS)))
        terms[:, rewards.PROGRESS] = progress
        terms[:, rewards.SPEED] = self.state.vx / p.max_speed
        terms[:, rewards.TIME] = 1.0
        terms[:, rewards.CRASH] = crash | spin | stall
        terms[:, rewards.DRIFT] = rewards.drift_term(
            rear_slip_angle(self.state, p),
            self.state.vx,
            progress,
            drifting,
            s.blend_speed,
            self.agent_dt,
            s.drift_reward,
        )
        terms[:, rewards.JERK] = jerk
        terms[:, rewards.G_FORCE] = rewards.g_force_term(self.accel, self.agent_dt)
        terms[:, rewards.DANGER] = danger * self.agent_dt
        reward = rewards.combine(terms, self.car_weights)

        self._observe(scan_mask=(self.steps % self.scan_every == 0))
        final_obs = self._delayed_obs()
        done = terminated | truncated
        episode_steps = self.steps.copy()
        episode_progress = self.travelled.copy()
        if done.any():
            self._reset_cars(done)
        return Step(
            obs=self._delayed_obs(),
            reward=reward,
            terms=terms,
            terminated=terminated,
            truncated=truncated,
            final_obs=final_obs,
            end=end,
            episode_steps=episode_steps,
            episode_progress=episode_progress,
        )

    # --- internals ---

    def _allocate(self) -> None:
        n, s = self.n, self.settings
        self.state = CarState.zeros(n)
        self.direction = np.ones(n)
        self.segment = np.full(n, -1, dtype=np.int64)
        self.s = np.zeros(n)
        self.lateral = np.zeros(n)
        self.travelled = np.zeros(n)
        self.best = np.zeros(n)
        self.stall_time = np.zeros(n)
        self.steps = np.zeros(n, dtype=np.int64)
        self.scan = np.zeros((n, s.lidar.beams))
        self.last_controls = np.zeros((n, 3))
        # the felt readings of past observations, newest first (`memory`)
        self.history = np.zeros((n, s.memory * s.memory_every, FELT), dtype=np.float32)
        # what it saw, the same way (`seen_memory`)
        self.seen = np.zeros((n, s.seen_memory * s.memory_every, seen_size(s)), np.float32)
        self.accel: Array = np.zeros((n, 2))  # forward and sideways, m/s², car frame
        self._last_v: Array = np.zeros((n, 2))
        self.car_weights: Array = np.tile(self.weights, (n, 1))
        self.car_drift: np.ndarray = np.full(n, s.drift)
        # per car: packed physics, the factors they were drawn with (mass, grip, power,
        # steer rate), LiDAR noise and delays; all the profile's own without randomisation
        self.car_grip_p: Array = np.tile(self.grip, (n, 1))
        self.car_drift_p: Array = np.tile(self.drift, (n, 1))
        self.car_factors: Array = np.ones((n, 4))
        self.car_noise: Array = np.full(n, s.lidar.noise)
        self.imu_bias: Array = np.zeros((n, 3))  # yaw rate, ax, ay
        self.action_delays: np.ndarray = np.full(n, s.action_delay)
        self.observation_delays: np.ndarray = np.full(n, s.observation_delay)
        # disturbances (DisturbanceSettings): the step each kind sets in at (NEVER if it doesn't
        # this episode; columns PULL, BRAKE_FAILURE, SENSITIVITY, HIDDEN) and what it does:
        # steering bias, braking force kept, steering and throttle gains, inputs that read 0
        self.disturb_at: np.ndarray = np.full((n, 4), NEVER, dtype=np.int64)
        self.pull: Array = np.zeros(n)
        self.brake_kept: Array = np.ones(n)
        self.gain: Array = np.ones((n, 2))
        self.hidden: np.ndarray = np.zeros((n, self.obs_size), dtype=bool)
        r = s.randomise
        size = s.action_delay + r.extra_action_delay + 1
        self._actions: deque[Array] = deque([np.zeros((n, 3)) for _ in range(size)], size)
        size = s.observation_delay + r.extra_observation_delay + 1
        empty = np.zeros((n, self.obs_size), dtype=np.float32)
        self._obs: deque[np.ndarray] = deque([empty.copy() for _ in range(size)], size)

    def _reset_cars(self, mask: np.ndarray) -> None:
        s, track, k = self.settings, self.track, int(mask.sum())
        if track.scenario is not None and track.closed:
            self._scenario_start(mask, k)
        else:
            self._random_start(mask, k)
        self.segment[mask] = -1
        if self.sampler is not None:
            self.car_weights[mask], self.car_drift[mask] = self.sampler(self.rng, k)
        if s.randomise.active:
            self._randomise(mask, k)
        if self.disturbances.active:
            self._draw_disturbances(mask, k)
        seg, arc, lat = track.project_many(
            self.state.x[mask], self.state.y[mask], self.segment[mask]
        )
        self.segment[mask], self.s[mask], self.lateral[mask] = seg, arc, lat
        self.travelled[mask] = self.best[mask] = self.stall_time[mask] = 0.0
        self.steps[mask] = 0
        self.last_controls[mask] = 0.0
        self.history[mask] = 0.0
        self.seen[mask] = 0.0
        self.accel[mask] = 0.0
        # a scenario may start a car moving: that isn't an acceleration the IMU feels
        self._last_v[mask] = np.column_stack([self.state.vx[mask], self.state.vy[mask]])
        for a in self._actions:
            a[mask] = 0.0
        fresh = self._observe(scan_mask=mask, rows=mask)
        for o in self._obs:
            o[mask] = fresh[mask]

    def _random_start(self, mask: np.ndarray, k: int) -> None:
        s, track = self.settings, self.track
        if track.closed:
            start = (
                self.rng.uniform(0, track.length, k)
                if s.random_start
                else np.full(k, float(track._s[track.spec.start_index]))
            )
            direction = (
                self.rng.choice([-1.0, 1.0], k)
                if s.both_directions
                else np.full(k, float(track.spec.start_direction))
            )
        else:
            # open tracks are driven from one end to the other
            direction = self.rng.choice([-1.0, 1.0], k) if s.both_directions else np.ones(k)
            start = np.where(direction > 0, 0.0, track.length)
            # start a car length in so the nose isn't past the end
            start = start + direction * self.params.length
        poses = [track.pose_at(float(a), int(d)) for a, d in zip(start, direction, strict=True)]
        self.state.reset(
            mask,
            np.array([q.x for q in poses]),
            np.array([q.y for q in poses]),
            np.array([q.yaw for q in poses]),
        )
        self.direction[mask] = direction

    def _scenario_start(self, mask: np.ndarray, k: int) -> None:
        """Place the masked cars as the track's scenario says (`scenarios.Start`)."""
        track, rng = self.track, self.rng
        assert track.scenario is not None
        st = track.scenario.start

        def draw(lo_hi: tuple[float, float]) -> Array:
            return rng.uniform(lo_hi[0], lo_hi[1], k)

        start = draw(st.s) * track.length
        direction = np.asarray(
            np.full(k, float(st.direction))
            if st.direction
            else rng.choice([-1.0, 1.0], k).astype(np.float64)
        )
        heading, lateral, speed, yaw_rate = (
            draw(r) for r in (st.heading, st.lateral, st.speed, st.yaw_rate)
        )
        x, y, yaw = start_poses(track, start, direction, heading, lateral, self.params.width)
        self.state.reset(mask, x, y, yaw)
        self.state.vx[mask] = self.state.wheel[mask] = speed
        self.state.yaw_rate[mask] = yaw_rate
        self.direction[mask] = direction

    def _update_progress(self) -> Array:
        seg, arc, lat = self.track.project_many(self.state.x, self.state.y, self.segment)
        progress = self.track.progress_delta(self.s, arc) * self.direction
        self.segment, self.s, self.lateral = seg, arc, lat
        self.travelled += progress
        gained = self.travelled >= self.best + self.settings.stall_progress
        self.best = np.where(gained, self.travelled, self.best)
        self.stall_time = np.where(gained, 0.0, self.stall_time + self.agent_dt)
        return np.asarray(progress)

    def _observe(self, scan_mask: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Build the current observation and push it into the delay line."""
        s, p, st = self.settings, self.params, self.state
        if scan_mask.any():
            self.scan[scan_mask] = self.lidar.scan(
                self.track,
                st.subset(scan_mask),
                self.rng,
                self.car_noise[scan_mask],
                self.world_discs(),
            )

        motion = np.column_stack(
            [
                # the hardware profile only has the wheel encoder, which locked wheels stop
                (st.wheel if s.observation == "hardware" else st.vx) / p.max_speed,
                st.vy / p.max_speed,
                st.yaw_rate / self.max_yaw_rate,
                self.accel / ACCEL_SCALE,
            ]
        )
        motion[:, 2:] += self.imu_bias
        if s.motion_noise > 0:
            motion = motion + s.motion_noise * self.rng.standard_normal(motion.shape)
        parts = [self.scan / s.lidar.max_range, motion[:, :1]]
        if s.observation == "sim":
            parts.append(motion[:, 1:2])
        parts += [motion[:, 2:3]]
        if s.observation == "hardware":
            parts.append(motion[:, 3:5])  # the IMU's accelerometer
        parts += [
            (st.steer / p.max_steer)[:, None],
            self.last_controls[:, 1:3],
        ]
        if s.observation == "sim":
            heading = self.track.headings[self.segment] + np.where(self.direction < 0, math.pi, 0)
            error = np.mod(st.yaw - heading + math.pi, 2 * math.pi) - math.pi
            half_width = self.track.width[self.segment] / 2
            parts += [
                (error / math.pi)[:, None],
                (self.lateral * self.direction / half_width)[:, None],
            ]
        for d in s.surface_ahead:  # how much grip is missing there: 0 normal road
            x, y = st.x + np.cos(st.yaw) * d, st.y + np.sin(st.yaw) * d
            parts.append((1 - grip_at(self.patches, x, y))[:, None])
        if s.gates.per_10m > 0 and s.gates.signal:
            parts.append(
                gates.signal(
                    self.gates,
                    self.gate_phase,
                    float(self.agent_steps),
                    self.s,
                    self.direction,
                    self.track.length,
                )
            )
        if s.obstacles.per_10m > 0 and s.obstacles.sense:
            parts.append(
                sensed(self.discs, self.disc_velocity, st.x, st.y, st.yaw, s.obstacles.sense)
            )
        if s.memory:
            parts.append(self.history[:, s.memory_every - 1 :: s.memory_every].reshape(self.n, -1))
        if s.seen_memory:
            parts.append(self.seen[:, s.memory_every - 1 :: s.memory_every].reshape(self.n, -1))
        obs = np.clip(np.hstack(parts), -OBS_LIMIT, OBS_LIMIT).astype(np.float32)
        if self.disturbances.active:  # sensor dropout
            dark = self.hidden & (self.steps >= self.disturb_at[:, HIDDEN])[:, None]
            obs[dark] = 0.0
        if s.memory:  # this observation becomes the newest memory (of the restarted cars only)
            keep = np.ones(self.n, bool) if rows is None else rows
            felt = obs[:, s.lidar.beams : s.lidar.beams + FELT]
            self.history[keep] = np.concatenate([felt[keep, None], self.history[keep, :-1]], axis=1)
        if s.seen_memory:
            keep = np.ones(self.n, bool) if rows is None else rows
            now = seen_part(s, obs)
            self.seen[keep] = np.concatenate([now[keep, None], self.seen[keep, :-1]], axis=1)
        if rows is None:
            self._obs.append(obs)
        return obs

    def _delayed_obs(self) -> np.ndarray:
        return self._delayed(self._obs, self.observation_delays).copy()

    def _delayed(self, line: deque[np.ndarray], delays: np.ndarray) -> np.ndarray:
        """Each car's row from `delays` steps back; the newest entry is last."""
        if len(line) == 1 or (delays == len(line) - 1).all():
            return line[0]
        return np.stack(line)[len(line) - 1 - delays, np.arange(self.n)]

    def _randomise(self, mask: np.ndarray, k: int) -> None:
        s, r, rng = self.settings, self.settings.randomise, self.rng
        f = np.column_stack(
            [rng.uniform(*lo_hi, k) for lo_hi in (r.mass, r.grip, r.power, r.steer_rate)]
        )
        mass, grip, power, steer = f.T
        self.car_factors[mask] = f
        g = np.tile(self.grip, (k, 1))  # see grip_params and drift_params for the order
        g[:, 3] *= steer
        g[:, 6:8] *= power[:, None]
        self.car_grip_p[mask] = g
        d = np.tile(self.drift, (k, 1))
        d[:, 3:5] *= mass[:, None]  # mass and yaw inertia
        d[:, 5] *= grip
        d[:, 9] *= steer
        d[:, 12:14] *= power[:, None]
        self.car_drift_p[mask] = d
        if r.lidar_noise is not None:
            self.car_noise[mask] = rng.uniform(*r.lidar_noise, k)
        if r.imu_bias > 0:
            self.imu_bias[mask] = r.imu_bias * rng.standard_normal((k, 3))
        self.action_delays[mask] = s.action_delay + rng.integers(0, r.extra_action_delay + 1, k)
        self.observation_delays[mask] = s.observation_delay + rng.integers(
            0, r.extra_observation_delay + 1, k
        )

    def _draw_disturbances(self, mask: np.ndarray, k: int) -> None:
        """Which disturbances the masked cars' new episodes get, when, and how bad."""
        s, d, rng = self.settings, self.disturbances, self.rng
        lo, hi = onset_steps(s, d)
        at = rng.integers(lo, hi + 1, (k, 4))
        happens = rng.random((k, 4)) < [d.pull, d.brake_failure, d.sensitivity, d.hidden]
        self.disturb_at[mask] = np.where(happens, at, NEVER)
        self.pull[mask] = rng.uniform(*d.pull_size, k) * rng.choice([-1.0, 1.0], k)
        self.brake_kept[mask] = rng.uniform(*d.brake_kept, k)
        self.gain[mask] = np.column_stack(
            [rng.uniform(*d.steer_gain, k), rng.uniform(*d.throttle_gain, k)]
        )
        beams = s.lidar.beams
        share = rng.uniform(*d.hidden_beams, k)
        rank = rng.random((k, beams)).argsort(axis=1).argsort(axis=1)  # a random order
        hidden = np.zeros((k, self.obs_size), dtype=bool)
        hidden[:, :beams] = rank < np.round(share * beams)[:, None]
        hidden[:, beams : beams + motion_inputs(s)] = (rng.random(k) < d.hidden_motion)[:, None]
        self.hidden[mask] = hidden

    def _disturb(self, c: Controls) -> None:
        """Apply the cars' active disturbances to the controls, in place."""
        on = self.steps[:, None] >= self.disturb_at
        gain = np.where(on[:, SENSITIVITY, None], self.gain, 1.0)
        pull = np.where(on[:, PULL], self.pull, 0.0)
        c.steer[:] = np.clip(c.steer * gain[:, 0] + pull, -1, 1)
        c.throttle[:] = np.clip(c.throttle * gain[:, 1], -1, 1)
        kept = np.where(on[:, BRAKE_FAILURE], self.brake_kept, 1.0)
        braking = (c.throttle < 0) & (self.state.vx > STOP_SPEED)
        c.throttle[:] = np.where(braking, c.throttle * kept, c.throttle)
        c.handbrake[:] = c.handbrake * kept

    def _make_car_context(self) -> Array:
        """The car's part of the context; drift on/off and the reward weights follow it."""
        s, p = self.settings, self.params
        values = [
            p.length / REF_LENGTH - 1,
            p.width / REF_WIDTH - 1,
            p.mass / REF_MASS - 1,
        ]
        if s.observation == "sim":
            values.append(p.mu - 1)
        values.append(p.max_speed / REF_SPEED - 1)
        return np.array(values, dtype=np.float32)
