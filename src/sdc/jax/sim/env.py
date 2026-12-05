"""`sim/env.py`: `BatchedEnv` in JAX, thousands of cars each on its own track.

`reset` and `step` are pure and jit-compile; the NumPy env works out everything static.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.collision import outline_samples
from sdc.sim.env import (
    BRAKE_FAILURE,
    HIDDEN,
    NEVER,
    OBS_LIMIT,
    PULL,
    SENSITIVITY,
    BatchedEnv,
    End,
    FELT,
    EnvSettings,
    motion_inputs,
)
from sdc.sim.lidar import beam_angles
from sdc.sim.physics import GRAVITY, STOP_SPEED, drift_params, grip_params
from sdc.sim.track import Track

from . import collision, lidar
from .physics import Cars, step_drift, step_grip
from .track import DISTURB, disturbances, pose_at, project, stack_tracks, wrap

DISTURBANCE = ("disturb_at", "pull", "brake_kept", "gain", "hidden")  # `Cars` fields


class Step(NamedTuple):
    obs: jax.Array  # after resets
    terms: jax.Array  # (cars, len(rewards.TERMS))
    terminated: jax.Array
    truncated: jax.Array
    final_obs: jax.Array  # what each car saw as its episode ended
    end: jax.Array
    episode_progress: jax.Array  # metres, of the episode that just ended or so far
    episode_laps: jax.Array  # the same in laps of its track


class JaxEnv:
    """Static settings and device arrays; `reset` and `step` are pure and jit-compile."""

    def __init__(
        self,
        car: Car,
        tracks: list[Track],
        settings: EnvSettings,
        cars: int,
        weights: Sequence[float] | None = None,
    ) -> None:
        """`weights`: the chance of each track as a car starts an episode; None, all alike.
        Tracks carrying a scenario (`Track.scenario`) start cars and disturb them its way."""
        s = self.settings = settings
        if s.observation != "sim" or s.action_delay or s.observation_delay:
            raise SettingsError("the JAX env has the 'sim' observation and no delays")
        if s.randomise.active or s.obstacles.per_10m > 0 or s.lidar.sweep:
            raise SettingsError("the JAX env has no randomisation, obstacles or LiDAR sweep")
        self.n = cars
        self.tracks = stack_tracks(tracks, s)
        self.disturbed = any(disturbances(t, s).active for t in tracks)
        self.scenarios = any(t.scenario is not None for t in tracks)
        self.logits = None
        if weights is not None and len(set(weights)) > 1:
            if len(weights) != len(tracks):
                raise SettingsError("one weight per track")
            self.logits = jnp.log(jnp.asarray(weights) / sum(weights))
        # the NumPy env works out everything that doesn't change, the context included
        ref = BatchedEnv(car, tracks[0], s.replace(cars=1), seed=0)
        self.params = p = ref.params
        self.obs_size, self.context_size = ref.obs_size, ref.context_size
        self.context = jnp.asarray(np.tile(ref.context, (cars, 1)))
        # the car's part and the drift flag; the reward weights follow, per car (`contexts`)
        self.car_context = jnp.asarray(ref.context[0, : -len(rewards.TERMS)])
        self.weights = s.rewards.vector()
        self.grip = tuple(float(v) for v in grip_params(p))
        self.drift = tuple(float(v) for v in drift_params(p, s.blend_speed))
        self.max_yaw_rate = ref.max_yaw_rate
        self.samples = jnp.asarray(outline_samples(car.footprint, s.collision_spacing))
        self.radius = float(np.max(np.linalg.norm(np.asarray(self.samples), axis=1)))
        self.mount = ref.lidar.mount
        self.angles = jnp.asarray(beam_angles(s.lidar.beams, s.lidar.fov_deg))
        self.scan_every = ref.scan_every
        self.dt, self.agent_dt = ref.dt, ref.agent_dt

    # --- the simulator pieces, on this env's tracks and car ---

    def clearance(self, c: Cars) -> jax.Array:
        return collision.clearance(self.tracks, self.samples, self.radius, c)

    def lidar(self, c: Cars, key: jax.Array | None = None) -> jax.Array:
        return lidar.scan(self.tracks, self.settings.lidar, self.mount, self.angles, c, key)

    def grip_at(self, c: Cars, x: jax.Array, y: jax.Array) -> jax.Array:
        """`surface.grip_at` on each car's own track: the grip factor at (x, y)."""
        found = self.tracks.patches[c.track]  # (cars, K, 4)
        dist = jnp.hypot(x[:, None] - found[..., 0], y[:, None] - found[..., 1])
        inside = jnp.clip(1 - dist / found[..., 2], 0.0, 1.0)
        return jnp.min(1 - inside * (1 - found[..., 3]), axis=1)

    def remember(self, c: Cars, obs: jax.Array) -> Cars:
        """`obs` becomes the newest memory (`EnvSettings.memory`)."""
        if not self.settings.memory:
            return c
        b = self.settings.lidar.beams
        felt = obs[:, None, b : b + FELT]
        return c._replace(history=jnp.concatenate([felt, c.history[:, :-1]], axis=1))

    def observe(self, c: Cars, key: jax.Array) -> jax.Array:
        """`BatchedEnv._observe` for the "sim" observation."""
        s, p, tr = self.settings, self.params, self.tracks
        motion = jnp.stack(
            [c.vx / p.max_speed, c.vy / p.max_speed, c.yaw_rate / self.max_yaw_rate], axis=1
        )
        if s.motion_noise > 0:
            motion = motion + s.motion_noise * jax.random.normal(key, motion.shape, motion.dtype)
        heading = tr.heading[c.track, c.segment] + jnp.where(c.direction < 0, math.pi, 0.0)
        error = wrap(c.yaw - heading)
        half_width = tr.width[c.track, c.segment] / 2
        parts = [
            c.scan / s.lidar.max_range,
            motion,
            (c.steer / p.max_steer)[:, None],
            c.controls[:, 1:3],
            (error / math.pi)[:, None],
            (c.lateral * c.direction / half_width)[:, None],
        ]
        for d in s.surface_ahead:  # how much grip is missing there: 0 normal road
            x, y = c.x + jnp.cos(c.yaw) * d, c.y + jnp.sin(c.yaw) * d
            parts.append((1 - self.grip_at(c, x, y))[:, None])
        if s.memory:
            parts.append(c.history[:, s.memory_every - 1 :: s.memory_every].reshape(self.n, -1))
        obs = jnp.concatenate(parts, axis=1)
        obs = jnp.clip(obs, -OBS_LIMIT, OBS_LIMIT).astype(jnp.float32)
        if self.disturbed:  # sensor dropout
            dark = c.hidden & (c.steps >= c.disturb_at[:, HIDDEN])[:, None]
            obs = jnp.where(dark, 0.0, obs)
        return obs

    def disturbances(self, key: jax.Array, track: jax.Array) -> tuple[jax.Array, ...]:
        """`BatchedEnv._draw_disturbances` for every car, each with its track's disturbance
        settings: `Cars`' disturbance fields."""
        s, n, tr = self.settings, self.n, self.tracks
        if not self.disturbed:
            return self._undisturbed()
        row = tr.disturb[track]  # (n, len(DISTURB))

        def column(name: str) -> jax.Array:
            return row[:, DISTURB.index(name)]

        def pair(name: str) -> tuple[jax.Array, jax.Array]:
            i = DISTURB.index(name)
            return row[:, i], row[:, i + 1]

        k = jax.random.split(key, 10)
        lo, hi = tr.onset[track, 0], tr.onset[track, 1]
        at = jax.random.randint(k[0], (n, 4), lo[:, None], hi[:, None] + 1, jnp.int32)
        happens = jax.random.uniform(k[1], (n, 4)) < row[:, :4]
        uniform = lambda key, lo_hi: jax.random.uniform(  # noqa: E731
            key, (n,), minval=lo_hi[0], maxval=lo_hi[1]
        )
        side = jnp.where(jax.random.bernoulli(k[3], 0.5, (n,)), 1.0, -1.0)
        beams = s.lidar.beams
        share = uniform(k[6], pair("hidden_beams"))
        rank = jnp.argsort(jnp.argsort(jax.random.uniform(k[7], (n, beams)), axis=1), axis=1)
        motion = jax.random.uniform(k[8], (n,)) < column("hidden_motion")
        hidden = jnp.concatenate(
            [
                rank < jnp.round(share * beams)[:, None],
                jnp.repeat(motion[:, None], motion_inputs(s), axis=1),
                jnp.zeros((n, self.obs_size - beams - motion_inputs(s)), bool),
            ],
            axis=1,
        )
        return (
            jnp.where(happens, at, NEVER),
            uniform(k[2], pair("pull_size")) * side,
            uniform(k[4], pair("brake_kept")),
            jnp.stack([uniform(k[5], pair("steer_gain")), uniform(k[9], pair("throttle_gain"))], 1),
            hidden,
        )

    def _undisturbed(self) -> tuple[jax.Array, ...]:
        n = self.n
        return (
            jnp.full((n, 4), NEVER, jnp.int32),
            jnp.zeros(n),
            jnp.ones(n),
            jnp.ones((n, 2)),
            jnp.zeros((n, self.obs_size), bool),
        )

    def _disturb(self, c: Cars, u: jax.Array) -> jax.Array:
        """`BatchedEnv._disturb`: the controls that reach the car."""
        on = c.steps[:, None] >= c.disturb_at
        gain = jnp.where(on[:, SENSITIVITY, None], c.gain, 1.0)
        pull = jnp.where(on[:, PULL], c.pull, 0.0)
        steer = jnp.clip(u[:, 0] * gain[:, 0] + pull, -1.0, 1.0)
        throttle = jnp.clip(u[:, 1] * gain[:, 1], -1.0, 1.0)
        kept = jnp.where(on[:, BRAKE_FAILURE], c.brake_kept, 1.0)
        braking = (throttle < 0) & (c.vx > STOP_SPEED)
        throttle = jnp.where(braking, throttle * kept, throttle)
        return jnp.stack([steer, throttle, u[:, 2] * kept], axis=1)

    def _place(
        self, c: Cars, mask: jax.Array, key: jax.Array, logits: jax.Array | None = None
    ) -> Cars:
        """Fresh episodes for the masked cars: a random track (by `logits`, else the env's
        weights), and a start on it as its row of `Tracks.start` says (anywhere, either way
        round, for a track without a scenario)."""
        s, tr, n = self.settings, self.tracks, self.n
        k1, k2, k3 = jax.random.split(key, 3)
        logits = self.logits if logits is None else logits
        if logits is None:
            track = jax.random.randint(k1, (n,), 0, tr.length.shape[0])
        else:
            track = jax.random.categorical(k1, logits, shape=(n,))
        if not s.random_start:
            raise SettingsError("the JAX env starts cars at random points")
        st = tr.start[track]  # (n, len(START))
        u = jax.random.uniform(k2, (n,))
        start = (st[:, 0] + u * (st[:, 1] - st[:, 0])) * tr.length[track]
        either = jnp.where(jax.random.bernoulli(k3, 0.5, (n,)), 1.0, -1.0)
        direction = jnp.where(st[:, 2] == 0, either, st[:, 2])
        x, y, yaw, i = pose_at(tr, track, start, direction)
        zero = jnp.zeros(n)
        speed = yaw_rate = zero
        if self.scenarios:  # turned, off the centre line, moving: keys of their own
            k = jax.random.split(jax.random.fold_in(key, 2), 4)
            heading, lateral, speed, yaw_rate = (
                jax.random.uniform(k[j], (n,), minval=st[:, 3 + 2 * j], maxval=st[:, 4 + 2 * j])
                for j in range(4)
            )
            half = tr.width[track, i] / 2
            room = jnp.maximum(half - self.params.width / 2 - 0.05, 0.0)
            off = jnp.clip(lateral * half, -room, room)
            x, y = x - jnp.sin(yaw) * off, y + jnp.cos(yaw) * off
            yaw = wrap(yaw + heading)
        seg, arc, lat = project(tr, track, x, y, i)
        fresh = Cars(
            x, y, yaw, speed, zero, yaw_rate, zero, zero, zero, zero, speed,
            track=track, segment=seg, s=arc, lateral=lat, direction=direction,
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros_like(c.scan), controls=jnp.zeros_like(c.controls),
            history=jnp.zeros_like(c.history),
            # a key of its own, so the draws above stay what they were without disturbances
            **dict(
                zip(DISTURBANCE, self.disturbances(jax.random.fold_in(key, 1), track), strict=True)
            ),
        )  # fmt: skip
        return blend(mask, fresh, c)

    # --- public ---

    def reset(self, key: jax.Array) -> tuple[Cars, jax.Array]:
        n, beams = self.n, self.settings.lidar.beams
        zero = jnp.zeros(n)
        blank = Cars(
            *(zero for _ in range(11)), track=jnp.zeros(n, jnp.int32),
            segment=jnp.zeros(n, jnp.int32), s=zero, lateral=zero, direction=jnp.ones(n),
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros((n, beams)), controls=jnp.zeros((n, 3)),
            history=jnp.zeros((n, self.settings.memory * self.settings.memory_every, FELT)),
            **dict(zip(DISTURBANCE, self._undisturbed(), strict=True)),
        )  # fmt: skip
        k1, k2, k3 = jax.random.split(key, 3)
        c = self._place(blank, jnp.ones(n, bool), k1)
        c = c._replace(scan=self.lidar(c, k3))
        obs = self.observe(c, k2)
        return self.remember(c, obs), obs

    def step(
        self,
        c: Cars,
        actions: jax.Array,
        key: jax.Array,
        logits: jax.Array | None = None,
        restart: tuple[Cars, jax.Array] | None = None,
    ) -> tuple[Cars, Step]:
        """`BatchedEnv.step` with (cars, 3) actions: steer, throttle -1..1, handbrake 0..1.
        Cars starting over pick their track by `logits` (None: the env's weights); with
        `restart`, (states, mask), the masked ones start from those states instead."""
        s, p, tr = self.settings, self.params, self.tracks
        u = jnp.clip(actions, -1.0, 1.0)
        u = u.at[:, 2].set(jnp.maximum(u[:, 2], 0.0))
        if s.drift:
            mu = self.drift[5] * self.grip_at(c, c.x, c.y)
        # what reaches the wheels; the policy (and the jerk term) see what it chose
        w = self._disturb(c, u) if self.disturbed else u

        def substep(_: int, carry: tuple[Cars, jax.Array]) -> tuple[Cars, jax.Array]:
            c, crash = carry
            if s.drift:
                c = step_drift(c, w, self.drift, mu, self.dt)
            else:
                c = step_grip(c, w, self.grip, self.dt)
            hit = self.clearance(c) <= 0
            c = c._replace(
                vx=jnp.where(hit, 0.0, c.vx),
                vy=jnp.where(hit, 0.0, c.vy),
                yaw_rate=jnp.where(hit, 0.0, c.yaw_rate),
            )
            return c, crash | hit

        before = c
        c, crash = jax.lax.fori_loop(0, s.substeps, substep, (c, jnp.zeros(self.n, bool)))
        c = c._replace(controls=u)
        # comfort, as rewards.jerk_term and g_force_term: the IMU's body acceleration
        jerk = jnp.abs(u[:, 0] - before.controls[:, 0]) + jnp.abs(u[:, 1] - before.controls[:, 1])
        ax = (c.vx - before.vx) / self.agent_dt - c.vy * c.yaw_rate
        ay = (c.vy - before.vy) / self.agent_dt + c.vx * c.yaw_rate
        g = jnp.minimum(jnp.hypot(ax, ay) / GRAVITY, rewards.G_LIMIT) * self.agent_dt

        seg, arc, lat = project(tr, c.track, c.x, c.y, c.segment)
        length = tr.length[c.track]
        ds = arc - c.s
        progress = ((ds + length / 2) % length - length / 2) * c.direction
        travelled = c.travelled + progress
        gained = travelled >= c.best + s.stall_progress
        c = c._replace(
            segment=seg, s=arc, lateral=lat, travelled=travelled,
            best=jnp.where(gained, travelled, c.best),
            stall_time=jnp.where(gained, 0.0, c.stall_time + self.agent_dt),
            steps=c.steps + 1,
        )  # fmt: skip

        body_slip = jnp.abs(jnp.arctan2(c.vy, jnp.abs(c.vx) + 1e-9))
        spin = (body_slip > math.radians(s.drift_reward.spin_deg)) & (c.vx > s.blend_speed)
        stall = c.stall_time >= tr.stall[c.track]
        end = jnp.where(crash, End.CRASH, jnp.where(spin, End.SPIN, jnp.where(stall, End.STALL, 0)))
        terminated = end != End.NONE
        truncated = ~terminated & (c.steps >= s.max_steps)
        end = jnp.where(truncated, End.TIME, end)

        vx_safe = jnp.where(jnp.abs(c.vx) < 1e-6, 1e-6, c.vx)
        rear_slip = jnp.arctan2(-(c.vy - p.lr * c.yaw_rate), jnp.abs(vx_safe))
        d = s.drift_reward
        lo, hi = math.radians(d.slip_min_deg), math.radians(d.slip_max_deg)
        controlled = jnp.clip((jnp.abs(rear_slip) - lo) / (hi - lo), 0.0, 1.0)
        drift = d.cap * controlled * jnp.maximum(c.vx, 0.0) * self.agent_dt
        drift = jnp.where((progress > 0) & (c.vx > s.blend_speed) & s.drift, drift, 0.0)
        terms = jnp.stack(
            [progress, c.vx / p.max_speed, jnp.ones(self.n), crash | spin | stall, drift, jerk, g],
            axis=1,
        )
        k1, k2, k3, k4 = jax.random.split(key, 4)
        done = terminated | truncated
        episode_progress = c.travelled
        episode_laps = c.travelled / tr.length[c.track]
        # one LiDAR pass for both: the cars due a scan, and the ones starting over where they
        # start. The last observation of an ended episode keeps its previous scan
        final_obs = self.observe(c, k2)
        c = self._place(c, done, k3, logits)
        if restart is not None:
            c = blend(done & restart[1], restart[0], c)
        due = (c.steps % self.scan_every == 0) | done
        c = c._replace(scan=jnp.where(due[:, None], self.lidar(c, k1), c.scan))
        obs = self.observe(c, k4)
        c = self.remember(c, obs)
        return c, Step(
            obs, terms, terminated, truncated, final_obs, end, episode_progress, episode_laps
        )

    def contexts(self, weights: jax.Array) -> jax.Array:
        """`BatchedEnv.context` for cars driving with their own reward weights (rows, T)."""
        w = weights / jnp.abs(weights).sum(axis=-1, keepdims=True)
        car = jnp.broadcast_to(self.car_context, (*w.shape[:-1], self.car_context.shape[0]))
        return jnp.concatenate([car, w], axis=-1).astype(jnp.float32)

    def reward(self, terms: jax.Array) -> jax.Array:
        """`rewards.combine` with the env's weights."""
        w = jnp.asarray(self.weights, terms.dtype)
        signs = jnp.asarray(rewards.SIGNS, terms.dtype)
        return (terms * w * signs).sum(axis=-1) / jnp.abs(w).sum()


def blend(mask: jax.Array, new: Cars, old: Cars) -> Cars:
    """`new` for the masked cars, `old` for the rest."""
    pick = lambda a, b: jnp.where(mask.reshape(mask.shape + (1,) * (b.ndim - 1)), a, b)  # noqa: E731
    return jax.tree.map(pick, new, old)
