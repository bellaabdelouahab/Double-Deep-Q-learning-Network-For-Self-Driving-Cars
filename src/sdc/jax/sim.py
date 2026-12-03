"""`BatchedEnv` in JAX: thousands of cars, each on its own track, stepped on the GPU.

The same physics, LiDAR, collision, progress and rewards as `sdc.sim`, written on whole
arrays so a step jit-compiles. It covers what the trainers use: closed tracks, the "sim"
observation, grip or drift, low-grip patches. Delays, randomisation, obstacles and the
hardware observation stay with the NumPy env for now (`JaxEnv` refuses them).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.collision import outline_samples
from sdc.sim.env import OBS_LIMIT, BatchedEnv, End, EnvSettings
from sdc.sim.lidar import HIT_TOLERANCE, MAX_STEPS, beam_angles
from sdc.sim.physics import GRAVITY, ROLLING_DRAG, STOP_SPEED, drift_params, grip_params
from sdc.sim.surface import patches
from sdc.sim.track import Track

WINDOW = 8  # segments searched each side of a car's last one, as Track.project_many


class Tracks(NamedTuple):
    """Every track's map and centre line, padded to the largest and stacked."""

    sdf: jax.Array  # (T, H, W)
    size: jax.Array  # (T, 2) rows, cols actually used
    origin: jax.Array  # (T, 2)
    line: jax.Array  # (T, P, 2) centre line points
    cum: jax.Array  # (T, P + 1) arc length at each point
    points: jax.Array  # (T,) centre line points (= segments, closed)
    width: jax.Array  # (T, P)
    heading: jax.Array  # (T, P)
    length: jax.Array  # (T,)
    patches: jax.Array  # (T, K, 4) x, y, radius, grip; padding has grip 1


def stack_tracks(tracks: list[Track], env: EnvSettings) -> tuple[Tracks, float]:
    """The tracks as one `Tracks`, and their shared grid resolution."""
    if any(not t.closed for t in tracks):
        raise SettingsError("the JAX env drives closed tracks only")
    res = {t.resolution for t in tracks}
    if len(res) != 1:
        raise SettingsError("the JAX env needs every track on the same grid resolution")
    rows = max(t.sdf.shape[0] for t in tracks)
    cols = max(t.sdf.shape[1] for t in tracks)
    points = max(len(t.centerline) for t in tracks)
    found = [patches(t, env.surface) for t in tracks]
    k = max(1, *(len(p) for p in found))

    def pad(a: np.ndarray, shape: tuple[int, ...], value: float = 0.0) -> np.ndarray:
        out = np.full(shape, value)
        out[tuple(slice(0, n) for n in a.shape)] = a
        return out

    no_patch = np.array([0.0, 0.0, 1.0, 1.0])
    return (
        Tracks(
            sdf=jnp.asarray(np.stack([pad(t.sdf, (rows, cols)) for t in tracks])),
            size=jnp.asarray([t.sdf.shape for t in tracks]),
            origin=jnp.asarray(np.stack([t.origin for t in tracks])),
            line=jnp.asarray(np.stack([pad(t.centerline, (points, 2)) for t in tracks])),
            cum=jnp.asarray(np.stack([pad(t._s, (points + 1,)) for t in tracks])),
            points=jnp.asarray([len(t.centerline) for t in tracks]),
            width=jnp.asarray(np.stack([pad(t.width, (points,), 1.0) for t in tracks])),
            heading=jnp.asarray(np.stack([pad(t.headings, (points,)) for t in tracks])),
            length=jnp.asarray([t.length for t in tracks]),
            patches=jnp.asarray(
                np.stack([np.vstack([p, np.tile(no_patch, (k - len(p), 1))]) for p in found])
            ),
        ),
        res.pop(),
    )


class Cars(NamedTuple):
    """Car and episode state, one entry per car, as `CarState` plus `BatchedEnv`'s own."""

    x: jax.Array
    y: jax.Array
    yaw: jax.Array
    vx: jax.Array
    vy: jax.Array
    yaw_rate: jax.Array
    steer: jax.Array
    drive: jax.Array
    slip_f: jax.Array
    slip_r: jax.Array
    wheel: jax.Array
    track: jax.Array  # int
    segment: jax.Array  # int
    s: jax.Array
    lateral: jax.Array
    direction: jax.Array
    travelled: jax.Array
    best: jax.Array
    stall_time: jax.Array
    steps: jax.Array  # int
    scan: jax.Array  # (cars, beams)
    controls: jax.Array  # (cars, 3) last applied


class Step(NamedTuple):
    obs: jax.Array  # after resets
    terms: jax.Array  # (cars, 5)
    terminated: jax.Array
    truncated: jax.Array
    final_obs: jax.Array  # what each car saw as its episode ended
    end: jax.Array
    episode_progress: jax.Array  # metres, of the episode that just ended or so far
    episode_laps: jax.Array  # the same in laps of its track


# --- maps ---


def sdf_at(tr: Tracks, res: float, t: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
    """`field.sdf_at` for points (...) on tracks `t` (broadcast with them)."""
    rows, cols = tr.size[t, 0], tr.size[t, 1]
    cx = (x - tr.origin[t, 0]) / res - 0.5
    cy = (y - tr.origin[t, 1]) / res - 0.5
    off = (cx < 0) | (cy < 0) | (cx > cols - 1) | (cy > rows - 1)
    x0 = jnp.clip(jnp.floor(cx).astype(jnp.int32), 0, cols - 2)
    y0 = jnp.clip(jnp.floor(cy).astype(jnp.int32), 0, rows - 2)
    fx, fy = cx - x0, cy - y0
    d = tr.sdf
    value = (
        d[t, y0, x0] * (1 - fx) * (1 - fy)
        + d[t, y0, x0 + 1] * fx * (1 - fy)
        + d[t, y0 + 1, x0] * (1 - fx) * fy
        + d[t, y0 + 1, x0 + 1] * fx * fy
    )
    return jnp.where(off, -res, value)


def project(
    tr: Tracks, t: jax.Array, x: jax.Array, y: jax.Array, hint: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`Track.project_many` on closed tracks: (segment, s, lateral), searching the segments
    around `hint`."""
    m = tr.points[t][:, None]
    i = jnp.mod(hint[:, None] + jnp.arange(-WINDOW, WINDOW + 1), m)
    j = jnp.mod(i + 1, m)
    tt = t[:, None]
    a, b = tr.line[tt, i], tr.line[tt, j] - tr.line[tt, i]
    qx, qy = x[:, None] - a[..., 0], y[:, None] - a[..., 1]
    len_sq = jnp.maximum(b[..., 0] ** 2 + b[..., 1] ** 2, 1e-12)
    u = jnp.clip((qx * b[..., 0] + qy * b[..., 1]) / len_sq, 0.0, 1.0)
    dx, dy = qx - b[..., 0] * u, qy - b[..., 1] * u
    d = jnp.sqrt(dx * dx + dy * dy)
    k = jnp.argmin(d, axis=1)[:, None]
    take = lambda v: jnp.take_along_axis(v, k, axis=1)[:, 0]  # noqa: E731
    seg = take(i)
    s = tr.cum[t, seg] + take(u) * jnp.sqrt(take(len_sq))
    cross = b[..., 0] * qy - b[..., 1] * qx
    lateral = jnp.where(take(cross) >= 0, take(d), -take(d))
    return seg, s, lateral


def pose_at(
    tr: Tracks, t: jax.Array, s: jax.Array, direction: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`Track.pose_at` per car: x, y, yaw and the segment it lies on."""
    m = tr.points[t]
    s = jnp.mod(s, tr.length[t])
    i = jax.vmap(lambda c, v: jnp.searchsorted(c, v, side="right"))(tr.cum[t], s) - 1
    i = jnp.clip(i, 0, m - 1)
    seg_len = tr.cum[t, i + 1] - tr.cum[t, i]
    u = jnp.where(seg_len > 0, (s - tr.cum[t, i]) / seg_len, 0.0)
    a, b = tr.line[t, i], tr.line[t, jnp.mod(i + 1, m)]
    p = a + (b - a) * u[:, None]
    yaw = jnp.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]) + jnp.where(direction < 0, math.pi, 0)
    return p[:, 0], p[:, 1], wrap(yaw), i


def wrap(a: jax.Array) -> jax.Array:
    return jnp.mod(a + math.pi, 2 * math.pi) - math.pi


# --- physics (sim/physics.py) ---


def _free_speed(top: jax.Array, max_accel: jax.Array, drag: jax.Array) -> jax.Array:
    resist = ROLLING_DRAG * top + drag * top * top
    return top / (1 - jnp.minimum(resist / max_accel, 0.9))


def accel_along_path(speed, throttle, handbrake, max_speed, max_rev, max_accel, max_brake, drag):
    throttle = jnp.clip(throttle, -1.0, 1.0)
    forward = jnp.where(
        speed < -STOP_SPEED,
        throttle * max_brake,
        throttle * max_accel * (1 - speed / _free_speed(max_speed, max_accel, drag)),
    )
    back = jnp.where(
        speed > STOP_SPEED,
        throttle * max_brake,
        throttle * max_accel * (1 - jnp.abs(speed) / _free_speed(max_rev, max_accel, drag)),
    )
    accel = jnp.where(throttle > 0, forward, jnp.where(throttle < 0, back, 0.0))
    accel = accel - jnp.sign(speed) * jnp.clip(handbrake, 0.0, 1.0) * 0.5 * max_brake
    return accel - ROLLING_DRAG * speed - drag * speed * jnp.abs(speed)


def _follow(value: jax.Array, target: jax.Array, rate: jax.Array | float) -> jax.Array:
    return value + (target - value) * jnp.minimum(rate, 1.0)


def _kinematic(c: Cars, steer: jax.Array, drive: jax.Array, pull: jax.Array, p, dt: float):
    """The grip model's new speeds from the state: (vx, vy, yaw rate)."""
    lr, wheelbase, _, _, max_speed, max_rev, max_accel, max_brake, drag = p
    beta = jnp.arctan(lr / wheelbase * jnp.tan(steer))
    speed = c.vx / jnp.cos(beta)
    accel = accel_along_path(speed, drive, pull, max_speed, max_rev, max_accel, max_brake, drag)
    new = speed + accel * dt
    crossed = new * speed < 0
    reversing = (drive < 0) & (speed <= STOP_SPEED)
    new = jnp.where(crossed & ~reversing, 0.0, new)
    new = jnp.clip(new, -max_rev, max_speed)
    return new * jnp.cos(beta), new * jnp.sin(beta), new * jnp.sin(beta) / lr, beta, new


def _steer(c: Cars, steer_in: jax.Array, max_steer, rate, dt: float) -> jax.Array:
    target = jnp.clip(steer_in, -1.0, 1.0) * max_steer
    step = rate * dt
    return c.steer + jnp.clip(target - c.steer, -step, step)


def step_grip(c: Cars, u: jax.Array, p: tuple[float, ...], dt: float) -> Cars:
    """`physics._grip`; `p` is `grip_params` as floats, `u` (cars, 3) the controls."""
    lr, wheelbase, max_steer, rate, max_speed, max_rev, max_accel, max_brake, drag, lag = p
    drive = _follow(c.drive, u[:, 1], dt / lag if lag > 0 else 1.0)
    steer = _steer(c, u[:, 0], max_steer, rate, dt)
    k = (lr, wheelbase, max_steer, rate, max_speed, max_rev, max_accel, max_brake, drag)
    vx, vy, r, beta, new = _kinematic(c, steer, drive, u[:, 2], k, dt)
    heading = c.yaw + beta
    return c._replace(
        x=c.x + new * jnp.cos(heading) * dt,
        y=c.y + new * jnp.sin(heading) * dt,
        yaw=wrap(c.yaw + r * dt),
        vx=vx,
        vy=vy,
        yaw_rate=r,
        steer=steer,
        drive=drive,
        wheel=vx,
    )


def _axle_mu(mu, load, static, shift, sensitivity):
    total: jax.Array | float = 0.0
    for n in (load / 2 + shift, load / 2 - shift):
        n = jnp.maximum(n, 0.0)
        total = total + jnp.maximum(mu * (1 - sensitivity * (n / (static / 2) - 1)), 0.2 * mu) * n
    return total / jnp.maximum(load, 1e-9)


def _tyre(alpha, load, mu, b, c):
    return mu * load * jnp.sin(c * jnp.arctan(b * alpha))


def step_drift(c: Cars, u: jax.Array, p: tuple[float, ...], mu: jax.Array, dt: float) -> Cars:
    """`physics._drift`; `p` is `drift_params` as floats, `mu` (cars,) the tyres' grip
    where they are."""
    lf, lr, wheelbase, mass, inertia, _, tb, tc, max_steer, rate = p[:10]
    max_speed, max_rev, max_accel, max_brake, blend, cg, drag, lag, hb, relax = p[10:20]
    width, sensitivity, drive_front, bias = p[20:24]
    steer = _steer(c, u[:, 0], max_steer, rate, dt)
    d = steer
    drive = _follow(c.drive, u[:, 1], dt / lag if lag > 0 else 1.0)
    pull = jnp.clip(u[:, 2], 0.0, 1.0)
    k = (lr, wheelbase, max_steer, rate, max_speed, max_rev, max_accel, max_brake, drag)
    kvx, kvy, kr, _, _ = _kinematic(c, steer, drive, pull, k, dt)

    v_, vy, r = c.vx, c.vy, c.yaw_rate
    ss_f = d - jnp.arctan2(vy + lf * r, jnp.abs(v_) + 1e-6)
    ss_r = -jnp.arctan2(vy - lr * r, jnp.abs(v_) + 1e-6)
    follow = jnp.abs(v_) * dt / relax if relax > 0 else jnp.ones_like(v_)
    slip_f = _follow(c.slip_f, ss_f, follow)
    slip_r = _follow(c.slip_r, ss_r, follow)

    w = jnp.clip((v_ - 0.6 * blend) / (0.4 * blend), 0.0, 1.0)
    along = accel_along_path(v_, drive, 0.0, max_speed, max_rev, max_accel, max_brake, drag)
    force = mass * along
    shift = mass * along * cg / wheelbase
    static_r = mass * GRAVITY * lf / wheelbase
    load_f = jnp.maximum(mass * GRAVITY * lr / wheelbase - shift, 0.1 * mass * GRAVITY)
    load_r = jnp.maximum(static_r + shift, 0.1 * mass * GRAVITY)
    front = load_f / (load_f + load_r) if bias < 0 else bias
    front = jnp.where(force >= 0, drive_front, front)
    fx_f, fx_r = force * front, force * (1 - front)
    side = mass * v_ * r * cg / (0.85 * width)
    static_f = mass * GRAVITY * lr / wheelbase
    mu_f = _axle_mu(mu, load_f, static_f, side * lr / wheelbase / 2, sensitivity)
    mu_r = _axle_mu(mu, load_r, static_r, side * lf / wheelbase / 2, sensitivity)
    limit_f, limit_r = mu_f * load_f, mu_r * load_r
    hb_force = pull * hb * mu * static_r
    locked = hb_force >= limit_r
    fx_r = jnp.where((pull > 0) & (v_ > STOP_SPEED), fx_r - hb_force, fx_r)
    fx_f = jnp.clip(fx_f, -limit_f, limit_f)
    fy_f = _tyre(slip_f, load_f, mu_f, tb, tc)
    room_f = jnp.sqrt(jnp.maximum(limit_f**2 - fx_f**2, 0.0))
    fy_f = jnp.clip(fy_f, -room_f, room_f)
    # locked: sliding friction against the rear wheels' velocity
    sx, sy = v_, vy - lr * r
    norm = jnp.hypot(sx, sy) + 1e-9
    spin = jnp.clip(jnp.maximum(fx_r - limit_r, 0.0) / limit_r, 0.0, 1.0)
    rolling_fx = jnp.clip(fx_r, -limit_r, limit_r)
    room_r = jnp.sqrt(jnp.maximum(limit_r**2 - rolling_fx**2, 0.0))
    rolling_fy = jnp.clip(_tyre(slip_r, load_r, mu_r, tb, tc), -room_r, room_r)
    fx_r = jnp.where(locked, -limit_r * sx / norm, rolling_fx)
    fy_r = jnp.where(locked, -limit_r * sy / norm, rolling_fy)
    spin = jnp.where(locked, 0.0, spin)
    cos_d, sin_d = jnp.cos(d), jnp.sin(d)
    du = (fx_r + fx_f * cos_d - fy_f * sin_d) / mass + vy * r
    dv = (fy_r + fy_f * cos_d + fx_f * sin_d) / mass - v_ * r
    dr = (lf * (fy_f * cos_d + fx_f * sin_d) - lr * fy_r) / inertia
    dyn = w > 0
    vx = jnp.where(dyn, w * jnp.minimum(v_ + du * dt, max_speed) + (1 - w) * kvx, kvx)
    vy_new = jnp.where(dyn, w * (vy + dv * dt) + (1 - w) * kvy, kvy)
    r_new = jnp.where(dyn, w * (r + dr * dt) + (1 - w) * kr, kr)
    locked, spin = locked & dyn, jnp.where(dyn, spin, 0.0)
    wheel = jnp.where(locked, 0.0, vx * (1 + spin) + spin)
    cy, sn = jnp.cos(c.yaw), jnp.sin(c.yaw)
    return c._replace(
        x=c.x + (vx * cy - vy_new * sn) * dt,
        y=c.y + (vx * sn + vy_new * cy) * dt,
        yaw=wrap(c.yaw + r_new * dt),
        vx=vx,
        vy=vy_new,
        yaw_rate=r_new,
        steer=steer,
        drive=drive,
        slip_f=slip_f,
        slip_r=slip_r,
        wheel=wheel,
    )


# --- the env ---


class JaxEnv:
    """Static settings and device arrays; `reset` and `step` are pure and jit-compile."""

    def __init__(self, car: Car, tracks: list[Track], settings: EnvSettings, cars: int) -> None:
        s = self.settings = settings
        if s.observation != "sim" or s.action_delay or s.observation_delay:
            raise SettingsError("the JAX env has the 'sim' observation and no delays")
        if s.randomise.active or s.obstacles.per_10m > 0 or s.lidar.sweep:
            raise SettingsError("the JAX env has no randomisation, obstacles or LiDAR sweep")
        self.n = cars
        self.tracks, self.res = stack_tracks(tracks, s)
        # the NumPy env works out everything that doesn't change, the context included
        ref = BatchedEnv(car, tracks[0], s.replace(cars=1), seed=0)
        self.params = p = ref.params
        self.obs_size, self.context_size = ref.obs_size, ref.context_size
        self.context = jnp.asarray(np.tile(ref.context, (cars, 1)))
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

    # --- pieces ---

    def clearance(self, c: Cars) -> jax.Array:
        """`collision.clearance` without obstacles."""
        t = c.track
        centre = sdf_at(self.tracks, self.res, t, c.x, c.y)
        cs, sn = jnp.cos(c.yaw)[:, None], jnp.sin(c.yaw)[:, None]
        px = c.x[:, None] + cs * self.samples[:, 0] - sn * self.samples[:, 1]
        py = c.y[:, None] + sn * self.samples[:, 0] + cs * self.samples[:, 1]
        edge = sdf_at(self.tracks, self.res, t[:, None], px, py).min(axis=1)
        return jnp.where(centre > 2 * self.radius, centre - self.radius, edge)

    def lidar(self, c: Cars, key: jax.Array | None = None) -> jax.Array:
        """`Lidar.scan` (cars, beams); with `key`, noisy and with dropouts."""
        ls = self.settings.lidar
        mx, my = self.mount
        cs, sn = jnp.cos(c.yaw), jnp.sin(c.yaw)
        ox, oy = c.x + cs * mx - sn * my, c.y + sn * mx + cs * my
        angle = c.yaw[:, None] + self.angles
        dx, dy = jnp.cos(angle), jnp.sin(angle)
        t = c.track[:, None]

        def march(carry: tuple[int, jax.Array, jax.Array]) -> tuple[int, jax.Array, jax.Array]:
            i, dist, active = carry
            d = sdf_at(self.tracks, self.res, t, ox[:, None] + dx * dist, oy[:, None] + dy * dist)
            active = active & (d > HIT_TOLERANCE)
            dist = jnp.where(active, dist + d, dist)
            over = active & (dist >= ls.max_range)
            return i + 1, jnp.where(over, ls.max_range, dist), active & ~over

        # stops once every beam has hit something, usually well before MAX_STEPS
        start = (0, jnp.zeros_like(angle), jnp.ones(angle.shape, bool))
        going = lambda carry: (carry[0] < MAX_STEPS) & carry[2].any()  # noqa: E731
        d = jnp.maximum(jax.lax.while_loop(going, march, start)[1], 0.0)
        if key is None:
            return d
        k1, k2 = jax.random.split(key)
        if ls.noise > 0:
            d = d * (1 + ls.noise * jax.random.normal(k1, d.shape, d.dtype))
        if ls.dropout > 0:
            d = jnp.where(jax.random.uniform(k2, d.shape) < ls.dropout, ls.max_range, d)
        return jnp.clip(d, 0.0, ls.max_range)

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
        obs = jnp.concatenate(
            [
                c.scan / s.lidar.max_range,
                motion,
                (c.steer / p.max_steer)[:, None],
                c.controls[:, 1:3],
                (error / math.pi)[:, None],
                (c.lateral * c.direction / half_width)[:, None],
            ],
            axis=1,
        )
        return jnp.clip(obs, -OBS_LIMIT, OBS_LIMIT).astype(jnp.float32)

    def _place(self, c: Cars, mask: jax.Array, key: jax.Array) -> Cars:
        """Fresh episodes for the masked cars: a random track, start point and direction."""
        s, tr, n = self.settings, self.tracks, self.n
        k1, k2, k3 = jax.random.split(key, 3)
        track = jax.random.randint(k1, (n,), 0, tr.length.shape[0])
        if s.random_start:
            start = jax.random.uniform(k2, (n,)) * tr.length[track]
        else:
            raise SettingsError("the JAX env starts cars at random points")
        direction = (
            jnp.where(jax.random.bernoulli(k3, 0.5, (n,)), 1.0, -1.0)
            if s.both_directions
            else jnp.ones(n)
        )
        x, y, yaw, i = pose_at(tr, track, start, direction)
        seg, arc, lat = project(tr, track, x, y, i)
        zero = jnp.zeros(n)
        fresh = Cars(
            x, y, yaw, *(zero for _ in range(8)),
            track=track, segment=seg, s=arc, lateral=lat, direction=direction,
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros_like(c.scan), controls=jnp.zeros_like(c.controls),
        )  # fmt: skip
        pick = lambda new, old: jnp.where(  # noqa: E731
            mask.reshape(mask.shape + (1,) * (old.ndim - 1)), new, old
        )
        return jax.tree.map(pick, fresh, c)

    # --- public ---

    def reset(self, key: jax.Array) -> tuple[Cars, jax.Array]:
        n, beams = self.n, self.settings.lidar.beams
        zero = jnp.zeros(n)
        blank = Cars(
            *(zero for _ in range(11)), track=jnp.zeros(n, jnp.int32),
            segment=jnp.zeros(n, jnp.int32), s=zero, lateral=zero, direction=jnp.ones(n),
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros((n, beams)), controls=jnp.zeros((n, 3)),
        )  # fmt: skip
        k1, k2, k3 = jax.random.split(key, 3)
        c = self._place(blank, jnp.ones(n, bool), k1)
        c = c._replace(scan=self.lidar(c, k3))
        return c, self.observe(c, k2)

    def step(self, c: Cars, actions: jax.Array, key: jax.Array) -> tuple[Cars, Step]:
        """`BatchedEnv.step` with (cars, 3) actions: steer, throttle -1..1, handbrake 0..1."""
        s, p, tr = self.settings, self.params, self.tracks
        u = jnp.clip(actions, -1.0, 1.0)
        u = u.at[:, 2].set(jnp.maximum(u[:, 2], 0.0))
        if s.drift:
            found = tr.patches[c.track]  # (cars, K, 4)
            dist = jnp.hypot(c.x[:, None] - found[..., 0], c.y[:, None] - found[..., 1])
            inside = jnp.clip(1 - dist / found[..., 2], 0.0, 1.0)
            mu = self.drift[5] * jnp.min(1 - inside * (1 - found[..., 3]), axis=1)

        def substep(_: int, carry: tuple[Cars, jax.Array]) -> tuple[Cars, jax.Array]:
            c, crash = carry
            if s.drift:
                c = step_drift(c, u, self.drift, mu, self.dt)
            else:
                c = step_grip(c, u, self.grip, self.dt)
            hit = self.clearance(c) <= 0
            c = c._replace(
                vx=jnp.where(hit, 0.0, c.vx),
                vy=jnp.where(hit, 0.0, c.vy),
                yaw_rate=jnp.where(hit, 0.0, c.yaw_rate),
            )
            return c, crash | hit

        c, crash = jax.lax.fori_loop(0, s.substeps, substep, (c, jnp.zeros(self.n, bool)))
        c = c._replace(controls=u)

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
        stall = c.stall_time >= s.stall_seconds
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
            [progress, c.vx / p.max_speed, jnp.ones(self.n), crash | spin | stall, drift], axis=1
        )
        k1, k2, k3, k4 = jax.random.split(key, 4)
        done = terminated | truncated
        episode_progress = c.travelled
        episode_laps = c.travelled / tr.length[c.track]
        # one LiDAR pass for both: the cars due a scan, and the ones starting over where they
        # start. The last observation of an ended episode keeps its previous scan
        final_obs = self.observe(c, k2)
        c = self._place(c, done, k3)
        due = (c.steps % self.scan_every == 0) | done
        c = c._replace(scan=jnp.where(due[:, None], self.lidar(c, k1), c.scan))
        obs = self.observe(c, k4)
        return c, Step(
            obs, terms, terminated, truncated, final_obs, end, episode_progress, episode_laps
        )

    def reward(self, terms: jax.Array) -> jax.Array:
        """`rewards.combine` with the env's weights."""
        w = jnp.asarray(self.weights, terms.dtype)
        signs = jnp.asarray(rewards.SIGNS, terms.dtype)
        return (terms * w * signs).sum(axis=-1) / jnp.abs(w).sum()
