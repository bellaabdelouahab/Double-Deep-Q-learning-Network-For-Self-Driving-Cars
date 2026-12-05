"""`sim/physics.py`: the grip and drift models, one step for every car at once."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sdc.sim.physics import GRAVITY, ROLLING_DRAG, STOP_SPEED

from .track import wrap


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
    # disturbances, as `BatchedEnv`'s arrays of the same names
    disturb_at: jax.Array  # (cars, 4) int, the step each kind sets in at
    pull: jax.Array
    brake_kept: jax.Array
    gain: jax.Array  # (cars, 2) steering, throttle
    hidden: jax.Array  # (cars, obs_size) bool
    history: jax.Array  # (cars, memory * memory_every, FELT) past felt readings, newest first
    seen: jax.Array  # (cars, seen_memory * memory_every, seen_size) past scans and people
    discs: jax.Array  # (cars, K, 3) each car's obstacles: x, y, radius; unused: radius 0, far
    disc_v: jax.Array  # (cars, K, 2) their velocities
    disc_pause: jax.Array  # (cars, K) seconds each crossing walker still stays on the kerb
    crowd: jax.Array  # (cars,) the ceiling on the share of people (ObstacleSettings.crowd_start)
    gate_phase: jax.Array  # (cars, G) where in its cycle each gate of the car's track started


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
