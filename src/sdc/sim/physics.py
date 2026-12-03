"""Car physics for many cars at once. Every state field is an array with one entry per car.

Grip model (drift off): kinematic bicycle at the centre of gravity. Tyres never slide, so the
rear slip angle is always zero.

Drift model (drift on): dynamic bicycle. Each axle's sideways force follows a simplified
Pacejka curve, F = mu N sin(C atan(B alpha)), which grows with slip, peaks and falls, so the
rear can break loose. Drive and brake forces share each tyre's grip with the sideways force
(friction circle), and the axle loads shift with acceleration (load transfer). The handbrake
pulls the rear wheels back in proportion; once that beats their grip they lock, and a locked
wheel spends all its grip on friction against the direction it slides in, so the rear swings
out. Tyres build slip over a relaxation length, and the motor follows the throttle with a lag.
Below the blend speed, and in reverse, it blends into the grip model, where the slip angles are
meaningless and the dynamic equations get stiff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from sdc.geometry import Array
from sdc.sim.car import CarParams

ROLLING_DRAG = 0.15  # 1/s, slows a coasting car
GRAVITY = 9.81
STOP_SPEED = 0.05  # m/s, below this a braking car is treated as stopped


@dataclass
class CarState:
    x: Array
    y: Array
    yaw: Array
    vx: Array  # forward speed in the car frame
    vy: Array  # sideways speed in the car frame, positive = left
    yaw_rate: Array
    steer: Array  # actual front wheel angle, rad
    drive: Array  # throttle as the motor delivers it, following the command with a lag
    slip_f: Array  # front and rear slip angles the tyres have built up (relaxation), rad
    slip_r: Array
    wheel: Array  # rear wheel speed as an encoder reads it: 0 while the handbrake locks them

    @classmethod
    def zeros(cls, n: int) -> CarState:
        return cls(*(np.zeros(n) for _ in fields(cls)))

    def __len__(self) -> int:
        return len(self.x)

    def copy(self) -> CarState:
        return CarState(*(getattr(self, f.name).copy() for f in fields(self)))

    def subset(self, mask: np.ndarray) -> CarState:
        return CarState(*(getattr(self, f.name)[mask] for f in fields(self)))

    def assign(self, mask: np.ndarray, part: CarState) -> None:
        """Write `part` (from `subset(mask)`) back into the masked cars."""
        for f in fields(self):
            getattr(self, f.name)[mask] = getattr(part, f.name)

    def reset(self, mask: np.ndarray, x: Array, y: Array, yaw: Array) -> None:
        """Put the masked cars at new poses, standing still."""
        self.x[mask], self.y[mask], self.yaw[mask] = x, y, yaw
        for name in ("vx", "vy", "yaw_rate", "steer", "drive", "slip_f", "slip_r", "wheel"):
            getattr(self, name)[mask] = 0.0


@dataclass
class Controls:
    steer: Array  # -1..1, target steering as a fraction of max, positive = left
    throttle: Array  # -1..1, negative brakes and then reverses
    handbrake: Array  # 0..1, how hard it is pulled

    @classmethod
    def zeros(cls, n: int) -> Controls:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))

    def subset(self, mask: np.ndarray) -> Controls:
        return Controls(self.steer[mask], self.throttle[mask], self.handbrake[mask])


@njit(cache=True)
def accel_along_path(
    speed: float,
    throttle: float,
    handbrake: float,
    max_speed: float,
    max_reverse_speed: float,
    max_accel: float,
    max_brake: float,
    drag: float,
) -> float:
    """Acceleration along the direction of travel, before the stop/limit clamps.

    The motor's push falls linearly with speed, like a DC motor's, and is sized so full
    throttle balances the drag exactly at `max_speed`: the top speed is the real one."""
    throttle = min(max(throttle, -1.0), 1.0)
    accel = 0.0
    if throttle > 0:
        # drive, or brake if we're rolling backwards
        if speed < -STOP_SPEED:
            accel = throttle * max_brake
        else:
            free = _free_speed(max_speed, max_accel, drag)
            accel = throttle * max_accel * (1 - speed / free)
    elif throttle < 0:
        # brake while rolling forward, otherwise reverse
        if speed > STOP_SPEED:
            accel = throttle * max_brake
        else:
            free = _free_speed(max_reverse_speed, max_accel, drag)
            accel = throttle * max_accel * (1 - abs(speed) / free)
    # in the grip model the handbrake is just a rear brake
    direction = (speed > 0) - (speed < 0)
    accel -= direction * min(max(handbrake, 0.0), 1.0) * 0.5 * max_brake
    return accel - ROLLING_DRAG * speed - drag * speed * abs(speed)


@njit(cache=True)
def _free_speed(top: float, max_accel: float, drag: float) -> float:
    """Speed at which the motor stops pushing, so that it still beats the drag up to `top`."""
    resist = ROLLING_DRAG * top + drag * top * top
    return top / (1 - min(resist / max_accel, 0.9))


@njit(cache=True)
def _follow(value: float, target: float, rate: float) -> float:
    """One step of a first-order lag; `rate` is dt over the time constant."""
    return value + (target - value) * min(rate, 1.0)


@njit(cache=True)
def _grip(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    steer: np.ndarray,
    drive: np.ndarray,
    steer_in: np.ndarray,
    throttle: np.ndarray,
    handbrake: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> None:
    for i in range(x.shape[0]):
        lr, wheelbase, max_steer, max_steer_rate = p[i, 0], p[i, 1], p[i, 2], p[i, 3]
        max_speed, max_reverse, max_accel, max_brake = p[i, 4], p[i, 5], p[i, 6], p[i, 7]
        drag, motor_lag = p[i, 8], p[i, 9]
        drive[i] = _follow(drive[i], throttle[i], dt / motor_lag if motor_lag > 0 else 1.0)
        # steering moves towards its target at a limited rate, like a servo
        target = min(max(steer_in[i], -1.0), 1.0) * max_steer
        step = max_steer_rate * dt
        steer[i] += min(max(target - steer[i], -step), step)

        beta = math.atan(lr / wheelbase * math.tan(steer[i]))  # slip at the centre of gravity
        speed = vx[i] / math.cos(beta)  # signed speed along the direction of travel
        accel = accel_along_path(
            speed, drive[i], handbrake[i], max_speed, max_reverse, max_accel, max_brake, drag
        )
        new_speed = speed + accel * dt
        # braking or drag stops the car at zero instead of pushing it the other way,
        # unless the driver is holding brake at a standstill to reverse
        crossed = new_speed * speed < 0
        reversing = drive[i] < 0 and speed <= STOP_SPEED
        if crossed and not reversing:
            new_speed = 0.0
        new_speed = min(max(new_speed, -max_reverse), max_speed)

        heading = yaw[i] + beta
        x[i] += new_speed * math.cos(heading) * dt
        y[i] += new_speed * math.sin(heading) * dt
        yaw_rate[i] = new_speed * math.sin(beta) / lr
        yaw[i] = (yaw[i] + yaw_rate[i] * dt + math.pi) % (2 * math.pi) - math.pi
        vx[i] = new_speed * math.cos(beta)
        vy[i] = new_speed * math.sin(beta)


def grip_params(p: CarParams) -> np.ndarray:
    """The numbers `step_grip` needs, packed for the compiled loop."""
    return np.array(
        [
            p.lr,
            p.wheelbase,
            p.max_steer,
            p.max_steer_rate,
            p.max_speed,
            p.max_reverse_speed,
            p.max_accel,
            p.max_brake,
            p.drag,
            p.motor_lag,
        ]
    )


def step_grip(state: CarState, controls: Controls, p: CarParams | np.ndarray, dt: float) -> None:
    """Advance the grip model by `dt` seconds (semi-implicit Euler: speed first, then pose).

    Pass `grip_params(p)` instead of `p` in hot loops to skip packing it every call.
    """
    packed = grip_params(p) if isinstance(p, CarParams) else p
    _grip(
        state.x,
        state.y,
        state.yaw,
        state.vx,
        state.vy,
        state.yaw_rate,
        state.steer,
        state.drive,
        np.asarray(controls.steer, dtype=np.float64),
        np.asarray(controls.throttle, dtype=np.float64),
        np.asarray(controls.handbrake, dtype=np.float64),
        per_car(packed, len(state)),
        dt,
    )
    state.wheel[:] = state.vx  # the grip model's wheels never lock or spin


def per_car(packed: np.ndarray, n: int) -> np.ndarray:
    """Packed parameters as one row per car: (k,) is shared by all, (n, k) given per car."""
    if packed.ndim == 2:
        return packed
    return np.ascontiguousarray(np.broadcast_to(packed, (n, len(packed))))


@njit(cache=True)
def _axle_mu(mu: float, load: float, static: float, shift: float, sensitivity: float) -> float:
    """Friction of an axle's two tyres together when `shift` newtons move from one to the
    other: each tyre's friction falls with its load, so the pair grips less than one."""
    total = 0.0
    for n in (load / 2 + shift, load / 2 - shift):
        n = max(n, 0.0)
        total += max(mu * (1 - sensitivity * (n / (static / 2) - 1)), 0.2 * mu) * n
    return total / max(load, 1e-9)


@njit(cache=True)
def _tyre_force(alpha: float, load: float, mu: float, b: float, c: float) -> float:
    return mu * load * math.sin(c * math.atan(b * alpha))


@njit(cache=True)
def _drift(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    steer: np.ndarray,
    drive: np.ndarray,
    slip_f: np.ndarray,
    slip_r: np.ndarray,
    wheel: np.ndarray,
    steer_in: np.ndarray,
    throttle: np.ndarray,
    handbrake: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> None:
    for i in range(x.shape[0]):
        lf, lr, wheelbase, mass, inertia = p[i, 0], p[i, 1], p[i, 2], p[i, 3], p[i, 4]
        mu, tyre_b, tyre_c = p[i, 5], p[i, 6], p[i, 7]
        max_steer, max_steer_rate, max_speed, max_reverse = p[i, 8], p[i, 9], p[i, 10], p[i, 11]
        max_accel, max_brake, blend = p[i, 12], p[i, 13], p[i, 14]
        cg_height, drag, motor_lag, hb_strength, relax = (
            p[i, 15],
            p[i, 16],
            p[i, 17],
            p[i, 18],
            p[i, 19],
        )
        width, sensitivity, drive_front, bias = p[i, 20], p[i, 21], p[i, 22], p[i, 23]
        target = min(max(steer_in[i], -1.0), 1.0) * max_steer
        step = max_steer_rate * dt
        steer[i] += min(max(target - steer[i], -step), step)
        d = steer[i]
        drive[i] = _follow(drive[i], throttle[i], dt / motor_lag if motor_lag > 0 else 1.0)
        pull = min(max(handbrake[i], 0.0), 1.0)

        # grip model from the same state, the low-speed answer
        beta = math.atan(lr / wheelbase * math.tan(d))
        speed = vx[i] / math.cos(beta)  # as the grip model has it
        accel = accel_along_path(
            speed, drive[i], pull, max_speed, max_reverse, max_accel, max_brake, drag
        )
        new_speed = speed + accel * dt
        if new_speed * speed < 0 and not (drive[i] < 0 and speed <= STOP_SPEED):
            new_speed = 0.0
        new_speed = min(max(new_speed, -max_reverse), max_speed)
        kvx = new_speed * math.cos(beta)
        kvy = new_speed * math.sin(beta)
        kr = new_speed * math.sin(beta) / lr

        u, v, r = vx[i], vy[i], yaw_rate[i]
        # slip angles the tyres would have now; the ones they have lag by `relax` metres
        ss_f = d - math.atan2(v + lf * r, abs(u) + 1e-6)
        ss_r = -math.atan2(v - lr * r, abs(u) + 1e-6)
        follow = abs(u) * dt / relax if relax > 0 else 1.0
        slip_f[i] = _follow(slip_f[i], ss_f, follow)
        slip_r[i] = _follow(slip_r[i], ss_r, follow)

        # weight of the dynamic model: 0 below 0.6 x blend speed or in reverse, 1 above it
        w = min(max((u - 0.6 * blend) / (0.4 * blend), 0.0), 1.0)
        if w > 0:
            # wanted acceleration along the car: drive on the rear axle, brakes split by load
            along = accel_along_path(
                u, drive[i], 0.0, max_speed, max_reverse, max_accel, max_brake, drag
            )
            force = mass * along
            # weight shifts to the front under braking and to the rear under power
            shift = mass * along * cg_height / wheelbase
            static_r = mass * GRAVITY * lf / wheelbase
            load_f = max(mass * GRAVITY * lr / wheelbase - shift, 0.1 * mass * GRAVITY)
            load_r = max(static_r + shift, 0.1 * mass * GRAVITY)
            if force >= 0:
                fx_f, fx_r = force * drive_front, force * (1 - drive_front)
            else:
                # brakes split by load (ideal) or with the fixed bias of real brake lines
                front = load_f / (load_f + load_r) if bias < 0 else bias
                fx_f, fx_r = force * front, force * (1 - front)
            # sideways, the outer tyre of each axle takes load from the inner one
            side = mass * u * r * cg_height / (0.85 * width)
            static_f = mass * GRAVITY * lr / wheelbase
            mu_f = _axle_mu(mu, load_f, static_f, side * lr / wheelbase / 2, sensitivity)
            mu_r = _axle_mu(mu, load_r, static_r, side * lf / wheelbase / 2, sensitivity)
            limit_f, limit_r = mu_f * load_f, mu_r * load_r
            # the handbrake pulls the rear wheels back, and locks them once it beats the grip
            hb_force = pull * hb_strength * mu * static_r
            locked, spin = hb_force >= limit_r, 0.0
            if pull > 0 and u > STOP_SPEED:
                fx_r -= hb_force
            fx_f = min(max(fx_f, -limit_f), limit_f)
            fy_f = _tyre_force(slip_f[i], load_f, mu_f, tyre_b, tyre_c)
            room_f = math.sqrt(max(limit_f * limit_f - fx_f * fx_f, 0.0))
            fy_f = min(max(fy_f, -room_f), room_f)
            if locked:
                # sliding friction against the rear wheels' velocity, long and sideways alike
                sx, sy = u, v - lr * r
                norm = math.hypot(sx, sy) + 1e-9
                fx_r = -limit_r * sx / norm
                fy_r = -limit_r * sy / norm
            else:
                # what the tyre can't pass to the road spins the wheel up
                spin = min(max(fx_r - limit_r, 0.0) / limit_r, 1.0)
                fx_r = min(max(fx_r, -limit_r), limit_r)
                fy_r = _tyre_force(slip_r[i], load_r, mu_r, tyre_b, tyre_c)
                room_r = math.sqrt(max(limit_r * limit_r - fx_r * fx_r, 0.0))
                fy_r = min(max(fy_r, -room_r), room_r)
            cos_d, sin_d = math.cos(d), math.sin(d)
            du = (fx_r + fx_f * cos_d - fy_f * sin_d) / mass + v * r
            dv = (fy_r + fy_f * cos_d + fx_f * sin_d) / mass - u * r
            dr = (lf * (fy_f * cos_d + fx_f * sin_d) - lr * fy_r) / inertia
            dvx = min(u + du * dt, max_speed)
            dvy = v + dv * dt
            dyr = r + dr * dt
            vx[i] = w * dvx + (1 - w) * kvx
            vy[i] = w * dvy + (1 - w) * kvy
            yaw_rate[i] = w * dyr + (1 - w) * kr
        else:
            vx[i], vy[i], yaw_rate[i] = kvx, kvy, kr
            locked, spin = False, 0.0
        wheel[i] = 0.0 if locked else vx[i] * (1 + spin) + spin

        # semi-implicit Euler: the new velocities move the car
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        x[i] += (vx[i] * c - vy[i] * s) * dt
        y[i] += (vx[i] * s + vy[i] * c) * dt
        yaw[i] = (yaw[i] + yaw_rate[i] * dt + math.pi) % (2 * math.pi) - math.pi


def drift_params(p: CarParams, blend_speed: float) -> np.ndarray:
    """The numbers `step_drift` needs, packed for the compiled loop."""
    return np.array(
        [
            p.lf,
            p.lr,
            p.wheelbase,
            p.mass,
            p.yaw_inertia,
            p.mu,
            p.tyre_b,
            p.tyre_c,
            p.max_steer,
            p.max_steer_rate,
            p.max_speed,
            p.max_reverse_speed,
            p.max_accel,
            p.max_brake,
            blend_speed,
            p.cg_height,
            p.drag,
            p.motor_lag,
            p.handbrake,
            p.relaxation,
            p.width,
            p.load_sensitivity,
            p.drive_front,
            -1.0 if p.brake_front is None else p.brake_front,
        ]
    )


def step_drift(state: CarState, controls: Controls, packed: np.ndarray, dt: float) -> None:
    """Advance the drift model by `dt` seconds. `packed` comes from `drift_params`, one row
    for all cars or one per car."""
    _drift(
        state.x,
        state.y,
        state.yaw,
        state.vx,
        state.vy,
        state.yaw_rate,
        state.steer,
        state.drive,
        state.slip_f,
        state.slip_r,
        state.wheel,
        np.asarray(controls.steer, dtype=np.float64),
        np.asarray(controls.throttle, dtype=np.float64),
        np.asarray(controls.handbrake, dtype=np.float64),
        per_car(packed, len(state)),
        dt,
    )


def rear_slip_angle(state: CarState, p: CarParams) -> Array:
    """How much the rear tyres slide sideways. Exactly zero in the grip model."""
    vx = np.where(np.abs(state.vx) < 1e-6, 1e-6, state.vx)
    return np.arctan2(-(state.vy - p.lr * state.yaw_rate), np.abs(vx))
