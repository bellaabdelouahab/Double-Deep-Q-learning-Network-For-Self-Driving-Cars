"""Car physics for many cars at once. Every state field is an array with one entry per car.

Grip model: kinematic bicycle at the centre of gravity. Tyres never slide, so the rear slip
angle is always zero. The drift (dynamic) model comes later and shares these types.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from sdc.geometry import Array
from sdc.sim.car import CarParams

ROLLING_DRAG = 0.4  # 1/s, slows a coasting car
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

    @classmethod
    def zeros(cls, n: int) -> CarState:
        return cls(*(np.zeros(n) for _ in fields(cls)))

    def __len__(self) -> int:
        return len(self.x)

    def copy(self) -> CarState:
        return CarState(*(getattr(self, f.name).copy() for f in fields(self)))

    def subset(self, mask: np.ndarray) -> CarState:
        return CarState(*(getattr(self, f.name)[mask] for f in fields(self)))

    def reset(self, mask: np.ndarray, x: Array, y: Array, yaw: Array) -> None:
        """Put the masked cars at new poses, standing still."""
        self.x[mask], self.y[mask], self.yaw[mask] = x, y, yaw
        for name in ("vx", "vy", "yaw_rate", "steer"):
            getattr(self, name)[mask] = 0.0


@dataclass
class Controls:
    steer: Array  # -1..1, target steering as a fraction of max, positive = left
    throttle: Array  # -1..1, negative brakes and then reverses
    handbrake: Array  # 0..1

    @classmethod
    def zeros(cls, n: int) -> Controls:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))


@njit(cache=True)
def accel_along_path(
    speed: float,
    throttle: float,
    handbrake: float,
    max_speed: float,
    max_reverse_speed: float,
    max_accel: float,
    max_brake: float,
) -> float:
    """Acceleration along the direction of travel, before the stop/limit clamps."""
    throttle = min(max(throttle, -1.0), 1.0)
    accel = 0.0
    if throttle > 0:
        # drive, or brake if we're rolling backwards
        if speed < -STOP_SPEED:
            accel = throttle * max_brake
        else:
            accel = throttle * max_accel * (1 - speed / max_speed)
    elif throttle < 0:
        # brake while rolling forward, otherwise reverse
        if speed > STOP_SPEED:
            accel = throttle * max_brake
        else:
            accel = throttle * max_accel * (1 - abs(speed) / max_reverse_speed)
    # in the grip model the handbrake is just a rear brake
    direction = (speed > 0) - (speed < 0)
    accel -= direction * min(max(handbrake, 0.0), 1.0) * 0.5 * max_brake
    return accel - ROLLING_DRAG * speed


@njit(cache=True)
def _grip(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    steer: np.ndarray,
    steer_in: np.ndarray,
    throttle: np.ndarray,
    handbrake: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> None:
    lr, wheelbase, max_steer, max_steer_rate = p[0], p[1], p[2], p[3]
    max_speed, max_reverse, max_accel, max_brake = p[4], p[5], p[6], p[7]
    for i in range(x.shape[0]):
        # steering moves towards its target at a limited rate, like a servo
        target = min(max(steer_in[i], -1.0), 1.0) * max_steer
        step = max_steer_rate * dt
        steer[i] += min(max(target - steer[i], -step), step)

        beta = math.atan(lr / wheelbase * math.tan(steer[i]))  # slip at the centre of gravity
        speed = vx[i] / math.cos(beta)  # signed speed along the direction of travel
        accel = accel_along_path(
            speed, throttle[i], handbrake[i], max_speed, max_reverse, max_accel, max_brake
        )
        new_speed = speed + accel * dt
        # braking or drag stops the car at zero instead of pushing it the other way,
        # unless the driver is holding brake at a standstill to reverse
        crossed = new_speed * speed < 0
        reversing = throttle[i] < 0 and speed <= STOP_SPEED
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
        np.asarray(controls.steer, dtype=np.float64),
        np.asarray(controls.throttle, dtype=np.float64),
        np.asarray(controls.handbrake, dtype=np.float64),
        packed,
        dt,
    )


def rear_slip_angle(state: CarState, p: CarParams) -> Array:
    """How much the rear tyres slide sideways. Exactly zero in the grip model."""
    vx = np.where(np.abs(state.vx) < 1e-6, 1e-6, state.vx)
    return np.arctan2(-(state.vy - p.lr * state.yaw_rate), np.abs(vx))
