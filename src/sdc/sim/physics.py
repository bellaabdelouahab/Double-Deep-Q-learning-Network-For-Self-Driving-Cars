"""Car physics for many cars at once. Every state field is an array with one entry per car.

Grip model: kinematic bicycle at the centre of gravity. Tyres never slide, so the rear slip
angle is always zero. The drift (dynamic) model comes later and shares these types.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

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


def step_steering(state: CarState, controls: Controls, p: CarParams, dt: float) -> None:
    target = np.clip(controls.steer, -1, 1) * p.max_steer
    max_change = p.max_steer_rate * dt
    state.steer += np.clip(target - state.steer, -max_change, max_change)


def longitudinal_accel(speed: Array, controls: Controls, p: CarParams) -> Array:
    """Acceleration along the direction the car points, before the stop/limit clamps."""
    throttle = np.clip(controls.throttle, -1, 1)
    forward = speed > STOP_SPEED
    backward = speed < -STOP_SPEED

    accel = np.zeros_like(speed)
    # pushing forward: drive, or brake if we're rolling backwards
    push = throttle > 0
    accel = np.where(push & ~backward, throttle * p.max_accel * (1 - speed / p.max_speed), accel)
    accel = np.where(push & backward, throttle * p.max_brake, accel)
    # pulling back: brake while rolling forward, otherwise reverse
    pull = throttle < 0
    reverse_room = 1 - np.abs(speed) / p.max_reverse_speed
    accel = np.where(pull & forward, throttle * p.max_brake, accel)
    accel = np.where(pull & ~forward, throttle * p.max_accel * reverse_room, accel)

    # in the grip model the handbrake is just a rear brake
    handbrake = np.clip(controls.handbrake, 0, 1) * 0.5 * p.max_brake
    accel -= np.sign(speed) * handbrake
    accel -= ROLLING_DRAG * speed
    return accel


def step_grip(state: CarState, controls: Controls, p: CarParams, dt: float) -> None:
    """Advance the grip model by `dt` seconds (semi-implicit Euler: speed first, then pose)."""
    step_steering(state, controls, p, dt)

    beta = np.arctan(p.lr / p.wheelbase * np.tan(state.steer))  # slip at the centre of gravity
    speed = state.vx / np.cos(beta)  # signed speed along the direction of travel

    new_speed = speed + longitudinal_accel(speed, controls, p) * dt
    # braking or drag stops the car at zero instead of pushing it the other way,
    # unless the driver is holding brake at a standstill to reverse
    crossed = np.sign(new_speed) * np.sign(speed) < 0
    reversing = (controls.throttle < 0) & (speed <= STOP_SPEED)
    new_speed = np.where(crossed & ~reversing, 0.0, new_speed)
    new_speed = np.clip(new_speed, -p.max_reverse_speed, p.max_speed)

    heading = state.yaw + beta
    state.x += new_speed * np.cos(heading) * dt
    state.y += new_speed * np.sin(heading) * dt
    state.yaw_rate = new_speed * np.sin(beta) / p.lr
    state.yaw = np.mod(state.yaw + state.yaw_rate * dt + np.pi, 2 * np.pi) - np.pi
    state.vx = new_speed * np.cos(beta)
    state.vy = new_speed * np.sin(beta)


def rear_slip_angle(state: CarState, p: CarParams) -> Array:
    """How much the rear tyres slide sideways. Exactly zero in the grip model."""
    vx = np.where(np.abs(state.vx) < 1e-6, 1e-6, state.vx)
    return np.arctan2(-(state.vy - p.lr * state.yaw_rate), np.abs(vx))
