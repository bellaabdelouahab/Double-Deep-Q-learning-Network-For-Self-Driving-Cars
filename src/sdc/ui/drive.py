"""Driving a car with the keyboard: arrows steer and drive, Space is the handbrake.

Keys are on or off, so `Steering` turns them into a wheel: holding an arrow turns it at
`speed` (full lock per second), letting go brings it back to centre, and `sensitivity` caps
how far it goes. `keyboard_controls` is the raw version: full lock while a key is down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Keys:
    left: bool = False
    right: bool = False
    up: bool = False
    down: bool = False
    handbrake: bool = False


@dataclass
class Steering:
    sensitivity: float = 0.6  # fraction of full lock the arrows reach
    speed: float = 2.5  # lock fractions per second while a key is held
    angle: float = 0.0  # where the wheel is now, -1..1, positive left

    def controls(self, keys: Keys, dt: float) -> np.ndarray:
        target = (float(keys.left) - float(keys.right)) * self.sensitivity
        rate = self.speed if target else self.speed * 2  # centring is quicker, like a real car
        step = rate * dt
        self.angle += float(np.clip(target - self.angle, -step, step))
        raw = keyboard_controls(keys)
        raw[0] = self.angle
        return raw


def keyboard_controls(keys: Keys) -> np.ndarray:
    """(steer, throttle, handbrake) in the env's action format. Positive steer is left."""
    steer = float(keys.left) - float(keys.right)
    throttle = float(keys.up) - float(keys.down)  # down brakes, then reverses when stopped
    return np.array([steer, throttle, float(keys.handbrake)])
