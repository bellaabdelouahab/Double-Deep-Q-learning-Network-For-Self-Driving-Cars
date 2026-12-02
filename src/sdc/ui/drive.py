"""Driving a car with the keyboard: arrows steer and drive, Space is the handbrake.

The keys give full lock and full throttle; the car's steering rate limit smooths that out,
like a real servo would.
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


def keyboard_controls(keys: Keys) -> np.ndarray:
    """(steer, throttle, handbrake) in the env's action format. Positive steer is left."""
    steer = float(keys.left) - float(keys.right)
    throttle = float(keys.up) - float(keys.down)  # down brakes, then reverses when stopped
    return np.array([steer, throttle, float(keys.handbrake)])
