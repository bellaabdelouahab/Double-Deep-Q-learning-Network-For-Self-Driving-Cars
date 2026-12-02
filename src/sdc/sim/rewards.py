"""Reward terms. The env returns them separately; weights are applied afterwards, so the
trainer can re-weight stored transitions with different priorities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError

TERMS = ("progress", "speed", "time", "crash", "drift")
PROGRESS, SPEED, TIME, CRASH, DRIFT = range(len(TERMS))


@dataclass(frozen=True)
class RewardWeights(Settings):
    SCHEMA: ClassVar[int] = 1

    progress: float = 1.0
    speed: float = 0.0
    time: float = 0.05  # = crash x (1 - gamma) for the default gamma, see check_discount
    crash: float = 10.0
    drift: float = 0.0

    def validate(self) -> None:
        if min(self.vector()) < 0:
            raise SettingsError("reward weights can't be negative, the signs are fixed")
        if self.progress == 0 and self.drift == 0:
            raise SettingsError("nothing to reward: progress and drift are both 0")

    def vector(self) -> Array:
        """Weights with the sign each term enters the reward with."""
        return np.array([self.progress, self.speed, self.time, self.crash, self.drift])

    def check_discount(self, gamma: float) -> None:
        """Stopping must never be cheaper than crashing.

        A stall ends like a crash, but seconds later, and discounting makes a later penalty
        smaller. Waiting n steps then crashing costs time·(1 - γⁿ)/(1 - γ) + γⁿ·crash, which is
        at least `crash` exactly when time >= crash·(1 - γ). Below that, a policy that doubts
        it can drive learns to park (it did, in our early runs).
        """
        need = self.crash * (1 - gamma)
        if self.time < need * (1 - 1e-9):
            raise SettingsError(
                f"time weight {self.time} must be at least crash x (1 - gamma) = {need:.4g}, "
                "or stopping becomes cheaper than crashing"
            )


SIGNS = np.array([1.0, 1.0, -1.0, -1.0, 1.0])


def combine(terms: Array, weights: Array) -> Array:
    """Reward from terms (..., 5) and weights (..., 5), scaled by the total weight."""
    w = np.asarray(weights, dtype=np.float64)
    return (terms * w * SIGNS).sum(axis=-1) / np.abs(w).sum(axis=-1)


@dataclass(frozen=True)
class DriftSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    slip_min_deg: float = 4.0  # below this the rear isn't really sliding
    slip_max_deg: float = 25.0  # full drift credit from here
    cap: float = 1.5  # a full drift pays this many times what clean progress pays
    spin_deg: float = 60.0  # body slip that ends the episode as a crash

    def validate(self) -> None:
        if not 0 <= self.slip_min_deg < self.slip_max_deg:
            raise SettingsError("need 0 <= slip_min_deg < slip_max_deg")
        if self.cap <= 0 or self.spin_deg <= 0:
            raise SettingsError("cap and spin_deg must be positive")


def drift_term(
    rear_slip: Array,
    vx: Array,
    progress: Array,
    drift_on: bool | np.ndarray,  # per car, or for all
    blend_speed: float,
    dt: float,
    s: DriftSettings,
) -> Array:
    """Metres driven while sliding, times `cap`: a full drift pays up to `cap` times what the
    same distance of clean progress pays. Nothing in reverse, at low speed or without progress.
    """
    drift_on = np.asarray(drift_on, dtype=bool)
    if not drift_on.any():
        return np.zeros_like(vx)
    lo, hi = math.radians(s.slip_min_deg), math.radians(s.slip_max_deg)
    controlled = np.clip((np.abs(rear_slip) - lo) / (hi - lo), 0, 1)
    term = s.cap * controlled * np.maximum(vx, 0) * dt
    return np.where((progress > 0) & (vx > blend_speed) & drift_on, term, 0.0)
