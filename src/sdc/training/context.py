"""Training one model for many settings (design section 8).

Each episode draws its own context: drift on or off, and the reward weights. Replayed batches
are partly relabelled with fresh weights, so one drive teaches the model under many of them.
Training starts with fixed settings and widens in stages once evaluation passes a score.
Car profiles stay fixed for now: randomising them needs per-car physics parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.rewards import RewardWeights

STAGES = ("fixed", "drift mixed in", "weights sampled")


@dataclass(frozen=True)
class GeneralistSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    enabled: bool = False
    start_stage: int = 0  # index into STAGES
    advance_laps: float = 1.5  # evaluation score that moves training to the next stage
    drift_share: float = 0.5  # episodes on drift physics once it's mixed in
    relabel_share: float = 0.5  # replayed rows given fresh weights once weights are sampled
    # ranges the weights are drawn from, uniformly
    progress: tuple[float, float] = (0.5, 2.0)
    speed: tuple[float, float] = (0.0, 1.0)
    crash: tuple[float, float] = (5.0, 20.0)
    drift: tuple[float, float] = (0.0, 2.0)
    jerk: tuple[float, float] = (0.0, 0.0)  # comfort, off unless widened
    g_force: tuple[float, float] = (0.0, 0.0)
    danger: tuple[float, float] = (0.0, 0.0)  # off unless widened
    # time is drawn as crash x (1 - gamma) x this, so stopping never beats crashing (9.1)
    time_factor: tuple[float, float] = (1.0, 2.0)

    def validate(self) -> None:
        if not 0 <= self.start_stage < len(STAGES):
            raise SettingsError(f"start_stage must be 0 to {len(STAGES) - 1}")
        if not (0 <= self.drift_share <= 1 and 0 <= self.relabel_share <= 1):
            raise SettingsError("drift_share and relabel_share must be in [0, 1]")
        for name in (
            "progress",
            "speed",
            "crash",
            "drift",
            "jerk",
            "g_force",
            "danger",
            "time_factor",
        ):
            lo, hi = getattr(self, name)
            if not 0 <= lo <= hi:
                raise SettingsError(f"{name} range must be 0 <= low <= high")
        if self.time_factor[0] < 1:
            raise SettingsError("time_factor below 1 makes stopping cheaper than crashing")
        if self.progress[0] == 0 and self.drift[0] == 0:
            raise SettingsError("progress or drift must always pay something")


def sample_weights(s: GeneralistSettings, gamma: float, rng: np.random.Generator, k: int) -> Array:
    """(k, len(TERMS)) weights in the order of rewards.TERMS."""

    def draw(lo_hi: tuple[float, float]) -> Array:
        return rng.uniform(*lo_hi, k)

    crash = draw(s.crash)
    time = crash * (1 - gamma) * draw(s.time_factor)
    return np.column_stack(
        [
            draw(s.progress),
            draw(s.speed),
            time,
            crash,
            draw(s.drift),
            draw(s.jerk),
            draw(s.g_force),
            draw(s.danger),
        ]
    )


class Curriculum:
    """Which stage training is in, and the samplers that stage uses."""

    def __init__(self, s: GeneralistSettings, base: RewardWeights, drift: bool, gamma: float):
        self.settings, self.base, self.drift, self.gamma = s, base.vector(), drift, gamma
        self.stage = s.start_stage

    @property
    def name(self) -> str:
        return STAGES[self.stage]

    def advance(self, laps: float) -> bool:
        """Move on after an evaluation that scored `laps`; True if it did."""
        if self.stage + 1 < len(STAGES) and laps >= self.settings.advance_laps:
            self.stage += 1
            return True
        return False

    def episode(self, rng: np.random.Generator, k: int) -> tuple[Array, np.ndarray]:
        """Weights and drift on/off for k cars starting an episode."""
        s = self.settings
        drift = np.full(k, self.drift)
        if self.stage >= 1:
            drift = rng.random(k) < s.drift_share
        weights = np.tile(self.base, (k, 1))
        if self.stage >= 2:
            weights = sample_weights(s, self.gamma, rng, k)
        return weights, drift

    def relabel(self, rng: np.random.Generator, n: int) -> Array:
        """Weights for n replayed rows; NaN rows keep the weights they were driven with."""
        weights = np.full((n, len(self.base)), np.nan)
        if self.stage >= 2:
            fresh = rng.random(n) < self.settings.relabel_share
            weights[fresh] = sample_weights(self.settings, self.gamma, rng, int(fresh.sum()))
        return weights
