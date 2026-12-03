"""What the trainer needs from an agent. Each algorithm lives in its own single file."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sdc.sim import rewards

# The reward weights sit at the end of the context vector, scaled by their total, so
# relabelling only has to overwrite these entries.
WEIGHT_SLOTS = len(rewards.TERMS)

# returns reward weights for a batch, shape (batch, WEIGHT_SLOTS)
WeightSampler = Callable[[int], np.ndarray]


@dataclass
class Transitions:
    """A batch of steps, one row per car. Rewards are stored as separate terms."""

    obs: np.ndarray
    context: np.ndarray
    action: np.ndarray
    terms: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray  # truncated steps are False here: they still bootstrap
    truncated: np.ndarray | None = None  # time limit; ends n-step sums without a penalty


def relabel(
    context: np.ndarray, terms: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rewards and contexts for new weights (Abels et al. 2019, diverse experience replay).
    Rows of NaN keep the weights they were driven with, which the context holds."""
    context = context.copy()
    weights = np.where(np.isnan(weights), context[:, -WEIGHT_SLOTS:], weights)
    context[:, -WEIGHT_SLOTS:] = weights / np.abs(weights).sum(axis=1, keepdims=True)
    return rewards.combine(terms, weights).astype(np.float32), context


class Agent(Protocol):
    STATS: tuple[str, ...]  # what `update` reports
    transitions: int
    updates: int

    def act(self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False) -> Any: ...

    def env_actions(self, action: Any) -> np.ndarray: ...

    def add(self, batch: Transitions) -> None: ...

    def update(self, weights: WeightSampler, steps: int = 1) -> dict[str, float]: ...

    def ready(self) -> bool: ...

    def add_demos(self, batch: Transitions) -> None: ...

    def save_state(self, folder: Path, replay: bool = True) -> None: ...

    def load_state(self, folder: Path) -> None: ...

    def warm_start(self, folder: Path) -> None: ...

    def save_policy(self, path: Path) -> None: ...

    def load_policy(self, path: Path) -> None: ...
