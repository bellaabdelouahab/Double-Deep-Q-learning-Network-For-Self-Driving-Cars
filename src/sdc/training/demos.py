"""Recording human drives as demonstrations (design 9.8).

Drive mode records car 1's steps as transitions: observation, context, the discrete action
nearest to what the keys did, reward terms and what came next. A run lists demos by name in
`TrainSettings.demos`, and they go into the replay buffer before training starts.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from sdc.agents.base import Transitions
from sdc.paths import data_dir
from sdc.settings import SettingsError
from sdc.sim.env import DISCRETE_ACTIONS, Step

FIELDS = ("obs", "context", "action", "terms", "next_obs", "terminated")


def demos_dir() -> Path:
    return data_dir() / "demos"


def nearest_action(controls: np.ndarray) -> int:
    """Index of the discrete action closest to (steer, throttle, handbrake)."""
    return int(np.argmin(np.linalg.norm(DISCRETE_ACTIONS - controls, axis=1)))


class DemoRecorder:
    """Collects one car's steps while you drive."""

    def __init__(self, car: int = 0) -> None:
        self.car = car
        self.rows: dict[str, list[np.ndarray]] = {f: [] for f in FIELDS}

    def __len__(self) -> int:
        return len(self.rows["action"])

    def record(self, obs: np.ndarray, context: np.ndarray, controls: np.ndarray, out: Step) -> None:
        """One step: what the car saw and did (`obs`, `controls`) and what `env.step` gave."""
        i = self.car
        done = out.terminated[i] or out.truncated[i]
        self.rows["obs"].append(obs[i])
        self.rows["context"].append(context[i])
        self.rows["action"].append(np.asarray(nearest_action(controls)))
        self.rows["terms"].append(out.terms[i])
        self.rows["next_obs"].append(out.final_obs[i] if done else out.obs[i])
        self.rows["terminated"].append(np.asarray(out.terminated[i]))

    def save(self, folder: Path | None = None) -> Path:
        folder = folder or demos_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("drive-%Y%m%d-%H%M%S.npz")
        arrays: dict[str, Any] = {f: np.stack(v) for f, v in self.rows.items()}
        np.savez_compressed(path, **arrays)
        return path


def load_demos(names: tuple[str, ...], obs_size: int, context_size: int) -> Transitions:
    """The named demos (files in the demos folder, with or without .npz) as one batch."""
    parts: dict[str, list[np.ndarray]] = {f: [] for f in FIELDS}
    for name in names:
        path = demos_dir() / (name if name.endswith(".npz") else f"{name}.npz")
        if not path.exists():
            raise SettingsError(f"no demonstration called {name} in {demos_dir()}")
        with np.load(path) as data:
            if data["obs"].shape[1] != obs_size or data["context"].shape[1] != context_size:
                raise SettingsError(
                    f"{name} was recorded with different observation settings than this run"
                )
            for f in FIELDS:
                parts[f].append(data[f])
    batch = {f: np.concatenate(v) for f, v in parts.items()}
    return Transitions(
        batch["obs"],
        batch["context"],
        batch["action"].astype(np.int64),
        batch["terms"],
        batch["next_obs"],
        batch["terminated"].astype(bool),
    )
