"""Training on a scenario library (sim/scenarios): which scenarios a run drives, and how it
does on the ones held out from training, family by family and skill by skill.

A run mixes library scenarios into its track pool (`share` of the episodes) and keeps the
first `eval_per_family` instances of every family out of training; each evaluation drives
those too and appends a row per family and per skill to `scenarios.csv`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from sdc.paths import data_dir
from sdc.settings import Settings, SettingsError
from sdc.sim.car import Car
from sdc.sim.env import EnvSettings
from sdc.sim.scenarios import library
from sdc.sim.track import Track

if TYPE_CHECKING:
    from sdc.agents.base import Agent


@dataclass(frozen=True)
class ScenarioSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    # a folder of .scenario.json files (`sdc scenarios build`), in the data folder or a path;
    # None: no scenarios
    library: str | None = None
    count: int = 1000  # scenarios trained on: a random subset (by the run's seed) of the rest
    share: float = 0.7  # of the episodes driven on scenarios, the rest on generated tracks
    eval_per_family: int = 1  # instances of every family held out and evaluated on
    # a missing library is built first (`sdc scenarios build --per-family N --seed S`), so a
    # cloud run makes the same library as a local one; 0: a missing library is an error
    build_per_family: int = 9
    build_seed: int = 0

    def validate(self) -> None:
        if self.count < 0 or self.eval_per_family < 0 or self.build_per_family < 0:
            raise SettingsError("scenarios: count and eval_per_family can't be negative")
        if not 0 <= self.share <= 1:
            raise SettingsError("scenarios: share must be in [0, 1]")
        if self.library is not None and not self.library.strip():
            raise SettingsError("scenarios: library must name a folder")

    @property
    def enabled(self) -> bool:
        return self.library is not None and self.count > 0

    def folder(self) -> Path:
        assert self.library is not None
        path = Path(self.library).expanduser()
        return path if path.is_absolute() else data_dir() / path


def load(s: ScenarioSettings, seed: int) -> tuple[list[Track], list[Track]]:
    """The tracks of the scenarios trained on, and of the held-out ones."""
    if s.library is None:
        return [], []
    folder = s.folder()
    if not folder.is_dir() and s.build_per_family > 0:
        _, failed = library.build(s.build_per_family, s.build_seed, folder)
        for name, why in failed.items():
            print(f"scenarios: family {name} skipped: {why}")
    if not folder.is_dir():
        raise SettingsError(f"scenarios: no library at {folder} (sdc scenarios build)")
    train, held = library.split(folder, s.count, s.eval_per_family, seed)
    return [library.track(sc) for sc in train], [library.track(sc) for sc in held]


FIELDS = ("laps", "progress", "crash_rate", "mean_speed")


def evaluate(
    agent: Agent, car: Car, tracks: list[Track], env: EnvSettings, cars: int, seed: int
) -> list[dict[str, Any]]:
    """Drive every held-out scenario (one deterministic episode per car, as the main
    evaluation) and sum up per family and per skill: rows of group ("family" or "skill"),
    name, scenarios, laps, progress (metres), crash rate, mean speed."""
    from sdc.training.trainer import evaluate as drive  # the trainer imports this module

    found: list[tuple[Track, dict[str, float]]] = []
    for k, track in enumerate(tracks):
        result = drive(agent, car, [track], env, cars, seed + k)
        assert result is not None  # nothing stops it
        found.append(
            (
                track,
                {
                    "laps": result.laps,
                    "progress": result.laps * track.length,
                    "crash_rate": result.crash_rate,
                    "mean_speed": result.mean_speed,
                },
            )
        )
    groups: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for track, row in found:
        sc = track.scenario
        assert sc is not None
        groups[("family", sc.family)].append(row)
        for skill in sc.skills:
            groups[("skill", skill)].append(row)
    rows = []
    for (group, name), found_rows in sorted(groups.items()):
        rows.append(
            {
                "group": group,
                "name": name,
                "scenarios": len(found_rows),
                **{f: round(float(np.mean([r[f] for r in found_rows])), 4) for f in FIELDS},
            }
        )
    return rows
