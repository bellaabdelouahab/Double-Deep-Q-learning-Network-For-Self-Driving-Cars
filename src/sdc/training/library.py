"""The episode library (design section 11): what each evaluation drove, and the runs on disk.

Every evaluation saves its episodes to `episodes/<transitions>.npz` in the run folder: the
track, and per step each car's state, controls and laps so far. States are stored, not just
actions, so a replay never depends on the simulator staying exactly the same.
"""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sdc.settings import SettingsError
from sdc.sim.env import BatchedEnv
from sdc.sim.track import Track, TrackSpec

# per step and car; laps is progress so far over the track length
FIELDS = ("x", "y", "yaw", "vx", "vy", "yaw_rate", "steer", "controls", "laps")


@dataclass
class Episodes:
    """One track's evaluation: every car from the same start each time, (steps, cars, ...)."""

    track: Track
    steps: dict[str, np.ndarray]
    active: np.ndarray  # (steps, cars): the car was still in its episode
    laps: np.ndarray  # (cars,) final score
    ends: list[str]  # (cars,) how each episode ended

    @property
    def length(self) -> int:
        return len(self.active)

    @property
    def cars(self) -> int:
        return self.active.shape[1]

    def frame(self, t: int) -> dict[str, np.ndarray]:
        """What the viewer needs at step t; finished cars stay where they stopped."""
        return {name: self.steps[name][t] for name in ("x", "y", "yaw", "vx", "laps")}


class EvalRecorder:
    """Collects one evaluation, track by track."""

    def __init__(self) -> None:
        self.episodes: list[Episodes] = []
        self._rows: list[dict[str, np.ndarray]] = []
        self._active: list[np.ndarray] = []

    def start(self, track: Track) -> None:
        self._track = track
        self._rows, self._active = [], []

    def record(self, env: BatchedEnv, controls: np.ndarray, active: np.ndarray) -> None:
        """Call before `env.step(controls)`: where each car is and what it does next."""
        st = env.state
        row = {f: getattr(st, f).astype(np.float32) for f in FIELDS[:7]}
        row["controls"] = np.asarray(controls, np.float32)
        row["laps"] = (env.travelled / env.track.length).astype(np.float32)
        if self._rows:  # finished cars keep their last pose
            last = self._rows[-1]
            row = {f: np.where(_rows(active, v), v, last[f]) for f, v in row.items()}
        self._rows.append(row)
        self._active.append(active.copy())

    def finish(self, laps: list[float], ends: list[str]) -> None:
        steps = {f: np.stack([r[f] for r in self._rows]) for f in FIELDS}
        active = np.stack(self._active)
        self.episodes.append(Episodes(self._track, steps, active, np.asarray(laps), ends))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {"tracks": np.asarray(len(self.episodes))}
        for k, ep in enumerate(self.episodes):
            arrays[f"{k}/track"] = np.asarray(json.dumps(ep.track.spec.to_dict()))
            arrays[f"{k}/active"] = ep.active
            arrays[f"{k}/final_laps"] = ep.laps
            arrays[f"{k}/ends"] = np.asarray(ep.ends)
            for f, v in ep.steps.items():
                arrays[f"{k}/{f}"] = v
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)


def _rows(mask: np.ndarray, like: np.ndarray) -> np.ndarray:
    return mask.reshape(mask.shape + (1,) * (like.ndim - 1))


def load_episodes(path: Path) -> list[Episodes]:
    with np.load(path) as data:
        out = []
        for k in range(int(data["tracks"])):
            spec = TrackSpec.from_dict(json.loads(str(data[f"{k}/track"])))
            out.append(
                Episodes(
                    Track(spec),
                    {f: data[f"{k}/{f}"] for f in FIELDS},
                    data[f"{k}/active"],
                    data[f"{k}/final_laps"],
                    [str(e) for e in data[f"{k}/ends"]],
                )
            )
    return out


@dataclass
class RunInfo:
    """A run folder, as the library lists it."""

    name: str
    folder: Path
    algorithm: str
    drift: bool
    weights: dict[str, float]
    goal: int
    evals: list[dict[str, float]]  # eval.csv rows

    @property
    def transitions(self) -> int:
        return int(self.evals[-1]["transitions"]) if self.evals else 0

    @property
    def best(self) -> dict[str, float] | None:
        return max(self.evals, key=lambda row: row["laps"]) if self.evals else None

    def recorded(self) -> list[int]:
        """Transitions at which evaluation episodes were saved, oldest first."""
        folder = self.folder / "episodes"
        found = (int(p.name.split(".")[0]) for p in folder.glob("*.npz") if p.stem.isdigit())
        return sorted(found)

    def episodes_at(self, transitions: int) -> Path:
        return self.folder / "episodes" / f"{transitions}.npz"

    def summary(self) -> str:
        best = self.best
        score = (
            f"best {best['laps']:.2f} laps at {int(best['transitions']):,}" if best else "no eval"
        )
        mode = f"{self.algorithm}, drift {'on' if self.drift else 'off'}"
        return f"{mode}, {self.transitions:,} of {self.goal:,}, {score}"


def read_run(folder: Path) -> RunInfo:
    try:
        settings = json.loads((folder / "settings.json").read_text())
    except (OSError, ValueError) as e:
        raise SettingsError(f"{folder.name} has no readable settings.json") from e
    evals: list[dict[str, float]] = []
    if (folder / "eval.csv").exists():
        with open(folder / "eval.csv", newline="") as f:
            evals = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    env = settings.get("env", {})
    weights = {k: v for k, v in env.get("rewards", {}).items() if k != "schema"}
    return RunInfo(
        folder.name,
        folder,
        settings.get("algorithm", "ddqn"),
        bool(env.get("drift", False)),
        weights,
        int(settings.get("transitions", 0)),
        evals,
    )


def list_runs(root: Path) -> list[RunInfo]:
    """Every run under `root`, newest first; folders that aren't runs are skipped."""
    folders = [p for p in root.glob("*") if (p / "settings.json").exists()]
    folders.sort(key=lambda p: (p / "settings.json").stat().st_mtime, reverse=True)
    return [read_run(p) for p in folders]


def import_run(source: Path, root: Path, name: str | None = None) -> RunInfo:
    """Copy a run folder, or a .zip of one, into `root`, e.g. one trained on another machine."""
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as z:
            settings = [n for n in z.namelist() if n.endswith("settings.json")]
            if not settings:
                raise SettingsError(f"{source.name} holds no run (no settings.json)")
            inner = min(settings, key=len).removesuffix("settings.json")
            target = root / (name or (Path(inner).name if inner else source.stem))
            _refuse_existing(target)
            staging = root / f".{target.name}.importing"
            shutil.rmtree(staging, ignore_errors=True)
            for member in z.namelist():
                rel = Path(member[len(inner) :]) if member.startswith(inner) else None
                if rel is None or member.endswith("/") or ".." in rel.parts or rel.is_absolute():
                    continue
                out = staging / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        if not (source / "settings.json").exists():
            raise SettingsError(f"{source} holds no run (no settings.json)")
        target = root / (name or source.name)
        _refuse_existing(target)
        staging = root / f".{target.name}.importing"
        shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(source, staging)
    try:
        info = read_run(staging)  # fails before anything shows up in the library
    except SettingsError:
        shutil.rmtree(staging)
        raise
    staging.rename(target)
    info.folder, info.name = target, target.name
    return info


def _refuse_existing(target: Path) -> None:
    if target.exists():
        raise SettingsError(f"there is already a run called {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
