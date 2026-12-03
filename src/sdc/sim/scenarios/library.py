"""Scenario library files: one `<id>.scenario.json` per instance, and an `index.json`.

    build(per_family=25, seed=0, out=folder)    # every registered family, N instances each
    tracks = load_tracks(folder)                # Tracks carrying their scenario (`Track.scenario`)

A file holds the whole scenario, its track included, so a library trains the same without
the code that drew it. Both simulators read the scenario off the track: where cars start,
the patches of low grip, the faults and how long a car may stall.
"""

from __future__ import annotations

import json
import os
import zlib
from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from sdc import geometry as geo
from sdc.settings import SettingsError
from sdc.sim.env import DisturbanceSettings
from sdc.sim.track import Track, TrackSpec

from . import FAMILIES, Scenario, Start

SCHEMA = 1
SUFFIX = ".scenario.json"
INDEX = "index.json"


def to_dict(sc: Scenario) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "family": sc.family,
        "track": sc.track.to_dict(),
        "patches": [list(p) for p in sc.patches],
        "start": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(sc.start).items()},
        "disturbances": {
            k: list(v) if isinstance(v, tuple) else v for k, v in sc.disturbances.items()
        },
        "stall_seconds": sc.stall_seconds,
        "car": sc.car,
        "skills": list(sc.skills),
        "note": sc.note,
    }


def from_dict(data: dict[str, Any]) -> Scenario:
    if data.get("schema") != SCHEMA:
        raise SettingsError(f"scenario: unsupported schema {data.get('schema')!r}")
    start = {
        k: tuple(float(x) for x in v) if isinstance(v, list) else int(v)
        for k, v in data.get("start", {}).items()
    }
    disturbances = {
        k: tuple(v) if isinstance(v, list) else v for k, v in data.get("disturbances", {}).items()
    }
    return Scenario(
        family=str(data["family"]),
        track=TrackSpec.from_dict(data["track"]),
        patches=[(float(x), float(y), float(r), float(g)) for x, y, r, g in data["patches"]],
        start=Start(**start),  # type: ignore[arg-type]
        disturbances=disturbances,
        stall_seconds=data.get("stall_seconds"),
        car=data.get("car"),
        skills=tuple(data.get("skills", ())),
        note=str(data.get("note", "")),
    )


def save(sc: Scenario, path: str | os.PathLike[str]) -> None:
    Path(path).write_text(json.dumps(to_dict(sc), separators=(",", ":")) + "\n")


def load(path: str | os.PathLike[str]) -> Scenario:
    try:
        return from_dict(json.loads(Path(path).read_text()))
    except (KeyError, TypeError, ValueError) as e:
        raise SettingsError(f"{path}: not a scenario ({e})") from e


def track(sc: Scenario) -> Track:
    """The scenario's track, carrying the scenario for the simulators."""
    return Track(sc.track, scenario=sc)


def check(sc: Scenario) -> None:
    """Raise SettingsError if the simulators can't run it."""
    if not sc.track.closed:
        raise SettingsError("scenario tracks must be closed")
    try:
        DisturbanceSettings().replace(**sc.disturbances)
    except TypeError as e:
        raise SettingsError(f"scenario disturbances: {e}") from e
    st = sc.start
    for name in ("s", "heading", "lateral", "speed", "yaw_rate"):
        lo, hi = getattr(st, name)
        if lo > hi:
            raise SettingsError(f"start.{name}: low above high")
    if st.direction not in (-1, 0, 1):
        raise SettingsError("start.direction must be -1, 0 or 1")
    if sc.stall_seconds is not None and sc.stall_seconds <= 0:
        raise SettingsError("stall_seconds must be positive")


def instance_rng(name: str, seed: int, i: int) -> np.random.Generator:
    """The generator instance `i` of family `name` is drawn with: distinct for every one."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), i])


def build(
    per_family: int, seed: int, out: Path, families: Iterable[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Draw `per_family` instances of every family into `out`; returns the index rows and the
    families that failed, with why. The index lists every file in the folder afterwards."""
    from . import catalog  # noqa: F401 - registers the families

    out.mkdir(parents=True, exist_ok=True)
    failed: dict[str, str] = {}
    for name in sorted(families or FAMILIES):
        fam = FAMILIES[name]
        made = []
        try:
            for i in range(per_family):
                sc = fam.build(instance_rng(name, seed, i))
                ident = f"{name}-{seed}-{i}"
                sc = replace(sc, track=sc.track.replace(id=ident))
                check(sc)
                made.append((ident, sc))
        except Exception as e:  # a family that can't be drawn is reported, not fatal
            failed[name] = f"{type(e).__name__}: {e}"
            continue
        for ident, sc in made:
            save(sc, out / f"{ident}{SUFFIX}")
    return write_index(out), failed


def write_index(folder: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(folder.glob(f"*{SUFFIX}")):
        sc = load(path)
        length = float(geo.cumulative_length(geo.as_points(sc.track.centerline), True)[-1])
        rows.append(
            {
                "id": sc.track.id,
                "file": path.name,
                "family": sc.family,
                "skills": list(sc.skills),
                "note": sc.note,
                "length": round(length, 2),
            }
        )
    (folder / INDEX).write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def files(folder: Path) -> list[Path]:
    found = sorted(folder.glob(f"*{SUFFIX}"))
    if not found:
        raise SettingsError(f"no {SUFFIX} files in {folder}")
    return found


def split(
    folder: Path, count: int, eval_per_family: int, seed: int
) -> tuple[list[Scenario], list[Scenario]]:
    """Training and held-out scenarios from a library: the first `eval_per_family` instances
    of every family (by file name) are held out, never trained on; `count` of the rest, a
    random subset by `seed`, are trained on."""
    by_family: dict[str, list[Scenario]] = {}
    for path in files(folder):
        sc = load(path)
        by_family.setdefault(sc.family, []).append(sc)
    held: list[Scenario] = []
    rest: list[Scenario] = []
    for name in sorted(by_family):
        found = by_family[name]
        held += found[:eval_per_family]
        rest += found[eval_per_family:]
    if count < len(rest):
        pick = np.random.default_rng(seed).choice(len(rest), count, replace=False)
        rest = [rest[i] for i in sorted(pick)]
    return rest, held


def load_tracks(folder: Path) -> list[Track]:
    return [track(load(p)) for p in files(folder)]
