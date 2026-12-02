"""Local data folder (runs, checkpoints, user tracks and cars). Not tracked by git.

Defaults to the OS user data folder; set SDC_DATA_DIR to use another one.
"""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_data_path

APP_NAME = "sdc"
DATA_DIR_ENV = "SDC_DATA_DIR"


def data_dir() -> Path:
    override = os.environ.get(DATA_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return user_data_path(APP_NAME, appauthor=False)


def runs_dir() -> Path:
    return data_dir() / "runs"


def tracks_dir() -> Path:
    return data_dir() / "tracks"


def cars_dir() -> Path:
    return data_dir() / "cars"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
