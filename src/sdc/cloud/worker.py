"""Train on a cloud notebook (Kaggle, Colab) and leave a run the app can import.

Paste the line `sdc cloud` prints into a notebook cell. Until the package is installed this
file uses only the standard library: it checks its own hash, installs `sdc` at the exact
commit, trains headless, and zips the run folder into the platform's output folder, where
`sdc import <name>.zip` picks it up. Running it again resumes the same run.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = "bellaabdelouahab/Double-Deep-Q-learning-Network-For-Self-Driving-Cars"


def output_dir() -> Path:
    """Where the platform keeps files after the session: Kaggle, Colab, or here."""
    for folder in ("/kaggle/working", "/content"):
        if Path(folder).is_dir():
            return Path(folder)
    return Path.cwd() / "sdc-cloud"


def check_self(expected: str | None) -> None:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if expected and digest != expected:
        sys.exit(f"worker.py has sha256 {digest}, expected {expected}: refusing to run it")


def settings_file(path: str, repo: str, commit: str, out: Path) -> Path:
    """The settings as a local file: `path` itself, or that path in the repo at `commit`."""
    if Path(path).is_file():
        return Path(path)
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
    local = out / Path(path).name
    with urllib.request.urlopen(url, timeout=30) as response:
        local.write_bytes(response.read())
    return local


def gpus() -> str:
    probe = "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')))"
    found = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    count = found.stdout.strip().splitlines()[-1] if found.returncode == 0 and found.stdout else "?"
    return count


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--commit", required=True, help="the commit to install and train with")
    p.add_argument("--settings", required=True, help="settings file, local or in the repo")
    p.add_argument("--run", required=True, help="run name, also the zip's name")
    p.add_argument("--sha256", help="this file's expected hash")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--no-install", action="store_true", help="use the installed sdc as is")
    p.add_argument("--bench", action="store_true", help="time the simulator and updates first")
    args = p.parse_args(argv)

    check_self(args.sha256)
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        sys.exit(f"sdc needs Python 3.10-3.13, this is {sys.version.split()[0]}")
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_install:
        package = f"sdc @ git+https://github.com/{args.repo}@{args.commit}"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    print(f"GPUs: {gpus()}  output: {out}", flush=True)
    data = out / "sdc-data"
    env = {**os.environ, "SDC_DATA_DIR": str(data)}
    settings = settings_file(args.settings, args.repo, args.commit, out)
    if args.bench:
        subprocess.run([sys.executable, "-m", "sdc", "bench", "--train"], check=True, env=env)
    train = [sys.executable, "-m", "sdc", "train", args.run, "--settings", str(settings)]
    subprocess.run(train, check=True, env=env)

    archive = shutil.make_archive(str(out / args.run), "zip", data / "runs", args.run)
    print(f"done: download {archive} and run `sdc import {Path(archive).name}`")


if __name__ == "__main__":
    main()
