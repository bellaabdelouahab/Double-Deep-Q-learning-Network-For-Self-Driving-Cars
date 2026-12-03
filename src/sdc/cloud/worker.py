"""Train on a cloud notebook (Kaggle, Colab) and leave a run the app can import.

Paste the line `sdc cloud` prints into a notebook cell, or let `sdc cloud --kaggle` push it as
a Kaggle script. Until the package is installed this file uses only the standard library: it
checks its own hash, installs `sdc` at the exact commit, trains headless, and zips each run
folder into the platform's output folder, where `sdc import <name>.zip` picks it up. Running
it again resumes the same runs.

Several runs (`--settings`/`--run` given more than once) train side by side, one per GPU, and
every line they print shows up live in the notebook's log, prefixed with the run's name.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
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


def gpus() -> int:
    """GPUs on the machine, from nvidia-smi (TensorFlow would take a while to ask)."""
    try:
        found = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    except FileNotFoundError:
        return 0
    return sum(line.startswith("GPU ") for line in found.stdout.splitlines())


def install(repo: str, commit: str, no_deps: bool) -> None:
    package = f"sdc @ git+https://github.com/{repo}@{commit}"
    if no_deps:
        # an image that already has jax, tensorflow, numba (Kaggle's) only lacks these two:
        # seconds instead of minutes, and its own GPU builds stay as they are
        command = ["install", "-q", "--no-deps", "pyglet", package]
    else:
        command = ["install", "-q", package]
    subprocess.run([sys.executable, "-m", "pip", *command], check=True)


def start(
    run: str, settings: Path, env: dict[str, str], seconds: float | None, out: Path
) -> tuple[subprocess.Popen[str], threading.Thread]:
    """`sdc train` in the background, its output copied live to the log and to `run`.log."""
    train = [sys.executable, "-m", "sdc", "train", run, "--settings", str(settings)]
    if seconds:
        train = ["timeout", "--signal=INT", str(int(seconds)), *train]  # INT: it checkpoints
    child = subprocess.Popen(
        train, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

    def tee() -> None:
        assert child.stdout is not None
        with open(out / f"{run}.log", "w") as log:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(f"[{run}] {line.rstrip()}", flush=True)

    copier = threading.Thread(target=tee)
    copier.start()
    return child, copier


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--commit", required=True, help="the commit to install and train with")
    p.add_argument(
        "--settings", required=True, action="append", help="settings file, local or in the repo"
    )
    p.add_argument("--run", required=True, action="append", help="run name, also the zip's")
    p.add_argument("--sha256", help="this file's expected hash")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--no-install", action="store_true", help="use the installed sdc as is")
    p.add_argument(
        "--no-deps", action="store_true", help="install only sdc and pyglet, use the rest as is"
    )
    p.add_argument("--seconds", type=float, help="stop each run after this long (checkpointed)")
    p.add_argument("--bench", action="store_true", help="time the simulator and updates first")
    args = p.parse_args(argv)
    if len(args.settings) != len(args.run):
        p.error("give one --run per --settings")

    check_self(args.sha256)
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        sys.exit(f"sdc needs Python 3.10-3.13, this is {sys.version.split()[0]}")
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_install:
        began = time.time()
        install(args.repo, args.commit, args.no_deps)
        print(f"installed sdc {args.commit[:7]} in {time.time() - began:.0f} s", flush=True)

    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    count = gpus()
    print(f"GPUs: {count}  output: {out}", flush=True)
    data = out / "sdc-data"
    env = {**os.environ, "SDC_DATA_DIR": str(data), "TF_CPP_MIN_LOG_LEVEL": "3"}
    if args.bench:
        subprocess.run([sys.executable, "-m", "sdc", "bench", "--train"], check=True, env=env)
    children = []
    for i, (run, path) in enumerate(zip(args.run, args.settings, strict=True)):
        settings = settings_file(path, args.repo, args.commit, out)
        own = dict(env, CUDA_VISIBLE_DEVICES=str(i % count)) if count else env
        children.append((run, *start(run, settings, own, args.seconds, out)))
    failed = []
    for run, child, copier in children:
        code = child.wait()
        copier.join()
        if code not in (0, 124, 130):  # 124/130: stopped by --seconds, after a checkpoint
            failed.append(f"{run} (exit {code})")
    for run, _, _ in children:
        if (data / "runs" / run).is_dir():
            archive = shutil.make_archive(str(out / run), "zip", data / "runs", run)
            print(f"done: download {archive} and run `sdc import {Path(archive).name}`")
    if failed:
        sys.exit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
