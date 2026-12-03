"""`sdc cloud --kaggle`: train on Kaggle's GPUs from here, and bring the runs back.

It pushes a small Kaggle script that fetches `worker.py` at a pushed commit, checks its hash
and runs it, so Kaggle trains exactly the code `sdc cloud` prints a line for. One push per
kernel at a time: a second push while one is queued or running stacks versions in Kaggle's
queue, so it is refused. With `wait`, it follows the run and imports every zip it left.

Needs the `kaggle` command signed in (`~/.kaggle/access_token` or `kaggle.json`).
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from sdc.settings import SettingsError

ACCELERATOR = "NvidiaTeslaT4"  # two of them on Kaggle; without one a GPU script queues forever
BUSY = ("queued", "running")
DONE = ("complete", "error", "cancel")

SCRIPT = '''"""sdc on Kaggle, pushed by `sdc cloud --kaggle`: the checked worker at one commit."""
import hashlib, subprocess, sys, urllib.request
URL = {url!r}
SHA256 = {digest!r}
worker = urllib.request.urlopen(URL, timeout=60).read()
if hashlib.sha256(worker).hexdigest() != SHA256:
    sys.exit("worker.py does not match the hash it was pushed with")
open("worker.py", "wb").write(worker)
subprocess.run([sys.executable, "worker.py", *{args!r}], check=True)
'''


def kaggle(*args: str) -> str:
    try:
        done = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    except FileNotFoundError as e:
        raise SettingsError("needs the kaggle command: `uv tool install kaggle`") from e
    if done.returncode != 0:
        raise SettingsError(f"kaggle {args[0]} {args[1]}: {(done.stdout + done.stderr).strip()}")
    return done.stdout


def user() -> str:
    found = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not found or found.group(1) == "None":
        raise SettingsError("kaggle has no username: run `kaggle config set -n username -v ...`")
    return found.group(1)


def slug(name: str) -> str:
    """A kernel name Kaggle accepts, from a run name."""
    return "sdc-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def status(kernel: str) -> str:
    """queued, running, complete, error, cancel... or "none" for a kernel never pushed."""
    try:
        out = kaggle("kernels", "status", kernel)
    except SettingsError as e:
        # Kaggle answers a kernel that doesn't exist yet with 404 or, for a private slug, with
        # "Permission 'kernels.get' was denied"
        if any(k in str(e).lower() for k in ("404", "not found", "denied")):
            return "none"
        raise
    found = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
    return found.group(1).lower() if found else out.strip()


def push(
    folder: Path,
    kernel: str,
    url: str,
    digest: str,
    worker_args: list[str],
    accelerator: str = ACCELERATOR,
) -> str:
    """Write the script and metadata into `folder` and push them once; returns the kernel."""
    state = status(kernel)
    if state.startswith(BUSY):
        raise SettingsError(
            f"{kernel} is {state} already: wait for it, or stop it on kaggle.com "
            "(another push would only queue behind it)"
        )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(SCRIPT.format(url=url, digest=digest, args=worker_args))
    name = kernel.split("/")[1]
    meta = {
        "id": kernel,
        "title": name,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    kaggle("kernels", "push", "-p", str(folder), "--accelerator", accelerator)
    return kernel


def follow(kernel: str, every: float = 60.0, say: Callable[[str], None] = print) -> str:
    """Wait for the kernel to finish, saying each change of state; returns the last."""
    last = ""
    while True:
        state = status(kernel)
        if state != last:
            say(f"{kernel}: {state}")
            last = state
        if state.startswith(DONE):
            return state
        time.sleep(every)


def download(kernel: str, into: Path) -> list[Path]:
    """The kernel's output files; returns the run zips among them."""
    into.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", kernel, "-p", str(into))
    return sorted(into.glob("*.zip"))
