from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING

from sdc import __version__
from sdc.paths import data_dir

if TYPE_CHECKING:
    from sdc.training.trainer import TrainSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sdc", description="Self-driving car simulator.")
    parser.add_argument("--version", action="version", version=f"sdc {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("info", help="show version and data folder")
    train = commands.add_parser("train", help="train an agent headless")
    train.add_argument("run", help="run name (a folder under the data folder's runs/)")
    train.add_argument("--transitions", type=int, help="stop after this many in total")
    train.add_argument("--settings", help="TrainSettings JSON file to start from")
    view = commands.add_parser("view", help="watch a trained policy drive")
    view.add_argument("run", nargs="?", help="run name; without it the cars just sit there")
    view.add_argument("--cars", type=int, default=8)
    view.add_argument("--screenshot", help="save a frame (or a clip, for .gif) and quit")
    view.add_argument("--after", type=float, default=5.0, help="seconds to run before saving")
    view.add_argument("--follow", action="store_true", help="start following the first car")
    view.add_argument("--train-settings", help="settings file for Train > Start training")
    drive = commands.add_parser("drive", help="drive a car yourself (arrows, Space)")
    drive.add_argument("run", nargs="?", help="a run whose policy drives the other cars")
    drive.add_argument("--cars", type=int, help="cars on track (default 1, or 4 with a run)")
    commands.add_parser("runs", help="list the runs in the data folder")
    replay = commands.add_parser("replay", help="watch a run's recorded evaluation drives")
    replay.add_argument("run")
    replay.add_argument("--at", type=int, help="transitions of the evaluation (default: best)")
    bring = commands.add_parser("import", help="copy a run folder or .zip into the library")
    bring.add_argument("source")
    bring.add_argument("--name", help="run name in the library (default: the folder's)")
    cloud = commands.add_parser(
        "cloud", help="print the line that trains in a cloud notebook, or train on Kaggle"
    )
    cloud.add_argument(
        "settings", nargs="+", help="settings files in the repo, e.g. experiments/...json"
    )
    cloud.add_argument(
        "--run", action="append", help="run name per settings file (default: the file's)"
    )
    cloud.add_argument("--commit", default="origin/main", help="pushed commit to train with")
    cloud.add_argument("--seconds", type=float, help="stop each run after this long")
    cloud.add_argument(
        "--kaggle", action="store_true", help="push to Kaggle (two T4s), one run per GPU"
    )
    cloud.add_argument("--kernel", help="Kaggle kernel name (default: sdc-<first run>)")
    cloud.add_argument(
        "--wait", action="store_true", help="with --kaggle: follow it, then import the runs"
    )
    scen = commands.add_parser("scenarios", help="build, list and look at scenario libraries")
    which = scen.add_subparsers(dest="action", required=True)
    build = which.add_parser("build", help="draw every family into a library folder")
    build.add_argument("--per-family", type=int, default=25, help="instances of each family")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--out", required=True, help="folder (in the data folder, or a path)")
    build.add_argument("--family", action="append", help="only these families")
    listing = which.add_parser("list", help="the families, their skills and counts")
    listing.add_argument("library", nargs="?", help="also count a library's instances")
    sheet = which.add_parser("gallery", help="thumbnails of a library in one PNG")
    sheet.add_argument("library", help="library folder (in the data folder, or a path)")
    sheet.add_argument("--out", required=True, help="PNG file to write")
    sheet.add_argument("--per-family", type=int, default=2, help="thumbnails of each family")
    bench = commands.add_parser("bench", help="measure simulator speed")
    bench.add_argument("--cars", type=int, default=16)
    bench.add_argument("--seconds", type=float, default=5.0)
    bench.add_argument("--train", action="store_true", help="also time SAC updates (CPU/GPU)")
    return parser


def train(run: str, transitions: int | None, settings_file: str | None) -> None:
    from sdc.paths import runs_dir
    from sdc.training.trainer import Trainer, TrainSettings

    folder = runs_dir() / run
    settings = None
    if not (folder / "settings.json").exists():
        settings = TrainSettings.load(settings_file) if settings_file else TrainSettings()
        if transitions:
            settings = settings.replace(transitions=transitions)
    chosen = settings or TrainSettings.load(folder / "settings.json")
    if chosen.jax is not None:
        from sdc.jax.training.trainer import JaxTrainer

        jax_trainer = JaxTrainer(folder, settings)
        print(f"training {run} in {folder} with JAX on {jax_device()}")
        try:
            jax_trainer.run()
        except KeyboardInterrupt:
            jax_trainer.checkpoint()
            print(f"stopped at {jax_trainer.transitions:,} transitions, checkpoint saved")
        return
    trainer = Trainer(folder, settings)
    if transitions and transitions != trainer.settings.transitions:
        print(f"run {run} already exists, continuing to its {trainer.settings.transitions:,}")
    print(f"training {run} in {folder}")
    try:
        trainer.run()
    except KeyboardInterrupt:
        trainer.checkpoint()
        print(f"stopped at {trainer.transitions:,} transitions, checkpoint saved")


def jax_device() -> str:
    import jax

    return str(jax.devices()[0].platform).upper()


def run_settings(run: str | None) -> TrainSettings | None:
    """A run's settings, so its policy drives the car and physics it learned with."""
    from sdc.paths import runs_dir
    from sdc.training.trainer import TrainSettings

    saved = runs_dir() / run / "settings.json" if run else None
    return TrainSettings.load(saved) if saved is not None and saved.exists() else None


def list_runs() -> None:
    from sdc.paths import runs_dir
    from sdc.training.library import list_runs

    found = list_runs(runs_dir())
    if not found:
        print(f"no runs in {runs_dir()}")
    for run in found:
        print(f"{run.name:24} {run.summary()}")


def replay(run: str, at: int | None) -> int:
    from sdc.paths import runs_dir
    from sdc.training.library import read_run

    info = read_run(runs_dir() / run)
    recorded = info.recorded()
    if not recorded:
        print(f"{run} has no recorded drives (runs record them from Phase 7 on)")
        return 1
    if at is None:
        scores = {int(row["transitions"]): row["laps"] for row in info.evals}
        at = max(recorded, key=lambda t: scores.get(t, -1.0))
    elif at not in recorded:
        print(f"no recording at {at:,}; there are: {', '.join(f'{t:,}' for t in recorded)}")
        return 1
    from sdc.ui.viewer import watch

    watch(None, run_settings=run_settings(run), replay=(info, at))
    return 0


def cloud_worker(
    settings: list[str], runs: list[str] | None, commit: str
) -> tuple[str, str, str, list[str]]:
    """The worker at `commit` for training `settings`: (sha, worker url, its hash, its args)."""
    import hashlib
    import subprocess
    from pathlib import Path

    from sdc.cloud.worker import REPO
    from sdc.settings import SettingsError

    def git(*args: str) -> bytes:
        return subprocess.run(["git", *args], capture_output=True, check=True).stdout

    names = runs or [Path(s).stem for s in settings]
    if len(names) != len(settings):
        raise SettingsError("give one --run per settings file, or none")
    sha = git("rev-parse", commit).decode().strip()
    worker = git("show", f"{sha}:src/sdc/cloud/worker.py")
    for path in settings:
        git("cat-file", "-e", f"{sha}:{path}")  # the worker fetches them from there
    url = f"https://raw.githubusercontent.com/{REPO}/{sha}/src/sdc/cloud/worker.py"
    args = ["--commit", sha]
    for path, name in zip(settings, names, strict=True):
        args += ["--settings", path, "--run", name]
    return sha, url, hashlib.sha256(worker).hexdigest(), args


def cloud_line(
    settings: list[str], runs: list[str] | None, commit: str, seconds: float | None = None
) -> str:
    """The notebook line for training `settings` at `commit`, pinned by the worker's hash."""
    _, url, digest, args = cloud_worker(settings, runs, commit)
    if seconds:
        args += ["--seconds", str(seconds)]
    return f"!curl -sL {url} -o worker.py && python worker.py --sha256 {digest} " + " ".join(args)


def cloud_kaggle(args: argparse.Namespace) -> int:
    """Push to Kaggle once; with --wait, follow it and import what it trained."""
    from pathlib import Path

    from sdc.cloud import kaggle
    from sdc.paths import data_dir, runs_dir
    from sdc.training.library import import_run

    _, url, digest, worker_args = cloud_worker(args.settings, args.run, args.commit)
    # Kaggle's image has jax, tensorflow and numba already: install only what it lacks
    worker_args += ["--no-deps"]
    if args.seconds:
        worker_args += ["--seconds", str(args.seconds)]
    names = args.run or [Path(s).stem for s in args.settings]
    kernel = f"{kaggle.user()}/{args.kernel or kaggle.slug(names[0])}"
    folder = data_dir() / "cloud" / kernel.split("/")[1]
    kaggle.push(folder / "push", kernel, url, digest, worker_args)
    print(f"pushed {kernel}: https://www.kaggle.com/code/{kernel} (live log under Logs)")
    if not args.wait:
        print(f"later: sdc cloud ... --kaggle --wait, or `kaggle kernels output {kernel}`")
        return 0
    state = kaggle.follow(kernel)
    zips = kaggle.download(kernel, folder / "output")
    for archive in zips:
        info = import_run(archive, runs_dir())
        print(f"imported {info.name}: {info.summary()}")
    if not zips:
        print(f"{kernel} ended {state} with no runs; its log is in {folder / 'output'}")
    return 0 if state.startswith("complete") and zips else 1


def scenarios(args: argparse.Namespace) -> int:
    from collections import Counter
    from pathlib import Path

    from sdc.sim.scenarios import FAMILIES, SKILLS, catalog  # noqa: F401 - registers families
    from sdc.sim.scenarios import library as lib

    def folder(name: str) -> Path:
        path = Path(name).expanduser()
        return path if path.is_absolute() or path.exists() else data_dir() / path

    if args.action == "build":
        out = folder(args.out)
        unknown = sorted(set(args.family or ()) - set(FAMILIES))
        if unknown:
            print(f"no such families: {', '.join(unknown)}")
            return 1
        rows, failed = lib.build(args.per_family, args.seed, out, args.family)
        print(f"{len(rows)} scenarios in {out}")
        for name, why in failed.items():
            print(f"  skipped {name}: {why}")
        return 0
    if args.action == "list":
        counts: Counter[str] = Counter()
        if args.library:
            index = lib.write_index(folder(args.library))
            counts = Counter(row["family"] for row in index)
        for name in sorted(FAMILIES):
            fam = FAMILIES[name]
            have = f"{counts[name]:5d}  " if args.library else ""
            print(f"{name:28} {have}{','.join(fam.skills):28} {fam.note}")
        per_skill = Counter(skill for fam in FAMILIES.values() for skill in fam.skills)
        print(f"{len(FAMILIES)} families; per skill: "
              + ", ".join(f"{s} {per_skill[s]}" for s in SKILLS))  # fmt: skip
        if args.library:
            print(f"{sum(counts.values())} scenarios in the library")
        return 0
    from sdc.sim.scenarios.gallery import gallery

    n = gallery(folder(args.library), Path(args.out), args.per_family)
    print(f"{n} thumbnails in {args.out}")
    return 0


def bench(cars: int, seconds: float, train: bool = False) -> None:
    import time

    import numpy as np

    from sdc.sim.car import Car
    from sdc.sim.env import BatchedEnv, EnvSettings
    from sdc.sim.track_gen import TrackPool

    env = BatchedEnv(Car.builtin(), TrackPool(4, seed=0), EnvSettings(cars=cars), seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    actions = rng.uniform([-1, 0, 0], [1, 1, 0], (256, cars, 3))
    for a in actions[:16]:  # compile and warm up
        env.step(a)
    steps, start = 0, time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        env.step(actions[steps % len(actions)])
        steps += 1
    print(
        f"{cars} cars: {steps * cars / elapsed:,.0f} transitions/s ({steps / elapsed:,.0f} steps/s)"
    )
    if train:
        bench_updates(env.obs_size, env.context_size, seconds)


def bench_updates(obs_size: int, context_size: int, seconds: float) -> None:
    """Gradient updates per second at the default batch, on whatever device TF picks."""
    import time

    import numpy as np
    import tensorflow as tf

    from sdc.agents.base import Transitions
    from sdc.agents.sac import SAC, SACSettings
    from sdc.sim.rewards import TERMS

    agent = SAC(obs_size, context_size, SACSettings(replay_size=10_000))
    rng = np.random.default_rng(0)
    n = 10_000

    def rand(*shape: int) -> np.ndarray:
        return rng.standard_normal((n, *shape)).astype(np.float32)

    stop = np.zeros(n, bool)
    agent.add(
        Transitions(
            rand(obs_size),
            rand(context_size),
            rand(3),
            rand(len(TERMS)),
            rand(obs_size),
            stop,
            stop,
        )
    )
    keep = lambda k: np.full((k, len(TERMS)), np.nan)  # noqa: E731 - the weights they were stored with
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    # the trainer asks for a few steps per env step; a bigger chunk shows the call overhead
    for steps in (4, 32):
        agent.update(keep, steps)  # compile
        updates, start = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - start) < seconds:
            agent.update(keep, steps)
            updates += steps
        print(
            f"SAC updates on the {device}, {steps} per call: {updates / elapsed:,.0f}/s, enough "
            f"for {updates / elapsed / agent.settings.replay_ratio:,.0f} transitions/s of training"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # the app and the trainer get their own commands in later phases
    if args.command == "train":
        train(args.run, args.transitions, args.settings)
    elif args.command == "view":
        from pathlib import Path

        from sdc.paths import runs_dir
        from sdc.training.trainer import TrainSettings
        from sdc.ui.viewer import watch

        policy = runs_dir() / args.run / "best.keras" if args.run else None
        shot = Path(args.screenshot) if args.screenshot else None
        settings = run_settings(args.run)
        trainer_settings = TrainSettings.load(args.train_settings) if args.train_settings else None
        watch(
            policy,
            cars=args.cars,
            screenshot=shot,
            after=args.after,
            follow=args.follow,
            train_settings=trainer_settings,
            run_settings=settings,
        )
    elif args.command == "drive":
        from sdc.paths import runs_dir
        from sdc.ui.viewer import watch

        policy = runs_dir() / args.run / "best.keras" if args.run else None
        cars = args.cars or (4 if args.run else 1)
        watch(policy, cars=cars, human=True, run_settings=run_settings(args.run))
    elif args.command == "runs":
        list_runs()
    elif args.command == "replay":
        return replay(args.run, args.at)
    elif args.command == "import":
        from pathlib import Path

        from sdc.paths import runs_dir
        from sdc.settings import SettingsError
        from sdc.training.library import import_run

        try:
            info = import_run(Path(args.source), runs_dir(), args.name)
        except SettingsError as e:
            print(e)
            return 1
        print(f"imported {info.name}: {info.summary()}")
    elif args.command == "cloud":
        import subprocess

        from sdc.settings import SettingsError

        try:
            if args.kaggle:
                return cloud_kaggle(args)
            print(cloud_line(args.settings, args.run, args.commit, args.seconds))
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("needs a git checkout with the commit pushed and the settings files in it")
            return 1
        except SettingsError as e:
            print(e)
            return 1
    elif args.command == "scenarios":
        from sdc.settings import SettingsError

        try:
            return scenarios(args)
        except SettingsError as e:
            print(e)
            return 1
    elif args.command == "bench":
        bench(args.cars, args.seconds, args.train)
    elif args.command in (None, "info"):
        print(f"sdc {__version__}")
        print(f"data folder: {data_dir()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
