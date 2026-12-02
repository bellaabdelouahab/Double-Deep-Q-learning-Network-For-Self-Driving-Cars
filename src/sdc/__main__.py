from __future__ import annotations

import argparse
import logging
import sys

from sdc import __version__
from sdc.paths import data_dir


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
    bench = commands.add_parser("bench", help="measure simulator speed")
    bench.add_argument("--cars", type=int, default=16)
    bench.add_argument("--seconds", type=float, default=5.0)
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
    trainer = Trainer(folder, settings)
    if transitions and transitions != trainer.settings.transitions:
        print(f"run {run} already exists, continuing to its {trainer.settings.transitions:,}")
    print(f"training {run} in {folder}")
    try:
        trainer.run()
    except KeyboardInterrupt:
        trainer.checkpoint()
        print(f"stopped at {trainer.transitions:,} transitions, checkpoint saved")


def bench(cars: int, seconds: float) -> None:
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
        trainer_settings = TrainSettings.load(args.train_settings) if args.train_settings else None
        watch(
            policy,
            cars=args.cars,
            screenshot=shot,
            after=args.after,
            follow=args.follow,
            train_settings=trainer_settings,
        )
    elif args.command == "drive":
        from sdc.paths import runs_dir
        from sdc.ui.viewer import watch

        policy = runs_dir() / args.run / "best.keras" if args.run else None
        cars = args.cars or (4 if args.run else 1)
        watch(policy, cars=cars, human=True)
    elif args.command == "bench":
        bench(args.cars, args.seconds)
    elif args.command in (None, "info"):
        print(f"sdc {__version__}")
        print(f"data folder: {data_dir()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
