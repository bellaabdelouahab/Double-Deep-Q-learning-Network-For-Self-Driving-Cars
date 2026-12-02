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
    bench = commands.add_parser("bench", help="measure simulator speed")
    bench.add_argument("--cars", type=int, default=16)
    bench.add_argument("--seconds", type=float, default=5.0)
    return parser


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
    if args.command == "bench":
        bench(args.cars, args.seconds)
    elif args.command in (None, "info"):
        print(f"sdc {__version__}")
        print(f"data folder: {data_dir()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
