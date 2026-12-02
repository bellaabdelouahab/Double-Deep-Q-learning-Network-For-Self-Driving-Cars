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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # the app and the trainer get their own commands in later phases
    if args.command in (None, "info"):
        print(f"sdc {__version__}")
        print(f"data folder: {data_dir()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
