# Self-Driving Car

A 2D driving simulator where a reinforcement-learning agent learns to drive. The goal is a simulator that follows robotics conventions, so a trained driver can later move to a real RC car.

> **Status: v2 rewrite in progress.** The design is in [docs/DESIGN.md](docs/DESIGN.md). The phase plan is in section 17.
>
> The original version (pyglet + Double DQN, 2022–2024) lives on the [`legacy-main`](../../tree/legacy-main) branch and the `v1-legacy` tag.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for the environment and a universal lock file (`uv.lock`).

```bash
pip install uv            # once, if uv isn't installed
uv sync                   # creates .venv with Python 3.11 and installs everything
uv run pytest             # tests
uv run ruff check .       # lint
uv run ruff format .      # format
uv run mypy               # type check
uv run python -m sdc --version
```

## Layout

```
src/sdc/        the package (see docs/DESIGN.md section 3)
tests/          pytest tests
docs/           design and documentation
```

## Licence

See [LICENSE](LICENSE). Free for non-commercial use.
