"""Train Stable-Baselines3's DQN on our env as a reference for agents/ddqn.py.

Same env, tracks, transition budget and evaluation as `sdc train`; hyperparameters matched
as closely as SB3 allows (it has no layer norm). SB3 uses PyTorch, so it isn't a dependency:

    uv run --with stable-baselines3 python tools/sb3_reference.py RUN [--settings FILE]

Writes eval.csv into the data folder's runs/RUN like our trainer does.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from sdc.paths import runs_dir
from sdc.sim.adapters import make_sb3_vec_env
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import TrainSettings, evaluate


class Policy:
    """Gives an SB3 model the `act` our evaluation calls."""

    def __init__(self, model: DQN) -> None:
        self.model = model

    def act(self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False) -> np.ndarray:
        action, _ = self.model.predict(np.hstack([obs, context]), deterministic=deterministic)
        return np.asarray(action)


class Evaluate(BaseCallback):
    def __init__(self, s: TrainSettings, folder: Path) -> None:
        super().__init__()
        self.s, self.folder = s, folder
        self.car = Car.builtin(s.car)
        self.tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
        self.next = s.eval_every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.s.eval_every
            s = self.s
            result = evaluate(Policy(self.model), self.car, self.tracks, s.env, s.eval_cars, s.seed)  # type: ignore[arg-type]
            row = {"transitions": self.num_timesteps, **result.as_row()}
            path = self.folder / "eval.csv"
            new = not path.exists()
            with path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(row, flush=True)
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--settings")
    args = parser.parse_args()
    s = TrainSettings.load(args.settings) if args.settings else TrainSettings()
    folder = runs_dir() / args.run
    folder.mkdir(parents=True, exist_ok=True)
    s.save(folder / "settings.json")

    a, n = s.agent, s.env.cars
    pool = TrackPool(s.train_tracks, seed=s.seed, settings=s.tracks)
    env = make_sb3_vec_env(BatchedEnv(Car.builtin(s.car), pool, s.env, seed=s.seed), "discrete")
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=a.learning_rate,
        buffer_size=a.replay_size,
        learning_starts=a.learning_starts,
        batch_size=a.batch_size,
        gamma=a.gamma,
        train_freq=1,  # one batched step = n transitions
        gradient_steps=max(1, round(n * a.replay_ratio)),
        # SB3 counts the target interval in transitions, we count gradient updates
        target_update_interval=round(a.target_update / a.replay_ratio),
        exploration_fraction=a.epsilon_transitions / s.transitions,
        exploration_initial_eps=a.epsilon_start,
        exploration_final_eps=a.epsilon_end,
        max_grad_norm=a.grad_clip,
        policy_kwargs={"net_arch": list(a.hidden)},
        seed=s.seed,
        verbose=0,
    )
    model.learn(s.transitions, callback=Evaluate(s, folder))


if __name__ == "__main__":
    main()
