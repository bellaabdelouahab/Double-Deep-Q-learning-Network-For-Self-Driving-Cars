"""Score saved policies more reliably than the 16-episode evaluation during training.

    python experiments/stability/rescore.py RUNS_DIR run_a run_b ...

For each run, its best.keras and its final policy (the checkpoint) are evaluated 6 times with
different start seeds (spread = measurement noise) and once over 128 episodes (the number to
compare).
"""

import sys
from pathlib import Path

import numpy as np

from sdc.agents.ddqn import DDQN, DDQNSettings
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import TrainSettings, evaluate


def main() -> None:
    runs = Path(sys.argv[1])
    for name in sys.argv[2:]:
        s = TrainSettings.load(runs / name / "settings.json")
        car = Car.builtin(s.car)
        tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
        env = BatchedEnv(car, tracks[0], s.env, seed=0)
        playing = DDQNSettings(batch_size=1, replay_size=1)
        for policy in ("best.keras", "checkpoint"):
            agent = DDQN(env.obs_size, env.context_size, len(DISCRETE_ACTIONS), playing)
            if policy == "checkpoint":
                folder = runs / name / "checkpoint"
                average = folder / "average.weights.h5"
                agent.online.load_weights(
                    average if average.exists() else folder / "online.weights.h5"
                )
            else:
                agent.load_policy(runs / name / policy)
            laps = [evaluate(agent, car, tracks, s.env, s.eval_cars, k).laps for k in range(6)]
            big = evaluate(agent, car, tracks, s.env, 32, 100)
            print(
                f"{name}/{policy}: 128 episodes {big.laps:.2f} laps, crash {big.crash_rate:.2f}"
                f" | 16-episode spread {np.mean(laps):.2f} +- {np.std(laps):.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
