"""Does one policy change how it drives with its context? (Phase 9's "done when".)

    python experiments/generalist/style.py RUN_FOLDER [--policy best.keras]

Drives the evaluation tracks under a few styles (drift on or off, different reward weights)
and prints laps, speed, crash rate and how many metres each car spent sliding. A generalist
should slide more as the drift weight goes up, and not at all with drift off.
"""

import argparse
from pathlib import Path

import numpy as np

from sdc.agents.policy import load_player
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, End
from sdc.sim.rewards import RewardWeights
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import TrainSettings

STYLES = {
    "clean, drift off": (False, RewardWeights()),
    "clean, drift on": (True, RewardWeights()),
    "fast": (True, RewardWeights(speed=1.0)),
    "drifter": (True, RewardWeights(drift=1.0, speed=0.25)),
    "show-off": (True, RewardWeights(drift=2.0, speed=0.5)),
}


def drive(agent, env: BatchedEnv, tracks, seed: int) -> dict[str, float]:
    laps, crashes, speeds, sliding = [], [], [], []
    for k, track in enumerate(tracks):
        obs = env.reset(seed=seed + k, track=track)
        finished = np.zeros(env.n, dtype=bool)
        slid = np.zeros(env.n)
        while not finished.all():
            out = env.step(agent.env_actions(agent.act(obs, env.context, deterministic=True)))
            cap = env.settings.drift_reward.cap
            slid += np.where(finished, 0, out.terms[:, rewards.DRIFT] / cap)
            done = (out.terminated | out.truncated) & ~finished
            for i in np.flatnonzero(done):
                laps.append(out.episode_progress[i] / track.length)
                crashes.append(out.end[i] in (End.CRASH, End.SPIN, End.STALL))
                speeds.append(out.episode_progress[i] / (out.episode_steps[i] * env.agent_dt))
                sliding.append(slid[i])
            finished |= done
            obs = out.obs
    return {
        "laps": np.mean(laps),
        "speed": np.mean(speeds),
        "crash": np.mean(crashes),
        "slid_m": np.mean(sliding),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--policy", default="best.keras")
    parser.add_argument("--cars", type=int, default=8)
    args = parser.parse_args()
    s = TrainSettings.load(args.run / "settings.json")
    car = Car.builtin(s.car)
    tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
    print(f"{'style':18} {'laps':>6} {'m/s':>6} {'crash':>6} {'slid m':>7}")
    for name, (drift, weights) in STYLES.items():
        env = BatchedEnv(
            car, tracks[0], s.env.replace(cars=args.cars, drift=drift, rewards=weights)
        )
        agent = load_player(args.run / args.policy, env.obs_size, env.context_size, s.sac)
        r = drive(agent, env, tracks, seed=0)
        print(f"{name:18} {r['laps']:6.2f} {r['speed']:6.2f} {r['crash']:6.2f} {r['slid_m']:7.1f}")


if __name__ == "__main__":
    main()
