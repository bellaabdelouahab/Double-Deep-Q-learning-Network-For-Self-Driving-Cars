"""Drop obstacles a policy never trained with onto its evaluation tracks, with and without
the safety layer: python obstacles.py <run folder> [obstacles per track] [seconds] [speed].
With a speed (m/s) they walk about and turn back at random.

Each drive starts from the track's start line, the obstacles kept clear of it; every
layout is new to the policy."""

import json
import sys
from pathlib import Path

import numpy as np

from sdc.agents.policy import load_player
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, End
from sdc.sim.obstacles import ObstacleSettings
from sdc.sim.safety import SafetySettings, guard
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import TrainSettings

LAYOUTS = 6


def drive(agent, env, safety):
    obs = env.reset()
    braked = steps = 0
    while True:
        controls = agent.env_actions(agent.act(obs, env.context, deterministic=True))
        if safety is not None:
            controls, brake = guard(env, controls, safety)
            braked += int(brake[0])
        before = abs(env.state.vx[0])  # the car resets once its episode ends
        out = env.step(controls)
        steps += 1
        if out.terminated[0] or out.truncated[0]:
            hit = out.end[0] in (End.CRASH, End.SPIN)  # stopping short (a stall) is no crash
            # hit while still moving: the car's fault; standing, something walked into it
            at_fault = hit and before > 0.2
            stopped = out.end[0] == End.STALL
            laps = out.episode_progress[0] / env.track.length
            speed = out.episode_progress[0] / (steps * env.agent_dt)
            return laps, hit, at_fault, stopped, speed, braked / steps
        obs = out.obs


def main(folder: Path, count: int, seconds: float, speed: float) -> None:
    s = TrainSettings.from_dict(json.loads((folder / "settings.json").read_text()))
    car = Car.builtin(s.car)
    tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
    env_s = s.env.replace(
        cars=1, episode_seconds=seconds, random_start=False, both_directions=False
    )
    probe = BatchedEnv(car, tracks[0], env_s, seed=0)
    agent = load_player(folder / "best.keras", probe.obs_size, probe.context_size, s.sac)
    for name, n, safety in (
        ("clean", 0, None),
        ("clean + safety", 0, SafetySettings()),
        (f"{count} obstacles", count, None),
        (f"{count} obstacles + safety", count, SafetySettings()),
        (f"{count} + safety for walkers", count, SafetySettings(walkers=speed)),
    ):
        rows = []
        per_10m = n * 10 / np.mean([t.length for t in tracks])
        laid = env_s.replace(
            obstacles=ObstacleSettings(
                per_10m=per_10m, every_seconds=1e9, speed=(speed / 2, speed), turn_seconds=2.0
            )
        )
        for t, track in enumerate(tracks):
            for layout in range(LAYOUTS if n else 1):
                env = BatchedEnv(car, track, laid, seed=100 * t + layout)
                rows.append(drive(agent, env, safety))
        laps, hit, at_fault, stopped, speed, braked = np.mean(rows, axis=0)
        print(
            f"{name:>22}: laps {laps:5.2f}  hit {hit:4.0%} (moving {at_fault:4.0%})  "
            f"stopped {stopped:4.0%}  "
            f"speed {speed:4.2f}  "
            f"safety braking {braked:4.1%}  ({len(rows)} drives)",
            flush=True,
        )


if __name__ == "__main__":
    args = sys.argv[1:] + [None] * 3
    main(
        Path(args[0]),
        int(args[1] or 6),
        float(args[2] or 60),
        float(args[3] or 0.0),  # walking speed, m/s
    )
