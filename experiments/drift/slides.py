"""How much a run's evaluation drives slide: python slides.py <run folder> [transitions].

Rear slip angle while moving, share of time over 4/10/25 degrees, and how the controls are
used. Laps say how far a policy drives; this says whether it drifts to get there.
"""

import json
import sys
from pathlib import Path

import numpy as np

from sdc.sim.car import Car
from sdc.training.library import load_episodes, read_run


def main(folder: Path, at: int | None) -> None:
    info = read_run(folder)
    at = at or info.recorded()[-1]
    car = json.loads((folder / "settings.json").read_text()).get("car", "red")
    lr = Car.builtin(car).params().lr
    slip, controls = [], []
    for ep in load_episodes(info.episodes_at(at)):
        steps = {k: v[ep.active] for k, v in ep.steps.items()}
        moving = steps["vx"] > 1.5
        rear = np.arctan2(steps["vy"] - lr * steps["yaw_rate"], np.abs(steps["vx"]))
        slip.append(np.degrees(np.abs(rear))[moving])
        controls.append(steps["controls"])
    s, c = np.concatenate(slip), np.concatenate(controls)
    over = ", ".join(f">{d}° {np.mean(s > d):.0%}" for d in (4, 10, 25))
    print(f"{folder.name} at {at}: rear slip median {np.median(s):.1f}°, {over}")
    print(
        f"  throttle {c[:, 1].mean():.2f}, braking {np.mean(c[:, 1] < 0):.0%}, "
        f"handbrake {np.mean(c[:, 2] > 0.1):.0%}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
