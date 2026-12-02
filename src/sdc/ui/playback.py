"""Replaying a run's recorded evaluation drives in the viewer (design 11.3)."""

from __future__ import annotations

import numpy as np

from sdc.training.library import Episodes, RunInfo, load_episodes
from sdc.ui.scene import Scene

PAUSE_AT_END = 40  # steps the last frame stays up before the replay starts over


class Playback:
    def __init__(self, run: RunInfo, transitions: int) -> None:
        self.run, self.transitions = run, transitions
        self.episodes = load_episodes(run.episodes_at(transitions))
        self.track = 0
        self.t = 0

    @property
    def current(self) -> Episodes:
        return self.episodes[self.track]

    def next_track(self) -> None:
        self.track = (self.track + 1) % len(self.episodes)
        self.t = 0

    def advance(self, steps: int) -> None:
        self.t = (self.t + steps) % (self.current.length + PAUSE_AT_END)

    def scene(self) -> Scene:
        ep = self.current
        f = ep.frame(min(self.t, ep.length - 1))
        return Scene(ep.track, f["x"], f["y"], f["yaw"], f["vx"], np.zeros((ep.cars, 0)), f["laps"])

    def caption(self, car: int) -> str:
        ep = self.current
        ended = "" if ep.active[min(self.t, ep.length - 1), car] else f"  {ep.ends[car]}"
        return (
            f"replay {self.run.name} at {self.transitions:,}   track {self.track + 1}/"
            f"{len(self.episodes)}   car {car + 1}/{ep.cars}   final {ep.laps[car]:.2f} laps{ended}"
        )
