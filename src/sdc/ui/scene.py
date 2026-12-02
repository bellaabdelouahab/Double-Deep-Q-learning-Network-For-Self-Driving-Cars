"""What the viewer draws: a track and where the cars are. It comes from the viewer's own env
or from frames a training process sends, and the drawing code doesn't care which."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sdc.sim.env import BatchedEnv
from sdc.sim.track import Track


@dataclass
class Scene:
    track: Track
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    scan: np.ndarray  # (cars, beams) metres
    laps: np.ndarray
    angles: np.ndarray = field(default_factory=lambda: np.zeros(0))  # beam angles, car frame
    mount: tuple[float, float] = (0.0, 0.0)  # LiDAR position on the car

    @property
    def n(self) -> int:
        return len(self.x)

    @classmethod
    def from_env(cls, env: BatchedEnv, laps: np.ndarray) -> Scene:
        st = env.state
        return cls(
            env.track,
            st.x.copy(),
            st.y.copy(),
            st.yaw.copy(),
            st.vx.copy(),
            env.scan.copy(),
            laps,
            env.lidar.angles,
            env.lidar.mount,
        )

    def update(self, frame: dict[str, Any]) -> None:
        """Take car positions from a training frame."""
        for name in ("x", "y", "yaw", "vx", "scan", "laps"):
            setattr(self, name, np.asarray(frame[name]))

    def beams(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Start (2,) and ends (beams, 2) of car i's LiDAR rays, world coordinates."""
        c, s = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        mx, my = self.mount
        origin = np.array([self.x[i] + c * mx - s * my, self.y[i] + s * mx + c * my])
        angles = self.yaw[i] + self.angles
        ends = origin + self.scan[i][:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        return origin, ends
