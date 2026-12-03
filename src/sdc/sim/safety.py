"""A rule under the learnt driver, as on real robots: if the LiDAR sees something on the
path closer than the car can stop in, brake, whatever the policy wants. It needs no
training, so it also covers what training never showed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from sdc.geometry import Array
from sdc.settings import Settings, SettingsError
from sdc.sim.physics import GRAVITY

if TYPE_CHECKING:
    from sdc.sim.env import BatchedEnv


@dataclass(frozen=True)
class SafetySettings(Settings):
    SCHEMA: ClassVar[int] = 1

    margin: float = 0.3  # metres to stop short of anything
    latency: float = 0.15  # s from a scan to the brakes biting
    grip_share: float = 0.8  # of the tyres' grip a stop plans on
    corridor: float = 0.1  # metres each side of the car counted as its path

    def validate(self) -> None:
        if min(self.margin, self.latency, self.corridor) < 0 or not 0 < self.grip_share <= 1:
            raise SettingsError("safety: distances can't be negative, grip_share in (0, 1]")


def clearance(env: BatchedEnv, corridor: float) -> Array:
    """Metres ahead to the first LiDAR hit on the arc each car is driving now (cars,)."""
    angles, d = env.lidar.angles, env.scan
    px, py = d * np.cos(angles), d * np.sin(angles)
    v = np.maximum(env.state.vx, 0.5)[:, None]
    bend = (env.state.yaw_rate[:, None] / v) * px**2 / 2  # the arc's sideways drift at px
    hit = d < env.settings.lidar.max_range * 0.999
    # a hit stands for the wall halfway to the next beam, which can be wider than the car
    gap = d * (angles[1] - angles[0] if len(angles) > 1 else 0.0) / 2
    on_path = hit & (px > 0) & (np.abs(py - bend) < env.params.width / 2 + corridor + gap)
    return np.where(on_path, px, np.inf).min(axis=1)


def guard(env: BatchedEnv, controls: Array, s: SafetySettings) -> tuple[Array, np.ndarray]:
    """The controls with full brakes for cars that couldn't stop in time otherwise, and
    which cars those are."""
    p, v = env.params, np.maximum(env.state.vx, 0.0)
    decel = s.grip_share * min(p.max_brake, p.mu * GRAVITY)
    stop = v * s.latency + v**2 / (2 * decel) + s.margin
    brake = clearance(env, s.corridor) < stop
    out = np.array(controls, dtype=np.float64, copy=True)
    # moving: full brakes; stopped: no creeping on, though the policy may still back off
    out[brake, 1] = np.where(v[brake] > 0.05, -1.0, np.minimum(out[brake, 1], 0.0))
    out[brake, 2] = 0.0  # a locked rear would lengthen the stop
    return out, brake
