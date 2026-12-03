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
    # below this share of the hardest stop the car can make, the policy is left to brake
    # itself; above it the guard brakes just as hard as the stop needs
    comfort: float = 0.7
    # how fast things around may walk (m/s): anything seen beside the path counts as on it
    # if it could step in before the car has stopped. 0 = everything stands still
    walkers: float = 0.0

    def validate(self) -> None:
        if min(self.margin, self.latency, self.corridor) < 0 or not 0 < self.grip_share <= 1:
            raise SettingsError("safety: distances can't be negative, grip_share in (0, 1]")
        if not 0 <= self.comfort < 1:
            raise SettingsError("safety: comfort must be in [0, 1)")


def clearance(
    env: BatchedEnv, corridor: float, steer: Array | None = None, reach: Array | None = None
) -> Array:
    """Metres ahead to the first LiDAR hit on each car's arc (cars,): the one `steer` (-1..1)
    asks for, or the one it is driving now. `reach` (cars,) widens the path by how far
    something could walk into it meanwhile."""
    angles, d = env.lidar.angles, env.scan
    px, py = d * np.cos(angles), d * np.sin(angles)
    if steer is None:
        curvature = env.state.yaw_rate / np.maximum(env.state.vx, 0.5)
    else:
        curvature = np.tan(np.asarray(steer) * env.params.max_steer) / env.params.wheelbase
    bend = curvature[:, None] * px**2 / 2  # the arc's sideways drift at px
    hit = d < env.settings.lidar.max_range * 0.999
    # a hit stands for the wall halfway to the next beam, which can be wider than the car
    gap = d * (angles[1] - angles[0] if len(angles) > 1 else 0.0) / 2
    wide = env.params.width / 2 + corridor + gap
    if reach is not None:
        wide = wide + np.asarray(reach)[:, None]
    on_path = hit & (px > 0) & (np.abs(py - bend) < wide)
    return np.where(on_path, px, np.inf).min(axis=1)


def guard(env: BatchedEnv, controls: Array, s: SafetySettings) -> tuple[Array, np.ndarray]:
    """The controls with the braking each car needs to stop short of what is on its path,
    and which cars got it. Graded like a car's emergency braking: nothing while the policy
    can still stop gently, as hard as needed after that, holding a stopped car."""
    p, v = env.params, np.maximum(env.state.vx, 0.0)
    hardest = s.grip_share * min(p.max_brake, p.mu * GRAVITY)
    # room to stop in once the scan's age and the margin are taken off
    # anything that could walk into the path before the car stops counts as on it
    reach = s.walkers * (s.latency + v / hardest)
    room = clearance(env, s.corridor, np.asarray(controls)[:, 0], reach) - s.margin - v * s.latency
    needed = v**2 / (2 * np.maximum(room, 1e-3)) / hardest  # share of the hardest stop
    blocked = room <= 0
    brake = blocked | (needed > s.comfort)
    out = np.array(controls, dtype=np.float64, copy=True)
    level = np.where(blocked, 1.0, np.minimum(needed, 1.0))
    # moving: that much brake at least; stopped: no creeping on, though it may back off
    moving = v > 0.05
    out[brake, 1] = np.where(
        moving[brake], np.minimum(out[brake, 1], -level[brake]), np.minimum(out[brake, 1], 0.0)
    )
    out[brake, 2] = 0.0  # a locked rear would lengthen the stop
    return out, brake
