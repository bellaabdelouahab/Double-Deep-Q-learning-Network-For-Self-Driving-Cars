import numpy as np
import pytest

from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, EnvSettings
from sdc.sim.track import Track, TrackSpec
from sdc.ui.drive import Keys, keyboard_controls


def test_key_mapping():
    assert keyboard_controls(Keys()).tolist() == [0, 0, 0]
    assert keyboard_controls(Keys(left=True, up=True)).tolist() == [1, 1, 0]
    assert keyboard_controls(Keys(right=True, down=True, handbrake=True)).tolist() == [-1, -1, 1]
    assert keyboard_controls(Keys(left=True, right=True)).tolist() == [0, 0, 0]


def test_driving_with_keys_moves_and_turns_the_car():
    pts = [(10 * np.cos(t), 10 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 252, endpoint=False)]
    ring = Track(TrackSpec(id="ring", centerline=pts, width=[3.0] * len(pts)))
    env = BatchedEnv(
        Car.builtin(), ring, EnvSettings(cars=1, random_start=False, both_directions=False)
    )
    env.reset()
    yaw = env.state.yaw[0]
    for _ in range(10):
        env.step(keyboard_controls(Keys(up=True, left=True))[None])
    assert env.state.vx[0] > 1.0
    assert np.sin(env.state.yaw[0] - yaw) > 0  # turned left


def test_steering_turns_gradually_and_centres():
    from sdc.ui.drive import Steering

    s = Steering(sensitivity=0.5, speed=2.0)
    left = Keys(left=True)
    assert s.controls(left, 0.1)[0] == pytest.approx(0.2)  # 2 lock/s for 0.1 s
    for _ in range(10):
        s.controls(left, 0.1)
    assert s.angle == pytest.approx(0.5)  # capped by the sensitivity
    s.controls(Keys(), 0.1)
    assert s.angle == pytest.approx(0.1)  # back towards centre twice as fast
