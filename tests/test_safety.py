import itertools

import numpy as np
import pytest

from sdc.settings import SettingsError
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, EnvSettings
from sdc.sim.lidar import LidarSettings
from sdc.sim.obstacles import ObstacleSettings, lay_obstacles
from sdc.sim.safety import SafetySettings, clearance, guard
from sdc.sim.track import Track, TrackSpec
from sdc.sim.track_gen import TrackPool

LANE = Track(
    TrackSpec(
        id="lane", centerline=[(x, 0.0) for x in range(0, 31)], width=[2.0] * 31, closed=False
    )
)


def lane_env(x, speed):
    """Two cars on a straight lane facing its far end, `x` metres along, at `speed`."""
    s = EnvSettings(cars=2, both_directions=False, lidar=LidarSettings(noise=0.0, scan_hz=20.0))
    env = BatchedEnv(Car.builtin(), LANE, s, seed=0)
    env.reset()
    env.state.x[:], env.state.y[:], env.state.yaw[:] = x, 0.0, 0.0
    env.state.vx[:] = speed
    env.step(np.zeros((2, 3)))  # a fresh scan from there
    return env


def test_obstacles_are_walls_the_track_never_had():
    track = TrackPool(1, seed=3).tracks[0]
    start = track.pose_at(0.0)
    discs = lay_obstacles(
        track, 6, (0.25, 0.25), np.random.default_rng(0), np.array([[start.x, start.y]])
    )
    assert discs.shape == (6, 3)
    assert (np.hypot(discs[:, 0] - start.x, discs[:, 1] - start.y) >= 4.0).all()
    assert (track.distance(discs[:, :2]) > 0).all()  # on the track, not in a wall
    env = BatchedEnv(Car.builtin(), track, EnvSettings(cars=1, random_start=False), seed=0)
    env.reset()
    car = env.state.subset(np.ones(1, bool))
    ahead = [car.x[0] + 1.5 * np.cos(car.yaw[0]), car.y[0] + 1.5 * np.sin(car.yaw[0]), 0.3]
    nose = len(env.lidar.angles) // 2  # the two middle beams look straight ahead
    clear = env.lidar.scan(track, car)[0, nose - 1 : nose + 1]
    blocked = env.lidar.scan(track, car, discs=np.array([ahead]))[0, nose - 1 : nose + 1]
    assert (blocked < 1.5).all() and (blocked < clear).all()


def test_training_meets_new_layouts_and_never_starts_on_one():
    o = ObstacleSettings(per_10m=1.0, every_seconds=1.0)
    env = BatchedEnv(
        Car.builtin(), TrackPool(1, seed=3).tracks[0], EnvSettings(cars=8, obstacles=o), seed=0
    )
    env.reset()
    first = env.discs.copy()
    near = np.hypot(env.state.x[:, None] - first[:, 0], env.state.y[:, None] - first[:, 1])
    assert len(first) > 0 and near.min() >= 4.0
    for _ in range(20):  # one second at 20 Hz
        env.step(np.zeros((8, 3)))
    assert env.discs.shape == first.shape and not np.allclose(env.discs, first)


def test_obstacles_walk_about_and_turn_back():
    o = ObstacleSettings(per_10m=1.0, every_seconds=1e9, speed=(1.0, 1.0), turn_seconds=0.5)
    track = TrackPool(1, seed=3).tracks[0]
    env = BatchedEnv(Car.builtin(), track, EnvSettings(cars=2, obstacles=o), seed=0)
    env.reset()
    start, headings = env.discs.copy(), [env.disc_velocity.copy()]
    for _ in range(60):  # three seconds
        env.step(np.zeros((2, 3)))
        headings.append(env.disc_velocity.copy())
    moved = np.hypot(*(env.discs[:, :2] - start[:, :2]).T)
    assert (moved > 0).all() and (moved <= 3.0 + 1e-9).all()  # never faster than they walk
    assert (track.distance(env.discs[:, :2]) > 0).all()  # still on the track
    turned = [np.mean(np.sum(a * b, axis=1) < 0) for a, b in itertools.pairwise(headings)]
    assert max(turned) > 0  # some turned back the way they came


def test_the_guard_brakes_only_when_it_could_not_stop_otherwise():
    near = lane_env(np.array([26.0, 26.0]), np.array([6.0, 1.0]))
    gap = clearance(near, 0.1)
    assert ((gap > 2.5) & (gap < 4)).all()  # the lane's end, past the nose
    controls, brake = guard(near, np.tile([0.0, 1.0, 1.0], (2, 1)), SafetySettings())
    assert brake.tolist() == [True, False]  # 6 m/s needs ~3.6 m, 1 m/s half a metre
    assert controls[0].tolist() == [0.0, -1.0, 0.0] and controls[1].tolist() == [0.0, 1.0, 1.0]
    parked = lane_env(np.array([29.4, 29.4]), np.array([0.0, 0.0]))  # nose ~0.15 m short
    held, blocked = guard(parked, np.array([[0.0, 1.0, 0.0], [0.0, -0.5, 0.0]]), SafetySettings())
    assert blocked.all() and held[:, 1].tolist() == [
        0.0,
        -0.5,
    ]  # no creeping on; backing off is fine
    far = lane_env(np.array([5.0, 5.0]), np.array([6.0, 6.0]))
    assert not guard(far, np.zeros((2, 3)), SafetySettings())[1].any()
    with pytest.raises(SettingsError):
        SafetySettings(grip_share=0.0).validate()


def test_the_guard_brakes_as_hard_as_the_stop_needs():
    braking = []
    for x in (14.0, 25.0, 26.0):  # far, close, last moment, all at 6 m/s
        env = lane_env(np.array([x, x]), np.array([6.0, 6.0]))
        braking.append(guard(env, np.tile([0.0, 1.0, 0.0], (2, 1)), SafetySettings())[0][0, 1])
    assert braking[0] == 1.0  # still the policy's throttle
    assert -1.0 < braking[1] < -0.7 and braking[2] == -1.0


def test_a_shielded_run_trains_and_resumes(tmp_path):
    from sdc.agents.sac import SACSettings
    from sdc.training.trainer import Trainer, TrainSettings

    settings = TrainSettings(
        algorithm="sac",
        transitions=600,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=2,
        eval_every=600,
        keep_episodes=False,
        safety=SafetySettings(),
        env=EnvSettings(cars=4, episode_seconds=3.0, obstacles=ObstacleSettings(per_10m=1.0)),
        sac=SACSettings(learning_starts=200, batch_size=32, replay_size=2000, hidden=(16,)),
    )
    Trainer(tmp_path / "run", settings).run()
    assert Trainer(tmp_path / "run").settings.safety == SafetySettings()
