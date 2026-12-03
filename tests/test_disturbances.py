"""Mid-episode disturbances (`DisturbanceSettings`): each kind does what it says, and off
(the default) changes nothing."""

import numpy as np
import pytest

from sdc.settings import SettingsError
from sdc.sim.car import Car
from sdc.sim.env import (
    BRAKE_FAILURE,
    HIDDEN,
    NEVER,
    PULL,
    SENSITIVITY,
    BatchedEnv,
    DisturbanceSettings,
    EnvSettings,
    onset_steps,
)
from sdc.sim.lidar import LidarSettings
from sdc.sim.track import Track, TrackSpec

OFF = DisturbanceSettings()
ALL = DisturbanceSettings(pull=1.0, brake_failure=1.0, sensitivity=1.0, hidden=1.0)


@pytest.fixture(scope="module")
def straight():
    pts = [(x, 0.0) for x in np.arange(0, 40.01, 0.25)]
    return Track(TrackSpec(id="straight", centerline=pts, width=[3.0] * len(pts), closed=False))


@pytest.fixture(scope="module")
def car():
    return Car.builtin()


def make(car, track, disturbances=OFF, **kw) -> BatchedEnv:
    kw = dict(cars=1, both_directions=False, lidar=LidarSettings(noise=0.0)) | kw
    env = BatchedEnv(car, track, EnvSettings(disturbances=disturbances, **kw), seed=0)
    env.reset()
    return env


def forced(car, track, kind: int, at: int = 0, **values) -> BatchedEnv:
    """An env whose car gets just `kind`, from step `at`, with the given values."""
    env = make(car, track, ALL)
    env.disturb_at[:] = NEVER
    env.disturb_at[:, kind] = at
    for name, value in values.items():
        getattr(env, name)[:] = value
    return env


def drive(env: BatchedEnv, action, steps: int):
    for _ in range(steps):
        out = env.step(np.array([action], dtype=float))
    assert not (out.terminated | out.truncated).any()
    return out


def test_off_by_default_and_old_settings_load():
    assert not EnvSettings().disturbances.active
    data = EnvSettings().to_dict()
    del data["disturbances"]  # saved before disturbances existed
    assert EnvSettings.from_dict(data) == EnvSettings()
    s = EnvSettings(disturbances=ALL)
    assert EnvSettings.from_dict(s.to_dict()) == s


@pytest.mark.parametrize(
    "bad",
    [dict(pull=1.5), dict(hidden=-0.1), dict(start=(0.8, 0.2)), dict(brake_kept=(0.5, 1.5))],
)
def test_validation(bad):
    with pytest.raises(SettingsError):
        DisturbanceSettings(**bad)


def test_nothing_set_in_changes_nothing(car, straight):
    # active settings, but no disturbance due: the same run as without any
    plain = make(car, straight)
    quiet = make(car, straight, ALL)
    quiet.disturb_at[:] = NEVER
    rng = np.random.default_rng(0)
    for _ in range(40):
        a = np.column_stack([rng.uniform(-0.2, 0.2, 1), rng.uniform(-1, 1, 1), rng.random(1)])
        p, q = plain.step(a), quiet.step(a)
        assert np.array_equal(p.obs, q.obs) and np.array_equal(p.terms, q.terms)
    assert np.array_equal(plain.context, quiet.context)


def test_pull_steers_the_car_to_one_side(car, straight):
    env = forced(car, straight, PULL, pull=0.3)
    plain = make(car, straight)
    drive(env, [0.0, 0.3, 0.0], 10)
    out = drive(plain, [0.0, 0.3, 0.0], 10)
    assert plain.state.steer[0] == 0.0
    assert env.state.steer[0] == pytest.approx(0.3 * env.params.max_steer)
    assert env.state.y[0] > plain.state.y[0] + 0.01  # positive steering is to the left
    # the policy sees the throttle and handbrake it chose, not what reached the car
    assert env.last_controls == pytest.approx(plain.last_controls)
    assert out.obs[0, -4:-2] == pytest.approx([0.3, 0.0])


def test_late_onset(car, straight):
    env = forced(car, straight, PULL, at=5, pull=0.5)
    drive(env, [0.0, 0.3, 0.0], 5)  # steps 0..4
    assert env.state.steer[0] == 0.0
    drive(env, [0.0, 0.3, 0.0], 1)
    assert env.state.steer[0] > 0.0


def test_brake_failure_weakens_braking_but_not_reversing(car, straight):
    def slowdown(env, action):
        drive(env, [0.0, 1.0, 0.0], 15)
        before = env.state.vx[0]
        drive(env, action, 4)
        return before - env.state.vx[0]

    coasting = slowdown(make(car, straight), [0.0, 0.0, 0.0])  # drag alone
    for action in ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]):  # brake, handbrake
        full = slowdown(make(car, straight), action) - coasting
        faded = slowdown(forced(car, straight, BRAKE_FAILURE, brake_kept=0.3), action) - coasting
        assert full > 0.5 and 0.2 * full < faded < 0.45 * full, action
    # from standstill, negative throttle reverses as usual
    plain = make(car, straight)
    env = forced(car, straight, BRAKE_FAILURE, brake_kept=0.3)
    drive(plain, [0.0, -1.0, 0.0], 5)
    drive(env, [0.0, -1.0, 0.0], 5)
    assert env.state.vx[0] < -0.1
    assert env.state.vx[0] == pytest.approx(plain.state.vx[0])


def test_sensitivity_scales_steering_and_throttle(car, straight):
    env = forced(car, straight, SENSITIVITY, gain=[0.5, 0.5])
    plain = make(car, straight)
    drive(env, [0.4, 0.6, 0.0], 10)
    drive(plain, [0.4, 0.6, 0.0], 10)
    assert env.state.steer[0] == pytest.approx(0.5 * plain.state.steer[0])
    assert 0.1 < env.state.vx[0] < 0.8 * plain.state.vx[0]
    strong = forced(car, straight, SENSITIVITY, gain=[1.5, 1.5])
    drive(strong, [0.0, 0.6, 0.0], 10)
    plain = make(car, straight)
    drive(plain, [0.0, 0.6, 0.0], 10)
    assert strong.state.vx[0] > plain.state.vx[0]


def test_hidden_inputs_read_zero(car, straight):
    env = forced(car, straight, HIDDEN, at=3)
    beams = env.settings.lidar.beams
    env.hidden[0, [0, 5, 9]] = True  # three beams
    env.hidden[0, beams : beams + 3] = True  # speed, sideways speed, yaw rate
    plain = make(car, straight)
    for k in range(6):
        out, ref = env.step(np.array([[0.1, 0.8, 0.0]])), plain.step(np.array([[0.1, 0.8, 0.0]]))
        assert np.array_equal(env.state.x, plain.state.x)  # the car itself is unaffected
        if k + 1 < 3:
            assert np.array_equal(out.obs, ref.obs)
        else:
            dark = env.hidden[0]
            assert (out.obs[0, dark] == 0).all() and (ref.obs[0, dark] != 0).all()
            assert np.array_equal(out.obs[0, ~dark], ref.obs[0, ~dark])


def test_draws_and_redraws_on_reset(car, straight):
    d = DisturbanceSettings(pull=1.0, brake_failure=0.5, hidden=1.0, hidden_motion=0.5)
    s = EnvSettings(cars=400, disturbances=d)
    env = BatchedEnv(car, straight, s, seed=0)
    env.reset()
    lo, hi = onset_steps(s)
    assert 1 <= lo < hi < s.max_steps
    at = env.disturb_at
    assert ((at[:, PULL] >= lo) & (at[:, PULL] <= hi)).all()
    assert (at[:, SENSITIVITY] == NEVER).all()
    assert 0.35 < (at[:, BRAKE_FAILURE] < NEVER).mean() < 0.65
    size = np.abs(env.pull)
    assert (size >= 0.05).all() and (size <= 0.25).all() and (env.pull > 0).mean() > 0.3
    assert ((env.brake_kept >= 0.2) & (env.brake_kept <= 0.6)).all()
    beams = s.lidar.beams
    share = env.hidden[:, :beams].mean(axis=1)
    assert (share >= 0.09).all() and (share <= 0.51).all()
    motion = env.hidden[:, beams : beams + 3]
    assert (motion.all(axis=1) | ~motion.any(axis=1)).all()
    assert 0.35 < motion[:, 0].mean() < 0.65
    assert not env.hidden[:, beams + 3 :].any()  # steering, controls, heading, offset stay
    before = env.disturb_at.copy()
    env._reset_cars(np.arange(400) < 200)
    assert (env.disturb_at[:200] != before[:200]).any()
    assert np.array_equal(env.disturb_at[200:], before[200:])
