import numpy as np
import pytest

from sdc.agents.sac import SACSettings
from sdc.settings import SettingsError
from sdc.sim.car import Car
from sdc.sim.env import REF_MASS, BatchedEnv, EnvSettings, RandomiseSettings
from sdc.sim.physics import CarState, Controls, drift_params, step_drift
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import Trainer, TrainSettings

TRACK = TrackPool(1, seed=3).tracks[0]
WIDE = RandomiseSettings(
    mass=(0.7, 1.3),
    grip=(0.6, 1.2),
    power=(0.8, 1.2),
    steer_rate=(0.7, 1.0),
    lidar_noise=(0.0, 0.05),
    extra_action_delay=2,
    extra_observation_delay=1,
)


def env(cars=8, **kw):
    return BatchedEnv(Car.builtin(), TRACK, EnvSettings(cars=cars, **kw), seed=0)


def test_off_by_default():
    assert not RandomiseSettings().active and WIDE.active
    with pytest.raises(SettingsError):
        RandomiseSettings(grip=(0.0, 1.0)).validate()
    with pytest.raises(SettingsError):
        RandomiseSettings(extra_action_delay=-1).validate()


def test_each_episode_draws_its_own_car():
    e = env(randomise=WIDE)
    e.reset()
    f = e.car_factors
    assert (f[:, 0] >= 0.7).all() and (f[:, 0] <= 1.3).all() and f[:, 0].std() > 0
    assert e.car_drift_p[:, 3] == pytest.approx(e.drift[3] * f[:, 0])  # mass
    assert e.car_drift_p[:, 5] == pytest.approx(e.drift[5] * f[:, 1])  # grip
    assert e.car_grip_p[:, 6] == pytest.approx(e.grip[6] * f[:, 2])  # power
    assert e.context[:, 2] == pytest.approx(e.params.mass * f[:, 0] / REF_MASS - 1, rel=1e-5)
    assert e.context[:, 3] == pytest.approx(e.params.mu * f[:, 1] - 1, rel=1e-5)
    assert set(e.action_delays) <= {0, 1, 2} and set(e.observation_delays) <= {0, 1}
    before = f.copy()
    e._reset_cars(np.arange(8) < 2)
    assert (e.car_factors[2:] == before[2:]).all() and (e.car_factors[:2] != before[:2]).all()


def test_hardware_profile_hides_grip():
    e = env(observation="hardware", randomise=WIDE)
    e.reset()
    assert e.context_size == env(observation="hardware").context_size
    assert e.context[:, 2].std() > 0  # mass is still known


def test_per_car_parameters_match_separate_cars():
    p = Car.builtin().params()
    packed = drift_params(p, 1.5)
    slippery = packed.copy()
    slippery[5] *= 0.5
    both = CarState.zeros(2)
    alone = [CarState.zeros(1), CarState.zeros(1)]
    for st in (both, *alone):
        st.vx[:] = 4.0
    controls = Controls(np.array([0.8, 0.8]), np.array([1.0, 1.0]), np.zeros(2))
    one = Controls(np.array([0.8]), np.array([1.0]), np.zeros(1))
    peak = np.zeros(2)
    for _ in range(200):
        step_drift(both, controls, np.vstack([packed, slippery]), 0.005)
        step_drift(alone[0], one, packed, 0.005)
        step_drift(alone[1], one, slippery, 0.005)
        peak = np.maximum(peak, np.abs(both.vy))
    assert both.yaw[0] == pytest.approx(alone[0].yaw[0])
    assert both.yaw[1] == pytest.approx(alone[1].yaw[0])
    assert peak[1] > 2 * peak[0]  # less grip slides more


def test_each_car_waits_its_own_delay():
    e = env(cars=3, action_delay=0, randomise=RandomiseSettings(extra_action_delay=2))
    e.reset()
    e.action_delays[:] = [0, 1, 2]
    applied = []
    for k in range(5):
        e.step(np.full((3, 3), [0.1 * (k + 1), 0.0, 0.0]))
        applied.append(e.last_controls[:, 0].copy())
    applied = np.array(applied)
    assert applied[:, 0] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    assert applied[:, 1] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
    assert applied[:, 2] == pytest.approx([0.0, 0.0, 0.1, 0.2, 0.3])


def test_each_car_sees_with_its_own_delay():
    e = env(cars=2, randomise=RandomiseSettings(extra_observation_delay=1))
    e.reset()
    e.observation_delays[:] = [0, 1]
    first = e.step(np.full((2, 3), [0.0, 1.0, 0.0])).obs
    second = e.step(np.full((2, 3), [0.0, 1.0, 0.0])).obs
    assert second[1] == pytest.approx(e._obs[0][1]) and second[0] == pytest.approx(e._obs[1][0])
    assert first[0] == pytest.approx(e._obs[0][0])  # car 0, no delay, saw step 1 as it was


def test_each_car_has_its_own_imu_offset():
    e = env(cars=4, observation="hardware", randomise=RandomiseSettings(imu_bias=0.05))
    e.reset()
    assert e.imu_bias.std() > 0
    still = e.step(np.zeros((4, 3))).obs  # standing still, the gyro reads its offset
    gyro = e.settings.lidar.beams + 1
    assert still[:, gyro] == pytest.approx(e.imu_bias[:, 0], abs=1e-6)


def test_noise_per_car():
    e = env(cars=2, randomise=RandomiseSettings(lidar_noise=(0.0, 0.0)))
    e.reset()
    clean = e.lidar.scan(e.track, e.state)
    e.car_noise[:] = [0.0, 0.2]
    noisy = e.lidar.scan(e.track, e.state, np.random.default_rng(1), e.car_noise)
    assert noisy[0] == pytest.approx(clean[0])
    assert not np.allclose(noisy[1], clean[1])


def test_a_sweeping_lidar_sees_each_beam_from_where_the_car_was():
    from sdc.sim.lidar import Lidar, LidarSettings

    e = env(cars=1)
    e.reset()
    st = e.state.subset(np.ones(1, bool))
    st.vx[:], st.vy[:], st.yaw_rate[:] = 8.0, 0.0, 0.0
    sweep = Lidar(LidarSettings(sweep=True), e.lidar.mount).scan(e.track, st)
    still = Lidar(LidarSettings(), e.lidar.mount)
    assert sweep[0, -1] == pytest.approx(still.scan(e.track, st)[0, -1])  # the newest beam
    back = st.subset(np.ones(1, bool))
    age = 31 / 32 / 10.0
    back.x[:] -= 8.0 * np.cos(st.yaw) * age
    back.y[:] -= 8.0 * np.sin(st.yaw) * age
    assert sweep[0, 0] == pytest.approx(still.scan(e.track, back)[0, 0])  # the oldest one


def test_trains_on_the_hardware_profile_under_randomisation(tmp_path):
    settings = TrainSettings(
        algorithm="sac",
        transitions=800,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=2,
        eval_every=400,
        checkpoint_every=800,
        log_every=400,
        keep_episodes=False,
        env=EnvSettings(
            cars=4, episode_seconds=3.0, observation="hardware", drift=True, randomise=WIDE
        ),
        sac=SACSettings(learning_starts=200, batch_size=32, replay_size=2000, hidden=(16,)),
    )
    trainer = Trainer(tmp_path / "run", settings)
    trainer.run()
    assert trainer.agent.updates > 0
    assert Trainer(tmp_path / "run").settings.env.randomise == WIDE


def test_motion_sensors_can_be_noisy():
    clean, noisy = env(cars=4), env(cars=4, motion_noise=0.05)
    a, b = clean.reset(seed=1), noisy.reset(seed=1)
    speed = clean.settings.lidar.beams  # the speed reading follows the LiDAR beams
    assert (a[:, speed] == 0).all() and np.abs(b[:, speed]).max() > 0
    with pytest.raises(SettingsError):
        EnvSettings(motion_noise=-0.1).validate()


def test_hardware_profile_feels_acceleration():
    e = env(cars=1, observation="hardware", drift=True)
    e.reset()
    beams = e.settings.lidar.beams
    for _ in range(20):
        obs = e.step(np.array([[0.0, 1.0, 0.0]])).obs
    assert e.accel[0, 0] > 1.0 and obs[0, beams + 2] == pytest.approx(e.accel[0, 0] / 10, abs=1e-4)
    for _ in range(40):
        e.step(np.array([[0.5, 0.3, 0.0]]))
    st = e.state
    assert e.accel[0, 1] == pytest.approx(st.vx[0] * st.yaw_rate[0], rel=0.2)  # in a turn
    assert e.obs_size == beams + 7


def test_locked_wheels_read_zero_speed():
    e = env(cars=1, observation="hardware", drift=True, random_start=False)
    e.reset()
    for _ in range(15):  # about 2.8 m/s, before the first corner
        obs = e.step(np.array([[0.0, 1.0, 0.0]])).obs
    speed = e.settings.lidar.beams
    assert obs[0, speed] > 0.3
    obs = e.step(np.array([[0.0, 0.0, 1.0]])).obs  # yank the handbrake
    assert obs[0, speed] == 0.0 and e.state.vx[0] > 1.5  # the car still slides on
