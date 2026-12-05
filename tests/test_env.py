import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.adapters import GymEnv
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv, End, EnvSettings
from sdc.sim.lidar import Lidar, LidarSettings, beam_angles
from sdc.sim.physics import CarState, rear_slip_angle
from sdc.sim.rewards import DriftSettings, RewardWeights
from sdc.sim.track import Track, TrackSpec
from sdc.sim.track_gen import TrackPool


@pytest.fixture(scope="module")
def ring():
    a = np.linspace(0, 2 * math.pi, 252, endpoint=False)
    pts = [(10 * math.cos(t), 10 * math.sin(t)) for t in a]
    return Track(TrackSpec(id="ring", centerline=pts, width=[2.0] * len(pts)))


@pytest.fixture(scope="module")
def car():
    return Car.builtin()


@pytest.fixture(scope="module")
def pool():
    return TrackPool(2, seed=1)


def facing(x, y, yaw):
    state = CarState.zeros(1)
    state.x[:], state.y[:], state.yaw[:] = x, y, yaw
    return state


# --- lidar ---


def test_lidar_matches_hand_computed_distances(ring):
    lidar = Lidar(LidarSettings(beams=3, fov_deg=180), mount=(0.0, 0.0))
    # at (10, 0) facing +y: right hits the outer wall at x = 11, left the inner one at x = 9,
    # straight ahead is a chord of the outer circle: sqrt(11² - 10²)
    d = lidar.scan(ring, facing(10.0, 0.0, math.pi / 2))[0]
    assert d == pytest.approx([1.0, math.sqrt(21), 1.0], abs=0.02)


def test_lidar_range_limit_and_wall_start(ring):
    lidar = Lidar(LidarSettings(beams=1, max_range=2.0), mount=(0.0, 0.0))
    assert lidar.scan(ring, facing(10.0, 0.0, math.pi / 2))[0, 0] == pytest.approx(2.0)
    assert lidar.scan(ring, facing(12.0, 0.0, 0.0))[0, 0] == 0.0  # inside the wall


def test_lidar_mount_moves_the_origin(ring):
    lidar = Lidar(LidarSettings(beams=1, fov_deg=10), mount=(0.5, 0.0))
    # facing the outer wall from x = 10 with the sensor half a metre ahead
    assert lidar.scan(ring, facing(10.0, 0.0, 0.0))[0, 0] == pytest.approx(0.5, abs=0.02)


def test_lidar_noise_and_dropout(ring):
    lidar = Lidar(LidarSettings(beams=64, noise=0.05, dropout=0.5), mount=(0.0, 0.0))
    state = facing(10.0, 0.0, math.pi / 2)
    clean = lidar.scan(ring, state)
    noisy = lidar.scan(ring, state, np.random.default_rng(0))
    assert (noisy == lidar.settings.max_range).mean() > 0.3
    kept = noisy < lidar.settings.max_range
    assert not np.allclose(noisy[kept], clean[kept])


def test_beam_angles():
    assert beam_angles(32, 270)[[0, -1]] == pytest.approx([-math.radians(135), math.radians(135)])
    full = beam_angles(4, 360)
    assert np.diff(full) == pytest.approx([math.pi / 2] * 3)


# --- rewards ---


def test_drift_term_needs_drift_speed_and_progress():
    s = DriftSettings()
    slip = np.radians([30.0, 30.0, 30.0, 30.0, 2.0])
    vx = np.array([4.0, 4.0, 1.0, -3.0, 4.0])
    progress = np.array([0.2, -0.1, 0.2, 0.2, 0.2])
    term = rewards.drift_term(slip, vx, progress, True, 1.5, 0.05, s)
    assert term.tolist() == pytest.approx([s.cap * 4.0 * 0.05, 0, 0, 0, 0])
    assert rewards.drift_term(slip, vx, progress, False, 1.5, 0.05, s).tolist() == [0] * 5


def test_combine_scales_by_total_weight():
    terms = np.array(
        [[0.4, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    )
    w = RewardWeights(progress=1, speed=0, time=0.5, crash=8.5).vector()
    assert rewards.combine(terms, w) == pytest.approx([(0.4 - 0.5) / 10, (-0.5 - 8.5) / 10])


def test_stopping_never_beats_crashing():
    weights = RewardWeights(time=0.01, crash=10)
    with pytest.raises(SettingsError, match="stopping becomes cheaper"):
        weights.check_discount(0.995)
    weights.check_discount(0.999)  # 10 x 0.001 = 0.01
    RewardWeights().check_discount(0.995)  # the defaults pass
    # waiting n steps then crashing costs at least as much as crashing now
    w, gamma = RewardWeights(), 0.995
    for n in (1, 20, 60, 1000):
        wait = w.time * (1 - gamma**n) / (1 - gamma) + gamma**n * w.crash
        assert wait >= w.crash - 1e-9
    with pytest.raises(SettingsError):
        RewardWeights(progress=0, drift=0)


# --- env ---


def make(car, track, **kw):
    kw.setdefault("cars", 4)
    return BatchedEnv(car, track, EnvSettings(**kw), seed=0)


def test_observation_and_context_shapes(car, ring):
    env = make(car, ring)
    obs = env.reset()
    assert obs.shape == (4, 32 + 8) and obs.dtype == np.float32
    assert env.context.shape == (4, 14)
    hw = make(car, ring, observation="hardware")
    assert hw.reset().shape == (4, 32 + 7)  # with the accelerometer, without sideways speed
    assert hw.context.shape == (4, 13)  # no grip


def test_start_on_the_centre_line_facing_along_it(car, ring):
    env = make(car, ring, cars=8)
    obs = env.reset()
    radius = np.hypot(env.state.x, env.state.y)
    assert radius == pytest.approx(10.0, abs=0.01)
    heading_error, offset = obs[:, -2], obs[:, -1]
    assert np.abs(heading_error).max() < 0.01 and np.abs(offset).max() < 0.02
    assert set(env.direction) == {-1.0, 1.0}  # both directions get used


def test_driving_forward_makes_progress(car, ring):
    env = make(car, ring)
    env.reset()
    total = np.zeros(4)
    for _ in range(20):
        out = env.step(np.tile([0.0, 0.5, 0.0], (4, 1)))
        total += out.terms[:, rewards.PROGRESS]
    # straight ahead on a 10 m radius ring stays on track for a second
    assert not out.terminated.any()
    assert (total > 1.0).all()
    assert out.reward.mean() > 0


def test_driving_into_the_wall_crashes(car, ring):
    env = make(car, ring, random_start=False, both_directions=False)
    env.reset()
    for _ in range(40):
        out = env.step(np.tile([1.0, 1.0, 0.0], (4, 1)))  # full lock left into the inner wall
        if out.terminated.any():
            break
    assert out.terminated.all()
    assert (out.end == End.CRASH).all()
    assert (out.terms[:, rewards.CRASH] == 1).all()
    assert out.reward.max() < -0.5
    # the cars were reset and the final observation is kept separately
    assert (env.steps == 0).all()
    assert not np.allclose(out.final_obs, out.obs)


def test_standing_still_stalls(car, ring):
    env = make(car, ring, stall_seconds=1.0)
    env.reset()
    steps = 0
    while not (out := env.step(np.zeros((4, 3)))).terminated.any():
        steps += 1
    assert steps + 1 == 20  # 1 s at 20 Hz
    assert (out.end == End.STALL).all()


def test_time_limit_truncates(car, ring):
    env = make(car, ring, episode_seconds=1.0)
    env.reset()
    for _ in range(20):
        out = env.step(np.tile([0.0, 0.3, 0.0], (4, 1)))
    assert out.truncated.all() and not out.terminated.any()
    assert (out.end == End.TIME).all()
    assert (out.episode_steps == 20).all()


def test_open_track_finishes():
    pts = [(x, 0.0) for x in np.arange(0, 6.01, 0.25)]
    track = Track(TrackSpec(id="straight", centerline=pts, width=[2.0] * len(pts), closed=False))
    env = make(Car.builtin(), track, both_directions=False, cars=1)
    env.reset()
    for _ in range(100):
        out = env.step(np.array([[0.0, 1.0, 0.0]]))
        if out.terminated[0]:
            break
    assert out.end[0] == End.FINISHED
    assert out.episode_progress[0] == pytest.approx(6.0 - 2 * 0.9, abs=0.3)  # a step's travel


def test_same_seed_same_episode(car, pool):
    def run(seed):
        env = BatchedEnv(car, pool, EnvSettings(cars=4), seed=seed)
        obs = [env.reset()]
        rng = np.random.default_rng(1)
        for _ in range(50):
            obs.append(env.step(rng.uniform(-1, 1, (4, 3))).obs)
        return np.array(obs)

    assert np.array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))


def test_batched_cars_match_single_car_envs(car, ring):
    settings = dict(random_start=False, both_directions=False)
    batched = make(car, ring, cars=3, **settings)
    singles = [make(car, ring, cars=1, **settings) for _ in range(3)]
    batched.reset()
    for e in singles:
        e.reset()
    actions = np.array([[0.2, 1.0, 0.0], [-0.3, 0.6, 0.0], [0.0, -1.0, 1.0]])
    for _ in range(30):
        out = batched.step(actions)
        for i, e in enumerate(singles):
            single = e.step(actions[i : i + 1])
            assert single.reward[0] == pytest.approx(out.reward[i])
    for i, e in enumerate(singles):
        assert e.state.x[0] == pytest.approx(batched.state.x[i])


def test_action_delay(car, ring):
    env = make(car, ring, action_delay=2, random_start=False, both_directions=False)
    env.reset()
    env.step(np.tile([1.0, 0.0, 0.0], (4, 1)))
    env.step(np.zeros((4, 3)))
    assert env.state.steer == pytest.approx(0.0)  # the first action hasn't arrived yet
    env.step(np.zeros((4, 3)))
    assert (env.state.steer > 0).all()


def test_observation_delay(car, ring):
    env = make(car, ring, observation_delay=1)
    env.reset()
    first = env.step(np.tile([0.0, 1.0, 0.0], (4, 1)))
    second = env.step(np.tile([0.0, 1.0, 0.0], (4, 1)))
    speed = 32  # forward speed comes right after the lidar
    assert (first.obs[:, speed] == 0).all()  # still the observation from the reset
    assert (second.obs[:, speed] > 0).all()


def test_discrete_actions_cover_the_grid():
    assert DISCRETE_ACTIONS.shape == (30, 3)
    assert len({tuple(a) for a in DISCRETE_ACTIONS}) == 30


@pytest.mark.parametrize("kind", ["continuous", "discrete"])
def test_gymnasium_check_env(car, pool, kind):
    env = GymEnv(BatchedEnv(car, pool, EnvSettings(cars=1), seed=0), kind)
    check_env(env, skip_render_check=True)


def test_gym_env_needs_one_car(car, ring):
    with pytest.raises(ValueError, match="single car"):
        GymEnv(make(car, ring))


def test_sb3_vec_env_reports_terminal_observations(car, ring):
    pytest.importorskip("stable_baselines3")
    from sdc.sim.adapters import make_sb3_vec_env

    venv = make_sb3_vec_env(make(car, ring, random_start=False, both_directions=False))
    obs = venv.reset()
    assert obs.shape == (4, 51)
    for _ in range(40):
        venv.step_async(np.tile([1.0, 1.0, 0.0], (4, 1)))
        obs, _, done, infos = venv.step_wait()
        if done.any():
            break
    assert done.all()
    assert all("terminal_observation" in i and not i["TimeLimit.truncated"] for i in infos)


def test_set_rewards_changes_reward_and_context():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=3).tracks[0], EnvSettings(cars=2), seed=0)
    env.reset()
    before = env.context.copy()
    env.set_rewards(RewardWeights(progress=1, speed=0.5, time=0.05, crash=10, drift=0))
    assert not np.allclose(env.context, before)
    k = len(rewards.TERMS)
    assert np.allclose(env.context[:, -k:], env.weights / np.abs(env.weights).sum())
    out = env.step(np.zeros((2, 3)))
    assert np.allclose(out.reward, rewards.combine(out.terms, env.weights))


def test_drift_mode_pays_for_a_slide(car, ring):
    w = RewardWeights(drift=1.0)
    env = make(car, ring, cars=1, drift=True, random_start=False, both_directions=False, rewards=w)
    env.reset()
    paid = 0.0
    for k in range(60):
        action = [[0.0, 1.0, 0.0]] if k < 20 else [[0.8, 0.6, 1.0 if k < 27 else 0.0]]
        out = env.step(action)
        paid += out.terms[0, rewards.DRIFT]
        if out.terminated[0]:
            break
    assert paid > 0
    still = make(car, ring, cars=1, drift=False, random_start=False, both_directions=False)
    still.reset()
    for k in range(40):
        out = still.step([[0.0, 1.0, 0.0]] if k < 20 else [[0.8, 0.6, 1.0]])
        assert out.terms[0, rewards.DRIFT] == 0


def test_a_patch_makes_a_drifting_car_slide():
    from sdc.sim.surface import SurfaceSettings

    track = TrackPool(1, seed=3).tracks[0]
    slides = []
    for surface in (SurfaceSettings(), SurfaceSettings(patches_per_10m=0.1, grip=(0.3, 0.3))):
        env = BatchedEnv(
            Car.builtin(),
            track,
            EnvSettings(cars=1, drift=True, random_start=False, surface=surface),
            seed=0,
        )
        env.reset()
        if len(env.patches):  # put the only patch under the car
            env.patches[0, :3] = [env.state.x[0], env.state.y[0], 50.0]
        slip = 0.0
        for k in range(40):
            env.step(np.array([[0.6 * (k > 20), 1.0, 0.0]]))
            slip = max(slip, abs(float(rear_slip_angle(env.state, env.params)[0])))
        slides.append(slip)
    assert slides[1] > 2 * slides[0]
