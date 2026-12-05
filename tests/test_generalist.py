import numpy as np
import pytest

from sdc.agents.base import relabel
from sdc.agents.sac import SACSettings
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, EnvSettings
from sdc.sim.lidar import LidarSettings
from sdc.sim.rewards import RewardWeights
from sdc.sim.track_gen import TrackPool
from sdc.training.context import Curriculum, GeneralistSettings, sample_weights
from sdc.training.trainer import Trainer, TrainSettings

TRACK = TrackPool(1, seed=3).tracks[0]


def env(cars, drift=False):
    s = EnvSettings(
        cars=cars,
        drift=drift,
        random_start=False,
        both_directions=False,
        lidar=LidarSettings(noise=0.0),  # its noise comes from one stream for all cars
    )
    return BatchedEnv(Car.builtin(), TRACK, s, seed=0)


def drive(e, steps=60, drift=None):
    e.reset()
    if drift is not None:
        e.car_drift[:] = drift  # without a sampler, resets keep it
    actions = np.tile([0.6, 1.0, 0.0], (e.n, 1))
    actions[:, 2] = np.arange(e.n) % 2  # handbrake on every other car, to make them slide
    outs = []
    for k in range(steps):
        actions[:, 0] = 0.8 * np.sin(k / 8)
        outs.append(e.step(actions))
    return outs


def test_each_car_steps_with_its_own_physics():
    mixed = env(4)
    outs = drive(mixed, drift=np.array([True, True, False, False]))
    alone = {True: drive(env(4, drift=True)), False: drive(env(4, drift=False))}
    for car, drift in enumerate([True, True, False, False]):
        for out, ref in zip(outs, alone[drift], strict=True):
            assert out.obs[car] == pytest.approx(ref.obs[car], abs=1e-6)
            assert out.terms[car] == pytest.approx(ref.terms[car], abs=1e-6)
    assert not np.any([o.terms[2:, rewards.DRIFT] for o in outs])  # grip cars never drift


def test_context_follows_each_car():
    e = env(3)
    w = np.array(
        [[1, 0, 0.05, 10, 0, 0, 0, 0], [2, 1, 0.1, 10, 2, 0, 0, 0], [1, 0, 0.05, 10, 1, 0, 0, 0]],
        float,
    )
    e.sampler = lambda rng, k: (w[:k], np.array([False, True, True])[:k])
    e.reset()
    ctx = e.context
    assert ctx.shape == (3, e.context_size)
    k = len(rewards.TERMS)
    assert ctx[:, -k - 1] == pytest.approx([-1, 1, 1])  # drift flag, before the weights
    assert ctx[1, -k:] == pytest.approx(w[1] / w[1].sum())
    reward = e.step(np.zeros((3, 3))).reward
    terms = e.step(np.zeros((3, 3))).terms
    assert e.car_weights == pytest.approx(w) and reward.shape == (3,)
    assert rewards.combine(terms, w)[1] != pytest.approx(rewards.combine(terms, w[[0]])[0])


def test_nan_rows_keep_the_weights_they_were_driven_with():
    context = np.zeros((2, 8), np.float32)
    context[:, -8:] = [0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    terms = np.array([[1.0, 0, 1, 0, 0, 0, 0, 0], [1.0, 0, 1, 0, 0, 0, 0, 0]])
    fresh = np.array([[np.nan] * 8, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    reward, new = relabel(context, terms, fresh)
    assert reward[0] == pytest.approx(0.5) and new[0, -8:] == pytest.approx(context[0, -8:])
    assert new[1, -8:] == pytest.approx([0, 0, 0, 0.5, 0.5, 0, 0, 0])


def test_sampled_weights_never_make_stopping_cheaper():
    s = GeneralistSettings()
    for w in sample_weights(s, 0.995, np.random.default_rng(0), 500):
        RewardWeights(*w).check_discount(0.995)
    with pytest.raises(SettingsError):
        GeneralistSettings(time_factor=(0.5, 1.0)).validate()


def test_curriculum_widens_in_stages():
    c = Curriculum(GeneralistSettings(advance_laps=1.0), RewardWeights(), False, 0.995)
    rng = np.random.default_rng(0)
    w, drift = c.episode(rng, 100)
    assert not drift.any() and (w == RewardWeights().vector()).all()
    assert np.isnan(c.relabel(rng, 8)).all()
    assert not c.advance(0.5) and c.advance(1.2) and c.name == "drift mixed in"
    w, drift = c.episode(rng, 1000)
    assert 0.4 < drift.mean() < 0.6 and (w == RewardWeights().vector()).all()
    assert c.advance(2.0) and not c.advance(5.0)  # the last stage stays
    w, _ = c.episode(rng, 1000)
    assert w[:, 4].std() > 0.3
    fresh = ~np.isnan(c.relabel(rng, 1000)[:, 0])
    assert 0.4 < fresh.mean() < 0.6


def test_trainer_moves_through_the_stages_and_resumes(tmp_path):
    settings = TrainSettings(
        algorithm="sac",
        transitions=1200,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=2,
        eval_every=400,
        checkpoint_every=600,
        log_every=400,
        keep_episodes=False,
        env=EnvSettings(cars=4, episode_seconds=3.0),
        sac=SACSettings(learning_starts=200, batch_size=32, replay_size=4000, hidden=(16,)),
        generalist=GeneralistSettings(enabled=True, advance_laps=-1.0),  # every eval advances
    )
    trainer = Trainer(tmp_path / "run", settings)
    trainer.run()
    assert trainer.curriculum is not None and trainer.curriculum.stage == 2
    rows = (tmp_path / "run" / "train.csv").read_text().splitlines()
    assert rows[0].split(",")[2] == "stage"
    stored = trainer.agent.replay.context[: trainer.agent.replay.size]
    k = len(rewards.TERMS)
    assert len(np.unique(stored[:, -k - 1])) == 2  # drift on and off both driven
    assert len(np.unique(stored[:, rewards.DRIFT - k])) > 2  # and many drift weights

    resumed = Trainer(tmp_path / "run")
    assert resumed.curriculum is not None and resumed.curriculum.stage == 2
