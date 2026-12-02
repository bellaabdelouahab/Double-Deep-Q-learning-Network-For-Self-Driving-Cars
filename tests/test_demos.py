import itertools

import numpy as np
import pytest

from sdc.settings import SettingsError
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv, EnvSettings
from sdc.sim.track import Track, TrackSpec
from sdc.training.demos import DemoRecorder, load_demos, nearest_action
from sdc.training.trainer import Trainer, TrainSettings
from sdc.ui.drive import Keys, keyboard_controls
from test_ddqn import tiny_run


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))


def test_every_key_combination_is_an_exact_action():
    for pressed in itertools.product([False, True], repeat=5):
        controls = keyboard_controls(Keys(*pressed))
        assert DISCRETE_ACTIONS[nearest_action(controls)].tolist() == controls.tolist()


def record_drive(steps=150, cars=2, **settings):
    pts = [(10 * np.cos(t), 10 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 252, endpoint=False)]
    ring = Track(TrackSpec(id="ring", centerline=pts, width=[3.0] * len(pts)))
    env = BatchedEnv(Car.builtin(), ring, EnvSettings(cars=cars, **settings), seed=0)
    obs, rec = env.reset(), DemoRecorder()
    for k in range(steps):
        controls = keyboard_controls(Keys(left=k % 3 == 0, up=True))
        actions = np.zeros((cars, 3))
        actions[0] = controls
        context = env.context
        out = env.step(actions)
        rec.record(obs, context, controls, out)
        obs = out.obs
    return env, rec


def test_recorded_drive_round_trips():
    env, rec = record_drive()
    path = rec.save()
    demos = load_demos((path.stem,), env.obs_size, env.context_size)
    assert len(demos.action) == len(rec) == 150
    assert demos.obs.shape == demos.next_obs.shape == (150, env.obs_size)
    assert set(np.unique(demos.action)) <= set(range(len(DISCRETE_ACTIONS)))
    assert demos.terms[:, 0].sum() > 0  # it drove forwards
    # the next observation of one step is the observation of the step after, unless it crashed
    going = ~demos.terminated[:-1]
    assert going.any()
    assert np.array_equal(demos.next_obs[:-1][going], demos.obs[1:][going])


def test_demos_seed_the_replay_without_counting_as_experience():
    _, rec = record_drive()
    name = rec.save().stem
    trainer = Trainer(
        data_dir_run("run"), TrainSettings(**{**tiny_run().__dict__, "demos": (name,)})
    )
    assert trainer.agent.replay.size == 150
    assert trainer.transitions == 0 and trainer.agent.epsilon == 1.0
    resumed_settings = TrainSettings.load(data_dir_run("run") / "settings.json")
    assert resumed_settings.demos == (name,)


def test_bad_demos_are_refused():
    with pytest.raises(SettingsError, match="no demonstration"):
        load_demos(("missing",), 40, 10)
    env, rec = record_drive(steps=5, observation="hardware")
    name = rec.save().stem
    with pytest.raises(SettingsError, match="different observation"):
        load_demos((name,), env.obs_size + 3, env.context_size)


def data_dir_run(name):
    from sdc.paths import runs_dir

    return runs_dir() / name
