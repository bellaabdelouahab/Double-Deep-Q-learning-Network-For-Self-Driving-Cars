import time

import numpy as np
import pytest

from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, EnvSettings
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import Throttle, Trainer
from sdc.ui.scene import Scene
from sdc.ui.training import LocalTraining
from test_ddqn import tiny_run


def test_throttle_holds_real_time_multiples():
    slept = []
    t = Throttle(0.05)
    t.wait(0, slept.append)
    assert slept == []  # flat out never waits
    t.wait(1, slept.append)
    assert slept[-1] == pytest.approx(0.05, abs=0.01)
    t.wait(4, slept.append)  # a new speed restarts the count
    assert slept[-1] == pytest.approx(0.0125, abs=0.005)
    t.start -= 10  # pretend the loop stalled for 10 s
    n = len(slept)
    t.wait(4, slept.append)
    assert len(slept) == n  # no sleep, and no burst to catch up afterwards either
    t.wait(4, slept.append)
    assert slept[-1] == pytest.approx(0.0125, abs=0.005)


def test_trainer_reports_what_the_ui_needs(tmp_path):
    got: dict[str, list] = {}
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=900))
    trainer.run(report=lambda kind, data: got.setdefault(kind, []).append(data), pace=lambda: 0)
    assert list(got)[:2] == ["start", "track"]
    assert {"frame", "log", "eval", "done"} <= set(got)
    frame = got["frame"][-1]
    assert frame["x"].shape == frame["laps"].shape == (4,)
    assert frame["scan"].shape == (4, len(got["start"][0]["angles"]))
    assert got["log"][-1]["episodes"] == trainer.episodes > 0
    assert got["eval"][-1]["best"] == trainer.best
    assert got["done"][0]["transitions"] == trainer.transitions


def test_scene_beams_start_on_the_car_and_reach_the_scan():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=3), seed=0)
    env.reset()
    scene = Scene.from_env(env, np.zeros(3))
    origin, ends = scene.beams(1)
    assert np.hypot(origin[0] - scene.x[1], origin[1] - scene.y[1]) == pytest.approx(
        abs(env.lidar.mount[0])
    )
    assert np.linalg.norm(ends - origin, axis=1) == pytest.approx(env.scan[1])
    scene.update(
        {k: np.zeros(5) for k in ("x", "y", "yaw", "vx", "laps")} | {"scan": np.ones((5, 32))}
    )
    assert scene.n == 5


def test_local_training_runs_in_its_own_process(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=600), speed=0)
    kinds: list[str] = []
    deadline = time.monotonic() + 240  # a fresh interpreter has to import TensorFlow
    while training.alive and time.monotonic() < deadline:
        kinds += [kind for kind, _ in training.poll()]
        time.sleep(0.1)
    kinds += [kind for kind, _ in training.poll()]
    assert "error" not in kinds
    assert kinds[0] == "start" and kinds[-1] == "done" and "frame" in kinds
    assert (tmp_path / "run" / "checkpoint" / "trainer.json").exists()


def test_local_training_stops_and_saves_when_asked(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=10**6), speed=1)
    deadline = time.monotonic() + 240
    started = False
    while not started and time.monotonic() < deadline:
        started = any(kind == "frame" for kind, _ in training.poll())
        time.sleep(0.1)
    assert started
    training.stop(wait=60)
    assert not training.alive
    assert (tmp_path / "run" / "checkpoint" / "trainer.json").exists()


def test_a_failed_checkpoint_leaves_the_last_good_one(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    trainer = Trainer(folder, tiny_run(transitions=400))
    trainer.run()
    saved = trainer.transitions

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(trainer.agent, "save_state", out_of_memory)
    trainer.agent.transitions += 1000
    with pytest.raises(MemoryError):
        trainer.checkpoint()
    assert Trainer(folder).transitions == saved

    # killed between the two renames: only checkpoint.old is left
    (folder / "checkpoint").rename(folder / "checkpoint.old")
    assert Trainer(folder).transitions == saved


def test_stop_interrupts_an_evaluation(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=10**6))
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3  # turns true a few steps into the evaluation

    assert trainer._evaluate(stop) is None
    assert not (tmp_path / "run" / "eval.csv").exists()


def test_kill_stops_a_run_at_once(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=10**6), speed=0)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and not any(k == "frame" for k, _ in training.poll()):
        time.sleep(0.1)
    start = time.monotonic()
    training.kill()
    assert not training.alive and time.monotonic() - start < 10
