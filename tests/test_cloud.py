import hashlib
from pathlib import Path

import pytest

from sdc.agents.sac import SACSettings
from sdc.cloud import worker
from sdc.sim.env import EnvSettings
from sdc.training.library import import_run
from sdc.training.trainer import TrainSettings


def test_the_worker_leaves_a_run_the_app_imports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = TrainSettings(
        algorithm="sac",
        transitions=400,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=1,
        eval_every=400,
        checkpoint_every=400,
        keep_episodes=False,
        env=EnvSettings(cars=2, episode_seconds=2.0),
        sac=SACSettings(learning_starts=100, batch_size=16, replay_size=1000, hidden=(8,)),
    )
    settings.save(tmp_path / "tiny.json")
    own = hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()
    worker.main(
        [
            "--commit",
            "x",
            "--settings",
            "tiny.json",
            "--run",
            "tiny",
            "--sha256",
            own,
            "--no-install",
        ]
    )
    archive = tmp_path / "sdc-cloud" / "tiny.zip"
    assert archive.exists()
    info = import_run(archive, tmp_path / "library")
    assert info.name == "tiny" and [int(r["transitions"]) for r in info.evals] == [400]


def test_a_changed_worker_refuses_to_run():
    with pytest.raises(SystemExit, match="refusing"):
        worker.check_self("0" * 64)
