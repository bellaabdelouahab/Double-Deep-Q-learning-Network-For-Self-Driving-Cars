import numpy as np
import pytest

from sdc.paths import tracks_dir
from sdc.settings import SettingsError
from sdc.training.trainer import Trainer
from sdc.ui.editor import Stroke
from test_ddqn import tiny_run


def drawn_loop(name):
    s = Stroke(width=2.0)
    for t in np.linspace(0, 2 * np.pi * 0.95, 300):
        s.add(12 * np.cos(t), 8 * np.sin(t))
    assert s.close()
    spec = s.to_spec(name)
    tracks_dir().mkdir(parents=True, exist_ok=True)
    spec.save(tracks_dir() / f"{name}.track.json")
    return spec


def test_training_can_use_only_your_tracks(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    spec = drawn_loop("my-oval")
    settings = tiny_run(transitions=400).replace(train_tracks=0, track_files=("my-oval",))
    trainer = Trainer(tmp_path / "run", settings)
    assert [t.spec.id for t in trainer.pool.tracks] == ["my-oval"]
    trainer.run()
    assert trainer.env.track.spec.centerline == spec.centerline


def test_your_tracks_join_the_generated_ones(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    drawn_loop("my-oval")
    settings = tiny_run().replace(train_tracks=2, track_files=("my-oval",))
    trainer = Trainer(tmp_path / "run", settings)
    assert [t.spec.id for t in trainer.pool.tracks][-1] == "my-oval"
    assert len(trainer.pool.tracks) == 3


def test_no_tracks_at_all_is_refused():
    with pytest.raises(SettingsError):
        tiny_run().replace(train_tracks=0)
