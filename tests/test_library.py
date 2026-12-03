import json
import zipfile

import numpy as np
import pytest

from sdc.__main__ import main
from sdc.agents.ddqn import DDQNSettings
from sdc.settings import SettingsError
from sdc.sim.env import EnvSettings
from sdc.training.library import import_run, list_runs, load_episodes, read_run
from sdc.training.trainer import Trainer, TrainSettings
from sdc.ui.playback import PAUSE_AT_END, Playback


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    settings = TrainSettings(
        transitions=800,
        train_tracks=1,
        eval_tracks=2,
        eval_cars=2,
        eval_every=400,
        checkpoint_every=800,
        log_every=400,
        env=EnvSettings(cars=4, episode_seconds=3.0),
        agent=DDQNSettings(learning_starts=200, batch_size=32, replay_size=2000, hidden=(16,)),
    )
    Trainer(root / "tiny", settings).run()
    return root


def test_every_evaluation_is_recorded(run):
    info = read_run(run / "tiny")
    assert info.recorded() == [400, 800]
    assert [int(row["transitions"]) for row in info.evals] == [400, 800]
    episodes = load_episodes(info.episodes_at(800))
    assert len(episodes) == 2
    laps = []
    for ep in episodes:
        assert ep.cars == 2 and ep.steps["x"].shape == (ep.length, 2)
        assert ep.steps["controls"].shape == (ep.length, 2, 3)
        assert ep.active[0].all() and ep.active[-1].any()  # until the last car is done
        assert all(end in ("crash", "spin", "stall", "time") for end in ep.ends)
        laps += list(ep.laps)
    assert np.mean(laps) == pytest.approx(info.evals[-1]["laps"], abs=1e-3)


def test_finished_cars_stay_where_they_stopped(run):
    ep = load_episodes(read_run(run / "tiny").episodes_at(400))[0]
    for car in range(ep.cars):
        stopped = np.flatnonzero(~ep.active[:, car])
        if len(stopped):
            x = ep.steps["x"][stopped[0] - 1 :, car]
            assert (x == x[0]).all()


def test_runs_are_listed_with_their_settings(run):
    (run / "not-a-run").mkdir()
    [info] = list_runs(run)
    assert info.name == "tiny" and info.algorithm == "ddqn" and not info.drift
    assert info.weights["progress"] == 1.0 and info.goal == 800
    assert "ddqn, drift off, 800 of 800" in info.summary()


def test_playback_loops_through_a_track(run):
    pb = Playback(read_run(run / "tiny"), 800)
    length = pb.current.length
    first = pb.scene()
    assert first.n == 2 and first.scan.shape == (2, 0)
    pb.advance(length + PAUSE_AT_END)
    assert pb.t == 0 and pb.scene().x == pytest.approx(first.x)
    pb.next_track()
    assert pb.track == 1 and "track 2/2" in pb.caption(0)


def test_import_a_folder_and_a_zip(run, tmp_path):
    lib = tmp_path / "lib"
    info = import_run(run / "tiny", lib)
    assert info.folder == lib / "tiny" and info.recorded() == [400, 800]
    with pytest.raises(SettingsError, match="already"):
        import_run(run / "tiny", lib)

    archive = tmp_path / "kaggle.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for path in (run / "tiny").rglob("*"):
            if path.is_file():
                z.write(path, "output/tiny/" + path.relative_to(run / "tiny").as_posix())
        z.writestr("output/tiny/../../escape.txt", "no")
    info = import_run(archive, lib, name="from-kaggle")
    assert info.name == "from-kaggle" and len(info.evals) == 2
    assert not (tmp_path / "escape.txt").exists() and not (lib / "escape.txt").exists()

    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("readme.txt", "nothing here")
    with pytest.raises(SettingsError, match="no run"):
        import_run(empty, lib)
    assert sorted(p.name for p in lib.iterdir()) == ["from-kaggle", "tiny"]


def test_broken_settings_never_land_in_the_library(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "settings.json").write_text("{not json")
    with pytest.raises(SettingsError, match="readable"):
        import_run(bad, tmp_path / "lib")
    assert not any((tmp_path / "lib").iterdir())


def test_cli_lists_and_imports(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path))
    assert main(["runs"]) == 0
    assert "no runs" in capsys.readouterr().out
    assert main(["import", str(run / "tiny")]) == 0
    assert main(["runs"]) == 0
    assert "tiny" in capsys.readouterr().out
    assert main(["replay", "tiny", "--at", "123"]) == 1
    assert "400, 800" in capsys.readouterr().out
    saved = json.loads((tmp_path / "runs" / "tiny" / "settings.json").read_text())
    assert saved["keep_episodes"] is True


def test_evaluation_drives_can_outlast_training_episodes(tmp_path, monkeypatch):
    import sdc.training.trainer as trainer

    seen = []
    real = trainer.evaluate
    monkeypatch.setattr(
        trainer,
        "evaluate",
        lambda agent, car, tracks, env, *a: seen.append(env) or real(agent, car, tracks, env, *a),
    )
    settings = TrainSettings(
        transitions=400,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=1,
        eval_every=400,
        eval_seconds=4.0,
        keep_episodes=False,
        env=EnvSettings(cars=2, episode_seconds=2.0),
        agent=DDQNSettings(learning_starts=200, batch_size=32, replay_size=1000, hidden=(16,)),
    )
    Trainer(tmp_path / "long", settings).run()
    assert [env.episode_seconds for env in seen] == [4.0]
    with pytest.raises(SettingsError):
        TrainSettings(eval_seconds=0.0).validate()
