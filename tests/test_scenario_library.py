"""Scenario libraries: files, the NumPy env driving a scenario, the pool mix and the CLI."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from sdc.__main__ import main
from sdc.settings import SettingsError
from sdc.sim.car import Car
from sdc.sim.env import NEVER, PULL, BatchedEnv, DisturbanceSettings, EnvSettings
from sdc.sim.scenarios import FAMILIES, Scenario, Start, catalog, library  # noqa: F401
from sdc.sim.surface import SurfaceSettings
from sdc.sim.track_gen import mix_weights
from sdc.training.scenarios import ScenarioSettings
from sdc.training.trainer import TrainSettings, training_pool


def hairpin(seed: int = 0, **changes) -> Scenario:
    sc = FAMILIES["gravel_hairpin"].build(np.random.default_rng(seed))
    return replace(sc, **changes)


TURNED = Start(s=(0.3, 0.3), direction=1, heading=(math.pi, math.pi), lateral=(0.4, 0.4),
               speed=(2.0, 2.0), yaw_rate=(0.5, 0.5))  # fmt: skip


def test_round_trip(tmp_path) -> None:
    sc = hairpin(
        start=TURNED,
        disturbances={"pull": 1.0, "pull_size": (0.1, 0.2)},
        stall_seconds=6.0,
    )
    library.save(sc, tmp_path / "a.scenario.json")
    back = library.load(tmp_path / "a.scenario.json")
    assert back == sc
    assert back.skills == ("drift", "brake", "grip") and back.note
    assert back.track.resolution == 0.1


def test_start_is_applied() -> None:
    sc = hairpin(start=TURNED)
    track = library.track(sc)
    env = BatchedEnv(Car.builtin(), track, EnvSettings(cars=4), seed=0)
    env.reset()
    s = 0.3 * track.length
    along = track.pose_at(s, 1).yaw
    yaw_off = np.mod(env.state.yaw - along + math.pi, 2 * math.pi) - math.pi
    assert np.abs(np.abs(yaw_off) - math.pi) == pytest.approx(0.0, abs=1e-6)  # backwards
    assert env.state.vx == pytest.approx(2.0) and env.state.yaw_rate == pytest.approx(0.5)
    assert env.s == pytest.approx(s, abs=0.05)
    half = track.width[np.searchsorted(track._s, s) - 1] / 2
    assert env.lateral == pytest.approx(0.4 * half, abs=0.02)  # left of the way it runs
    obs = env.step(np.zeros((4, 3))).obs
    assert np.abs(obs[:, -2]) == pytest.approx(1.0, abs=0.05)  # heading error: facing back


def test_either_direction_and_ranges() -> None:
    sc = hairpin(start=Start(s=(0.1, 0.2), speed=(0.0, 3.0)))
    env = BatchedEnv(Car.builtin(), library.track(sc), EnvSettings(cars=64), seed=0)
    env.reset()
    assert set(env.direction) == {-1.0, 1.0}
    frac = env.s / env.track.length
    assert (frac > 0.09).all() and (frac < 0.21).all()
    assert (env.state.vx >= 0).all() and (env.state.vx <= 3).all() and np.ptp(env.state.vx) > 1


def test_patches_faults_and_stall_follow_the_scenario() -> None:
    sc = hairpin(disturbances={"pull": 1.0, "start": (0.0, 0.0)}, stall_seconds=7.0)
    s = EnvSettings(cars=4, drift=True, surface=SurfaceSettings(patches_per_10m=0.5))
    env = BatchedEnv(Car.builtin("drifter"), library.track(sc), s, seed=0)
    env.reset()
    assert env.patches[0] == pytest.approx(sc.patches[0])
    assert len(env.patches) > len(sc.patches)  # and the settings' own
    assert env.disturbances.pull == 1.0 and env.stall_seconds == 7.0
    assert (env.disturb_at[:, PULL] == 1).all()
    assert (env.pull != 0).all()
    plain = replace(sc, disturbances={}, stall_seconds=None)
    env.reset(track=library.track(plain))
    assert env.disturbances == DisturbanceSettings() and env.stall_seconds == 3.0
    assert (env.disturb_at == NEVER).all()


def test_bad_scenarios_are_refused() -> None:
    with pytest.raises(SettingsError):
        library.check(hairpin(disturbances={"pull": 2.0}))
    with pytest.raises(SettingsError):
        library.check(hairpin(disturbances={"no_such": 1.0}))


def test_build_split_and_pool(tmp_path) -> None:
    rows, failed = library.build(3, 5, tmp_path, ["gravel_hairpin"])
    assert not failed and len(rows) == 3
    index = json.loads((tmp_path / "index.json").read_text())
    assert [r["family"] for r in index] == ["gravel_hairpin"] * 3 and index[0]["length"] > 10
    ids = {r["id"] for r in index}
    assert len(ids) == 3
    train, held = library.split(tmp_path, 10, 1, seed=0)
    assert len(train) == 2 and len(held) == 1
    assert held[0].track.id not in {sc.track.id for sc in train}
    assert mix_weights(2, 3, 0.7) == pytest.approx([0.15, 0.15, 0.7 / 3, 0.7 / 3, 0.7 / 3])
    s = TrainSettings(
        train_tracks=2,
        scenarios=ScenarioSettings(library=str(tmp_path), count=2, share=0.7),
    )
    pool, held_tracks = training_pool(s, [])
    assert len(pool) == 4 and pool.weights is not None and pool.weights.sum() == pytest.approx(1)
    rng = np.random.default_rng(0)
    picks = [pool.sample(rng).scenario is not None for _ in range(400)]
    assert 0.6 < np.mean(picks) < 0.8
    assert len(held_tracks) == 1 and held_tracks[0].scenario is not None
    only = TrainSettings(train_tracks=0, scenarios=ScenarioSettings(library=str(tmp_path)))
    assert all(t.scenario is not None for t in training_pool(only, [])[0].tracks)


def test_cli(tmp_path, capsys) -> None:
    out = tmp_path / "lib"
    assert main(["scenarios", "build", "--per-family", "2", "--out", str(out),
                 "--family", "gravel_hairpin"]) == 0  # fmt: skip
    assert len(list(out.glob("*.scenario.json"))) == 2
    assert main(["scenarios", "list", str(out)]) == 0
    assert "gravel_hairpin" in capsys.readouterr().out
    png = tmp_path / "g.png"
    assert main(["scenarios", "gallery", str(out), "--out", str(png)]) == 0
    from PIL import Image

    assert Image.open(png).size[0] > 200
