"""Learnability sampling and archived starts (training/explore.py, jax/training/archive.py)."""

import json
import math

import numpy as np
import pytest

from sdc.settings import SettingsError
from sdc.training.explore import ExploreSettings, learnability_weights
from sdc.training.trainer import TrainSettings

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.jax.sim import JaxEnv  # noqa: E402
from sdc.jax.training import archive  # noqa: E402
from sdc.sim.car import Car  # noqa: E402
from sdc.sim.env import NEVER, EnvSettings  # noqa: E402
from sdc.sim.track_gen import TrackPool  # noqa: E402

# every field but the LiDAR scan, which a start rescans
RESTORED = ("x", "y", "yaw", "vx", "vy", "yaw_rate", "steer", "drive", "slip_f", "slip_r",
            "wheel", "track", "segment", "s", "lateral", "direction", "travelled", "best",
            "stall_time", "steps", "controls", "disturb_at", "pull", "brake_kept", "gain",
            "hidden")  # fmt: skip


def test_weights_follow_learnability() -> None:
    base = np.array([0.1, 0.2, 0.35, 0.35])  # two generated tracks, then two scenarios
    scenario = np.array([False, False, True, True])
    p = np.array([0.9, 0.0, 0.5, 1.0])
    w = learnability_weights(base, scenario, p, 0.02)
    assert w[:2] == pytest.approx([0.1, 0.2])  # generated tracks keep their share
    assert w[2:] == pytest.approx(0.7 * np.array([0.27, 0.02]) / 0.29)
    assert w.sum() == pytest.approx(1.0)


def test_success_is_a_moving_average_per_track() -> None:
    p = jnp.array([0.5, 0.5, 0.5])
    ended = jnp.array([True, True, True, False])
    won = jnp.array([True, False, True, True])
    out = np.asarray(archive.ema(p, jnp.array([0, 0, 2, 1]), ended, won, 0.2))
    assert out[0] == pytest.approx(0.64 * 0.5 + 0.36 * 0.5)  # two episodes, one won
    assert out[1] == pytest.approx(0.5)  # nothing ended there
    assert out[2] == pytest.approx(0.8 * 0.5 + 0.2)


def test_settings_default_off_and_old_files_load() -> None:
    assert not ExploreSettings().active
    with open("experiments/jax/scenarios_generalist.json") as f:
        old = TrainSettings.from_dict(json.load(f))
    assert old.explore == ExploreSettings()
    with open("experiments/jax/phase1.json") as f:
        on = TrainSettings.from_dict(json.load(f))
    with open("experiments/jax/phase1_control.json") as f:
        control = TrainSettings.from_dict(json.load(f))
    assert on.explore.learnability and on.explore.archive_share == 0.2
    assert not control.explore.active
    assert on.replace(explore=control.explore) == control
    assert on.transitions == 5_000_000 and on.eval_every == 1_000_000
    with pytest.raises(SettingsError, match="JAX"):
        TrainSettings(explore=ExploreSettings(archive_share=0.2))


def env_and_cars(n: int = 8) -> tuple[JaxEnv, object]:
    tracks = TrackPool(2, seed=3).tracks
    env = JaxEnv(Car.builtin(), tracks, EnvSettings(), n, weights=[0.3, 0.7])
    cars, _ = env.reset(jax.random.key(0))
    return env, cars


def test_cells_bin_heading_against_the_way_to_go() -> None:
    env, cars = env_and_cars()
    s = ExploreSettings(s_bins=4, heading_bins=8)
    tr = env.tracks
    ahead = tr.heading[cars.track, cars.segment] + jnp.where(cars.direction < 0, math.pi, 0.0)
    forwards = archive.cells(s, tr, cars._replace(yaw=ahead + 0.1))
    backwards = archive.cells(s, tr, cars._replace(yaw=ahead + math.pi - 0.1))
    stretch = np.floor(np.asarray(cars.s / tr.length[cars.track]) * 4)
    want = (np.asarray(cars.track) * 4 + stretch) * 8 * 4
    assert np.asarray(forwards) == pytest.approx(want)  # bin 0, forwards, not sliding
    assert np.asarray(backwards) == pytest.approx(want + 4 * 4)  # bin 4 of 8
    reversing = archive.cells(s, tr, cars._replace(yaw=ahead, vx=-jnp.ones(8)))
    assert np.asarray(reversing) == pytest.approx(want + 2)


def test_archived_starts_restore_the_stored_state() -> None:
    env, cars = env_and_cars()
    s = ExploreSettings(archive_share=1.0, archive_size=4, inserts_per_step=8)
    step = jax.jit(env.step)
    a_key = jax.random.key(1)
    for _ in range(5):  # drive a little, so the cars are moving and some way in
        a_key, k1 = jax.random.split(a_key)
        actions = jnp.tile(jnp.array([0.1, 0.8, 0.0]), (8, 1))
        cars, _ = step(cars, actions, k1)
    cars = cars._replace(disturb_at=cars.disturb_at.at[:, 0].set(9))  # a pull due at step 9
    a = archive.empty(s, cars, 2)
    cell = archive.cells(s, env.tracks, cars)
    a = archive.keep(s, a, cars, cell, jnp.ones(8, bool))
    filled = np.asarray(a.cell) >= 0
    assert filled.all() and len(set(np.asarray(a.cell))) == 4
    assert int(np.asarray(a.visits).sum()) == 8
    for slot, c in enumerate(np.asarray(a.cell)):
        assert int(a.slot[c]) == slot
    # stored as a fresh episode starting there, the pull as many steps away as it was
    car = int(np.flatnonzero(np.asarray(cell) == np.asarray(a.cell)[0])[0])
    assert float(a.cars.x[0]) == float(cars.x[car]) and int(a.cars.steps[0]) == 0
    assert int(a.cars.disturb_at[0, 0]) == 9 - int(cars.steps[car])
    assert int(a.cars.disturb_at[0, 1]) == NEVER

    states, use, slot = archive.draw(s, a, jax.random.key(2))
    assert np.asarray(use).all()
    ending = cars._replace(steps=jnp.full(8, env.settings.max_steps - 1, jnp.int32))
    zero = jnp.zeros((8, 3))
    restarted, out = step(ending, zero, jax.random.key(3), None, (states, use))
    assert np.asarray(out.terminated | out.truncated).all()
    for name in RESTORED:
        got, want = np.asarray(getattr(restarted, name)), np.asarray(getattr(states, name))
        assert np.array_equal(got, want), name
    # cells archived already aren't added again
    again = archive.keep(s, a, cars, cell, jnp.ones(8, bool))
    assert np.array_equal(np.asarray(again.cell), np.asarray(a.cell))


def test_defaults_change_nothing() -> None:
    env, cars = env_and_cars()
    actions = jnp.tile(jnp.array([0.3, 1.0, 0.0]), (8, 1))
    ending = cars._replace(steps=jnp.full(8, env.settings.max_steps - 1, jnp.int32))
    plain = env.step(ending, actions, jax.random.key(4))
    never = (cars, jnp.zeros(8, bool))
    explicit = env.step(ending, actions, jax.random.key(4), env.logits, never)
    for x, y in zip(jax.tree.leaves(plain), jax.tree.leaves(explicit), strict=True):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_trains_with_both_on_and_resumes(tmp_path) -> None:
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.sim.scenarios import library
    from sdc.training.scenarios import ScenarioSettings
    from test_jax import small_jax_run

    folder = tmp_path / "lib"
    library.build(3, 0, folder, ["gravel_hairpin", "spin_on_straight"])
    scenarios = ScenarioSettings(library=str(folder), count=4, share=0.7, eval_per_family=1)
    s = small_jax_run(
        eval_every=1_500,
        checkpoint_every=1_500,
        log_every=1_000,
        eval_seconds=2.0,
        keep_episodes=False,
        scenarios=scenarios,
        explore=ExploreSettings(
            learnability=True, reweight_every=20, archive_share=0.5, archive_size=32
        ),
    )
    trainer = JaxTrainer(tmp_path / "run", s)
    start = np.exp(np.asarray(trainer.carry["logits"]))
    assert start == pytest.approx(trainer.pool_weights)
    trainer.run()
    run = tmp_path / "run"
    rows = (run / "train.csv").read_text().splitlines()
    assert rows[0].endswith(",alpha,success,archive,cells")
    last = dict(zip(rows[0].split(","), rows[-1].split(","), strict=True))
    assert 0 < int(last["archive"]) <= 32 and int(last["cells"]) >= int(last["archive"])
    assert (run / "best_scenarios.keras").exists() and (run / "best.keras").exists()
    assert trainer.best_scenarios > -np.inf
    weights = np.exp(np.asarray(trainer.carry["logits"]))
    sc = trainer.scenario
    assert weights[~sc] == pytest.approx(trainer.pool_weights[~sc], rel=1e-5)
    assert weights[sc].sum() == pytest.approx(0.7, rel=1e-5)
    origin = np.asarray(trainer.carry["archive"].origin)
    again = JaxTrainer(run)
    assert again.transitions >= 3_000 and again.best_scenarios == trainer.best_scenarios
    assert np.array_equal(np.asarray(again.carry["archive"].origin), origin)
    assert np.asarray(again.carry["success"]) == pytest.approx(np.asarray(trainer.carry["success"]))
    again.carry, _ = again._call(again.carry)  # and drives on


def test_defaults_add_nothing_to_the_run(tmp_path) -> None:
    from sdc.jax.training.trainer import JaxTrainer
    from test_jax import small_jax_run

    trainer = JaxTrainer(tmp_path / "run", small_jax_run(log_every=64))
    assert sorted(trainer.carry) == ["cars", "key", "next", "obs", "replay", "ret", "sac", "size"]
    # settings that only matter when explore is on change nothing
    other = small_jax_run(log_every=64, explore=ExploreSettings(s_bins=3, success_laps=2.0))
    twin = JaxTrainer(tmp_path / "twin", other)
    for t in (trainer, twin):
        t.carry, _ = t._call(t.carry)
    same = [k for k in trainer.carry if k != "key"]
    for x, y in zip(*(jax.tree.leaves([t.carry[k] for k in same]) for t in (trainer, twin)),
                    strict=True):  # fmt: skip
        assert np.array_equal(np.asarray(x), np.asarray(y))
    trainer.settings = trainer.settings.replace(transitions=128)
    trainer.run()
    header = (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    assert header.endswith(",entropy,alpha")


def test_evolve_replaces_mastered_scenarios_with_harder_children(tmp_path) -> None:
    from sdc.sim.scenarios import library
    from sdc.training import evolve

    library.build(2, 0, tmp_path, ["gravel_hairpin", "spin_on_straight"])
    tracks = library.load_tracks(tmp_path)
    n = len(tracks)
    scenario = np.ones(n, bool)
    p = np.linspace(0.05, 0.95, n)
    before = list(tracks)
    rng = np.random.default_rng(0)
    replaced = evolve.evolve(tracks, scenario, p, 0.85, 0.5, rng, "g1")
    assert replaced and all(p[j] > 0.85 for j in replaced)
    for j in range(n):
        if j not in replaced:
            assert tracks[j] is before[j]
            continue
        child = tracks[j].scenario
        assert child is not None and "+g1" in tracks[j].spec.id
        # harder than some frontier parent: slicker, a patch more, or a faster start
        (source,) = [t for t in before if t.spec.id == tracks[j].spec.id.split("+")[0]]
        parent = source.scenario
        assert parent is not None
        slicker = len(child.patches) > len(parent.patches) or (
            bool(parent.patches)
            and min(g for *_, g in child.patches) < min(g for *_, g in parent.patches)
        )
        assert slicker or child.start.speed[1] > parent.start.speed[1]
        assert tracks[j].sdf is source.sdf  # the same road, not rebuilt
    with pytest.raises(SettingsError):
        ExploreSettings(evolve_every=10)  # needs learnability
