"""The JAX simulator against the NumPy reference, and a JAX run from start to best.keras."""

import json
import math

import numpy as np
import pytest

from sdc.sim import rewards

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.jax.agents.sac import SAC, keras_weights  # noqa: E402
from sdc.jax.sim import Cars, JaxEnv  # noqa: E402
from sdc.sim.car import Car  # noqa: E402
from sdc.sim.env import (  # noqa: E402
    BRAKE_FAILURE,
    HIDDEN,
    NEVER,
    PULL,
    SENSITIVITY,
    BatchedEnv,
    DisturbanceSettings,
    EnvSettings,
    onset_steps,
)
from sdc.sim.lidar import LidarSettings  # noqa: E402
from sdc.sim.surface import SurfaceSettings  # noqa: E402
from sdc.sim.track_gen import TrackPool  # noqa: E402

STATE = ("x", "y", "yaw", "vx", "vy", "yaw_rate", "steer", "drive", "slip_f", "slip_r", "wheel")


def as_cars(ref: BatchedEnv) -> Cars:
    st = ref.state
    return Cars(
        *(jnp.asarray(getattr(st, f), jnp.float32) for f in STATE),
        track=jnp.zeros(ref.n, jnp.int32),
        segment=jnp.asarray(ref.segment, jnp.int32),
        s=jnp.asarray(ref.s, jnp.float32),
        lateral=jnp.asarray(ref.lateral, jnp.float32),
        direction=jnp.asarray(ref.direction, jnp.float32),
        travelled=jnp.asarray(ref.travelled, jnp.float32),
        best=jnp.asarray(ref.best, jnp.float32),
        stall_time=jnp.asarray(ref.stall_time, jnp.float32),
        steps=jnp.asarray(ref.steps, jnp.int32),
        scan=jnp.asarray(ref.scan, jnp.float32),
        controls=jnp.asarray(ref.last_controls, jnp.float32),
        disturb_at=jnp.asarray(ref.disturb_at, jnp.int32),
        pull=jnp.asarray(ref.pull, jnp.float32),
        brake_kept=jnp.asarray(ref.brake_kept, jnp.float32),
        gain=jnp.asarray(ref.gain, jnp.float32),
        hidden=jnp.asarray(ref.hidden),
        history=jnp.asarray(ref.history),
        seen=jnp.asarray(ref.seen),
        crowd=jnp.ones(ref.n),
        discs=jnp.asarray(np.broadcast_to(ref.discs, (ref.n, *ref.discs.shape)), jnp.float32),
        disc_v=jnp.asarray(
            np.broadcast_to(ref.disc_velocity, (ref.n, *ref.disc_velocity.shape)), jnp.float32
        ),
        disc_pause=jnp.asarray(
            np.broadcast_to(ref.disc_pause, (ref.n, *ref.disc_pause.shape)), jnp.float32
        ),
        # the NumPy env's gates run on its clock, the JAX env's on each car's own
        gate_phase=jnp.asarray(
            np.mod(ref.gate_phase + (ref.agent_steps - ref.steps[:, None]) / ref.gates.period, 1.0),
            jnp.float32,
        ),
    )


DISTURBED = DisturbanceSettings(
    start=(0.0, 0.05), pull=0.5, brake_failure=0.5, sensitivity=0.5, hidden=0.5
)


def fix_disturbances(ref: BatchedEnv) -> None:
    """A fixed draw: two cars with each kind, from steps 0 to 21; later episodes draw their own."""
    ref.disturb_at[:] = NEVER
    for i, kind in enumerate((PULL, BRAKE_FAILURE, SENSITIVITY, HIDDEN)):
        ref.disturb_at[2 * i : 2 * i + 2, kind] = [0, 7 * i]
    ref.pull[:] = [0.3, -0.2] * 4
    ref.brake_kept[:] = 0.3
    ref.gain[:] = [[0.6, 1.4], [1.5, 0.7]] * 4
    beams = ref.settings.lidar.beams
    ref.hidden[:] = False
    ref.hidden[6, beams : beams + 3] = True
    ref.hidden[7, ::3] = True


@pytest.mark.parametrize(
    "drift, disturbed", [(False, False), (True, False), (False, True), (True, True)]
)
def test_steps_like_the_numpy_env(drift: bool, disturbed: bool) -> None:
    s = EnvSettings(
        cars=8,
        drift=drift,
        lidar=LidarSettings(noise=0.0),
        surface=SurfaceSettings(patches_per_10m=0.5 if drift else 0.0),
        disturbances=DISTURBED if disturbed else DisturbanceSettings(),
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter" if drift else "red")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    if disturbed:
        fix_disturbances(ref)
    env = JaxEnv(car, [track], s, 8)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    ended = 0
    for k in range(150):  # one step at a time from the reference's state
        a = np.column_stack(
            [rng.uniform(-1, 1, 8), rng.uniform(-0.3, 1, 8), (rng.random(8) < 0.1) * 1.0]
        )
        cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        assert (np.asarray(out.end) == r.end).all()
        live = ~(r.terminated | r.truncated)
        ended += int((~live).sum())
        for name in ("x", "y", "vx", "vy", "yaw_rate"):
            got = np.asarray(getattr(cars, name))[live]
            assert got == pytest.approx(getattr(ref.state, name)[live], abs=2e-3), name
        obs = np.array(out.obs)
        # on a segment boundary float32 can pick the neighbour, whose heading differs a little
        boundary = np.asarray(cars.segment) != ref.segment
        obs[boundary, -2] = r.obs[boundary, -2]
        assert obs[live] == pytest.approx(r.obs[live], abs=2e-3)
        assert np.asarray(out.terms) == pytest.approx(r.terms, abs=2e-3)
    assert ended > 0  # the comparison covered crashes too


def test_draws_disturbances() -> None:
    track = TrackPool(2, seed=3).tracks[1]
    s = EnvSettings(disturbances=DISTURBED)
    cars, _ = JaxEnv(Car.builtin(), [track], s, 512).reset(jax.random.key(0))
    at = np.asarray(cars.disturb_at)
    lo, hi = onset_steps(s)
    due = at < NEVER
    assert 0.4 < due.mean() < 0.6 and (at[due] >= lo).all() and (at[due] <= hi).all()
    pull = np.abs(np.asarray(cars.pull))
    assert (pull >= 0.05 - 1e-6).all() and (pull <= 0.25 + 1e-6).all()
    gain = np.asarray(cars.gain)
    assert (gain >= 0.6 - 1e-6).all() and (gain <= 1.5 + 1e-6).all()
    assert not np.allclose(gain[:, 0], gain[:, 1])
    hidden = np.asarray(cars.hidden)
    share = hidden[:, :32].mean(axis=1)
    assert (share >= 0.09).all() and (share <= 0.51).all()
    assert 0.35 < hidden[:, 32].mean() < 0.65 and not hidden[:, 35:].any()
    quiet, _ = JaxEnv(Car.builtin(), [track], EnvSettings(), 4).reset(jax.random.key(0))
    assert (np.asarray(quiet.disturb_at) == NEVER).all()


def test_actor_exports_to_keras() -> None:
    from sdc.agents.sac import SAC as Player  # noqa: N811
    from sdc.agents.sac import SACSettings

    agent = SAC(50, SACSettings())
    st = agent.init(jax.random.key(0))
    player = Player(40, 10)
    player.actor.set_weights(keras_weights(st.actor))
    x = np.random.default_rng(0).standard_normal((5, 50)).astype(np.float32)
    keras = player.act(x[:, :40], x[:, 40:], deterministic=True)
    assert keras == pytest.approx(np.asarray(SAC.deterministic(st.actor, x)), abs=1e-5)


def test_trains_and_saves_a_policy(tmp_path) -> None:
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.training.trainer import TrainSettings

    with open("experiments/jax/drift_gpu.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    s = s.replace(
        transitions=3_000,
        train_tracks=2,
        eval_tracks=1,
        eval_cars=1,
        eval_every=1_500,
        checkpoint_every=1_500,
        log_every=1_000,
        eval_seconds=2.0,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=4_000, learning_starts=500),
    )
    JaxTrainer(tmp_path / "run", s).run()
    assert (tmp_path / "run" / "best.keras").exists()
    assert len((tmp_path / "run" / "eval.csv").read_text().splitlines()) == 3
    again = JaxTrainer(tmp_path / "run")  # resumes from the checkpoint
    assert again.transitions >= 3_000


def test_learning_rate_decays_to_final() -> None:
    from sdc.agents.sac import SACSettings

    s = SACSettings(learning_rate=1e-3, hidden=(8,))
    lr = SAC(4, s, final_learning_rate=1e-4, decay_updates=10).learning_rate
    assert callable(lr)
    assert float(lr(0)) == pytest.approx(1e-3)
    assert 1e-4 < float(lr(5)) < 1e-3
    assert float(lr(10)) == pytest.approx(1e-4) and float(lr(50)) == pytest.approx(1e-4)
    assert SAC(4, s).learning_rate == 1e-3


@pytest.mark.parametrize("drift", [False, True])
def test_contexts_match_the_numpy_env(drift: bool) -> None:
    from sdc.training.context import GeneralistSettings, sample_weights

    s = EnvSettings(cars=6, drift=drift)
    track = TrackPool(1, seed=3).tracks[0]
    car = Car.builtin("drifter" if drift else "red")
    ref = BatchedEnv(car, track, s, seed=1)
    weights = sample_weights(GeneralistSettings(), 0.99, np.random.default_rng(0), 6)
    ref.car_weights[:] = weights
    env = JaxEnv(car, [track], s, 6)
    got = np.asarray(env.contexts(jnp.asarray(weights, jnp.float32)))
    assert got == pytest.approx(ref.context, abs=1e-6)
    base = np.tile(s.rewards.vector(), (6, 1))
    assert np.asarray(env.contexts(jnp.asarray(base))) == pytest.approx(np.asarray(env.context))


def test_relabel_matches_the_numpy_one() -> None:
    from sdc.agents.base import relabel as numpy_relabel
    from sdc.jax.training import generalist
    from sdc.training.context import GeneralistSettings

    rng = np.random.default_rng(0)
    g = GeneralistSettings(jerk=(0.0, 1.0), g_force=(0.0, 1.0))
    driven = np.asarray(generalist.sample_weights(g, 0.99, jax.random.key(0), 8))
    factor = driven[:, 2] / (driven[:, 3] * 0.01)  # time = crash x (1 - gamma) x factor
    assert (driven >= 0).all() and ((factor >= 1 - 1e-5) & (factor <= 2 + 1e-5)).all()
    context = np.hstack(
        [rng.standard_normal((8, 5)), driven / np.abs(driven).sum(1, keepdims=True)]
    ).astype(np.float32)
    terms = rng.standard_normal((8, len(rewards.TERMS))).astype(np.float32)
    weights = np.array(generalist.sample_weights(g, 0.99, jax.random.key(1), 8))
    weights[::2] = np.nan  # these keep the weights they were driven with
    want_reward, want_context = numpy_relabel(context, terms, weights)
    reward, ctx = generalist.relabel(jnp.asarray(context), jnp.asarray(terms), jnp.asarray(weights))
    assert np.asarray(reward) == pytest.approx(want_reward, abs=1e-5)
    assert np.asarray(ctx) == pytest.approx(want_context, abs=1e-6)


def test_generalist_trains_advances_and_resumes(tmp_path) -> None:
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.training.context import GeneralistSettings
    from sdc.training.trainer import TrainSettings

    with open("experiments/jax/drift_gpu.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    s = s.replace(
        transitions=3_000,
        train_tracks=2,
        eval_tracks=1,
        eval_cars=1,
        eval_every=1_500,
        checkpoint_every=1_500,
        log_every=1_000,
        eval_seconds=2.0,
        keep_episodes=False,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=4_000, learning_starts=500),
        # any score advances; "drift mixed in" is skipped, the JAX env runs one physics model
        generalist=GeneralistSettings(enabled=True, advance_laps=-1.0),
    )
    trainer = JaxTrainer(tmp_path / "run", s)
    weights = np.asarray(trainer.carry["weights"])
    assert weights == pytest.approx(np.tile(s.env.rewards.vector(), (16, 1)))  # stage "fixed"
    trainer.run()
    assert trainer.curriculum is not None and trainer.curriculum.name == "weights sampled"
    weights = np.asarray(trainer.carry["weights"])
    assert np.ptp(weights[:, 0]) > 0  # cars that started over drew their own weights
    assert (tmp_path / "run" / "best.keras").exists()
    assert len((tmp_path / "run" / "eval.csv").read_text().splitlines()) == 3
    assert "stage" in (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    again = JaxTrainer(tmp_path / "run")
    assert again.transitions >= 3_000
    assert again.curriculum is not None and again.curriculum.name == "weights sampled"
    assert np.asarray(again.carry["weights"]) == pytest.approx(weights)


def small_jax_run(**kw):
    from sdc.training.trainer import TrainSettings

    with open("experiments/jax/drift_gpu.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    return s.replace(
        transitions=3_000,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=1,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=1_000, learning_starts=64, hidden=(16, 16)),
        **kw,
    )


def first_kernel(key: str) -> bool:
    return key.startswith("['sac']") and key.endswith("[0]['kernel']")


def test_old_checkpoints_resume_and_seed_new_runs(tmp_path, monkeypatch) -> None:
    """A checkpoint from before the comfort terms (2 fewer context columns) resumes with
    the same outputs, and new runs start from it or from a Keras run."""
    from sdc.agents.sac import SAC as Player  # noqa: N811
    from sdc.jax.agents.sac import mlp
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.paths import runs_dir

    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    s = small_jax_run()
    old = JaxTrainer(runs_dir() / "old", s)
    old.carry, _ = old._call(old.carry)  # learns, so the Adam moments aren't 0
    old.checkpoint()
    n_obs, ctx = old.env.obs_size, old.env.context_size
    cut = slice(n_obs + ctx - 2, n_obs + ctx)  # the new weight slots, before a critic's action

    # make it a checkpoint of the old code: no rows for the new context columns
    like = old._saved()
    like["key"] = jax.random.key_data(like["key"])
    paths = jax.tree_util.tree_flatten_with_path(like)[0]
    leaves = JaxTrainer._leaves(runs_dir() / "old" / "checkpoint")
    narrow = []
    for (path, _), leaf in zip(paths, leaves, strict=True):
        if first_kernel(jax.tree_util.keystr(path)):
            leaf = np.delete(leaf, np.arange(cut.start, cut.stop), axis=0)
        narrow.append(leaf)
    np.savez(runs_dir() / "old" / "checkpoint" / "state.npz", *narrow)
    narrow_sac = jax.tree.unflatten(jax.tree.structure(like), narrow)["sac"]

    resumed = JaxTrainer(runs_dir() / "old")
    st = resumed.carry["sac"]
    x_old = np.random.default_rng(0).normal(size=(6, n_obs + ctx - 2)).astype(np.float32)
    x_new = np.insert(x_old, [n_obs + ctx - 2] * 2, 0.0, axis=1)  # the env's new zeros
    a = np.random.default_rng(1).uniform(-1, 1, (6, 3)).astype(np.float32)
    assert np.asarray(mlp(st.actor, x_new)) == pytest.approx(
        np.asarray(mlp(narrow_sac.actor, x_old)), abs=1e-5
    )
    xa_old, xa_new = np.hstack([x_old, a]), np.hstack([x_new, a])
    before_nets = narrow_sac.critics + narrow_sac.targets
    for new, before in zip(st.critics + st.targets, before_nets, strict=True):
        assert np.asarray(mlp(new, xa_new)) == pytest.approx(
            np.asarray(mlp(before, xa_old)), abs=1e-5
        )
    for path, leaf in jax.tree_util.tree_flatten_with_path(st)[0]:
        if jax.tree_util.keystr(path).endswith("[0]['kernel']"):
            assert not np.asarray(leaf)[cut].any()  # moments too
    actor_out, log_alpha = np.asarray(mlp(st.actor, x_new)), float(st.log_alpha)
    resumed.carry, _ = resumed._call(resumed.carry)  # and it trains on (st's arrays are donated)

    # a new run from the old JAX run: its networks, fresh everything else
    comfort = small_jax_run(init_from="old", seed=1)
    warm = JaxTrainer(runs_dir() / "comfort", comfort)
    w = warm.carry["sac"]
    assert warm.transitions == 0 and int(w.actor_opt[1][0].count) == 0
    assert np.asarray(mlp(w.actor, x_new)) == pytest.approx(actor_out, abs=1e-6)
    assert float(w.log_alpha) == pytest.approx(log_alpha)

    # and from a Keras run saved with the old context
    racer = Player(n_obs, ctx - 2, s.sac.replace(replay_size=10, batch_size=1), seed=3)
    racer.save_state(runs_dir() / "keras" / "checkpoint")
    from_keras = JaxTrainer(runs_dir() / "k2", small_jax_run(init_from="keras"))
    k = from_keras.carry["sac"]
    want = racer.actor(x_old).numpy()
    assert np.asarray(mlp(k.actor, x_new)) == pytest.approx(want, abs=1e-5)
    want = racer.critics[1](xa_old).numpy()
    assert np.asarray(mlp(k.critics[1], xa_new)) == pytest.approx(want, abs=1e-5)


def scenario_track(**changes):
    from dataclasses import replace

    from sdc.sim.scenarios import FAMILIES, catalog, library  # noqa: F401

    sc = FAMILIES["gravel_hairpin"].build(np.random.default_rng(4))
    return library.track(replace(sc, **changes))


def test_steps_like_the_numpy_env_on_a_scenario() -> None:
    from sdc.sim.scenarios import Start

    start = Start(s=(0.0, 1.0), direction=0, heading=(-0.6, 0.6), lateral=(-0.5, 0.5),
                  speed=(1.0, 4.0), yaw_rate=(-1.0, 1.0))  # fmt: skip
    track = scenario_track(
        start=start, disturbances={"pull": 0.5, "sensitivity": 0.5}, stall_seconds=1.0
    )
    s = EnvSettings(cars=8, drift=True, lidar=LidarSettings(noise=0.0))
    car = Car.builtin("drifter")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    assert ref.disturbances.active and np.ptp(ref.state.vx) > 0
    env = JaxEnv(car, [track], s, 8)
    assert env.disturbed and env.scenarios
    assert float(env.tracks.stall[0]) == 1.0 and float(env.tracks.res[0]) == pytest.approx(0.1)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    ended = 0
    for k in range(150):
        a = np.column_stack(
            [rng.uniform(-1, 1, 8), rng.uniform(-0.3, 1, 8), (rng.random(8) < 0.1) * 1.0]
        )
        cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        assert (np.asarray(out.end) == r.end).all()
        live = ~(r.terminated | r.truncated)
        ended += int((~live).sum())
        for name in ("x", "y", "vx", "vy", "yaw_rate"):
            got = np.asarray(getattr(cars, name))[live]
            assert got == pytest.approx(getattr(ref.state, name)[live], abs=2e-3), name
        obs = np.array(out.obs)
        boundary = np.asarray(cars.segment) != ref.segment
        obs[boundary, -2] = r.obs[boundary, -2]
        assert obs[live] == pytest.approx(r.obs[live], abs=2e-3)
        assert np.asarray(out.terms) == pytest.approx(r.terms, abs=2e-3)
    assert ended > 0


def test_places_cars_as_the_scenario_says() -> None:
    from sdc.jax.sim.track import sdf_at
    from sdc.sim.scenarios import Start

    start = Start(s=(0.2, 0.3), direction=-1, heading=(math.pi, math.pi), lateral=(0.3, 0.3),
                  speed=(2.0, 3.0), yaw_rate=(0.5, 0.5))  # fmt: skip
    sc_track = scenario_track(start=start, disturbances={"hidden": 1.0})
    plain = TrackPool(2, seed=3).tracks[1]
    env = JaxEnv(Car.builtin(), [plain, sc_track], EnvSettings(), 512, weights=[0.3, 0.7])
    cars, obs = env.reset(jax.random.key(0))
    on = np.asarray(cars.track) == 1
    assert 0.6 < on.mean() < 0.8
    vx, yr = np.asarray(cars.vx), np.asarray(cars.yaw_rate)
    assert (vx[on] >= 2 - 1e-5).all() and (vx[on] <= 3 + 1e-5).all() and (vx[~on] == 0).all()
    assert yr[on] == pytest.approx(0.5) and (yr[~on] == 0).all()
    assert (np.asarray(cars.direction)[on] == -1).all()
    frac = np.asarray(cars.s)[on] / sc_track.length
    assert (frac > 0.19).all() and (frac < 0.31).all()
    # turned round from a car driving the wrong way: facing the track's own direction
    assert np.abs(np.asarray(obs)[on, -2]) == pytest.approx(1.0, abs=0.05)
    # the scenario's faults, on its track only
    due = np.asarray(cars.disturb_at)[:, 3] < NEVER
    assert due[on].all() and not due[~on].any()
    # each map at its own resolution
    for i, t in enumerate([plain, sc_track]):
        pts = t.centerline[::7] + np.random.default_rng(i).normal(0, 0.4, t.centerline[::7].shape)
        got = sdf_at(env.tracks, jnp.full(len(pts), i), jnp.asarray(pts[:, 0]),
                     jnp.asarray(pts[:, 1]))  # fmt: skip
        assert np.asarray(got) == pytest.approx(t.distance(pts), abs=1e-4)


def test_generalist_trains_on_scenarios_and_resumes(tmp_path) -> None:
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.sim.scenarios import library
    from sdc.training.context import GeneralistSettings
    from sdc.training.scenarios import ScenarioSettings

    folder = tmp_path / "lib"
    library.build(3, 0, folder, ["gravel_hairpin"])
    s = small_jax_run(
        eval_every=1_500,
        checkpoint_every=1_500,
        log_every=1_000,
        eval_seconds=2.0,
        keep_episodes=False,
        generalist=GeneralistSettings(enabled=True, advance_laps=-1.0),
        scenarios=ScenarioSettings(library=str(folder), count=3, share=0.7, eval_per_family=1),
    )
    trainer = JaxTrainer(tmp_path / "run", s)
    assert len(trainer.held_out) == 1 and trainer.env.scenarios
    assert int(trainer.env.tracks.length.shape[0]) == 3  # a generated track and 2 scenarios
    trainer.run()
    rows = (tmp_path / "run" / "scenarios.csv").read_text().splitlines()
    assert rows[0].startswith("transitions,group,name,scenarios,laps,progress,crash_rate")
    names = {r.split(",")[2] for r in rows[1:]}
    assert {"gravel_hairpin", "drift", "brake", "grip"} <= names
    assert len(rows) == 1 + 2 * 4  # two evaluations, a family and three skills each
    assert trainer.curriculum is not None and trainer.curriculum.name == "weights sampled"
    again = JaxTrainer(tmp_path / "run")
    assert again.transitions >= 3_000 and len(again.held_out) == 1


def test_sees_grip_ahead_and_remembers_like_the_numpy_env() -> None:
    s = EnvSettings(
        cars=8,
        drift=True,
        lidar=LidarSettings(noise=0.0),
        surface=SurfaceSettings(patches_per_10m=3.0, grip=(0.2, 0.5)),
        surface_ahead=(0.0, 1.0, 2.0),
        memory=3,
        memory_every=2,
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    beams = s.lidar.beams
    assert ref.obs_size == beams + 8 + 3 + 6 * 3
    env = JaxEnv(car, [track], s, 8)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    ended, slippery, felt = 0, 0, 0
    for k in range(150):
        a = np.column_stack(
            [rng.uniform(-1, 1, 8), rng.uniform(-0.3, 1, 8), (rng.random(8) < 0.1) * 1.0]
        )
        cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        live = ~(r.terminated | r.truncated)
        ended += int((~live).sum())
        obs = np.array(out.obs)
        boundary = np.asarray(cars.segment) != ref.segment
        obs[boundary, beams + 6] = r.obs[boundary, beams + 6]  # the heading error
        assert obs[live] == pytest.approx(r.obs[live], abs=2e-3)
        # restarted cars too: their memory starts empty in both
        assert np.asarray(cars.history) == pytest.approx(ref.history, abs=2e-3)
        slippery += int((r.obs[:, beams + 8 : beams + 11] > 0.05).any(axis=1).sum())
        felt += int((np.abs(r.obs[:, beams + 11 :]) > 0).any(axis=1).sum())
    assert ended > 0 and slippery > 0 and felt > 0


def test_memory_is_past_observations() -> None:
    s = EnvSettings(cars=2, lidar=LidarSettings(noise=0.0), memory=2, memory_every=2)
    track = TrackPool(1, seed=3).tracks[0]
    env = BatchedEnv(Car.builtin("red"), track, s, seed=1)
    seen = [env.reset(track=track)]
    for _ in range(5):
        seen.append(env.step(np.tile([0.0, 0.5, 0.0], (2, 1))).obs)
    b = s.lidar.beams
    now = seen[-1]
    assert now[:, b + 8 : b + 14] == pytest.approx(seen[-3][:, b : b + 6])  # 2 steps ago
    assert now[:, b + 14 : b + 20] == pytest.approx(seen[-5][:, b : b + 6])  # 4 steps ago


@pytest.mark.parametrize("n,wait,curb", [(8, 0.0, 0.0), (1, 0.8, 0.0), (8, 0.0, 1.5)])
def test_sees_and_hits_walking_people_like_the_numpy_env(n: int, wait: float, curb: float) -> None:
    """With `wait_distance` people wait for the car; the NumPy env's for any of its cars, the
    JAX env's for their own, so that is checked with one car. With `curb_seconds` they rest
    on the kerb between crossings, and (that case) the car is told where the nearest are and
    remembers what it saw."""
    from sdc.jax.sim.env import FAR
    from sdc.sim.obstacles import ObstacleSettings

    s = EnvSettings(
        cars=n,
        drift=True,
        lidar=LidarSettings(noise=0.0),
        obstacles=ObstacleSettings(
            per_10m=3.0,
            speed=(0.5, 1.0),
            crossing=True,
            every_seconds=1000.0,
            clear=1.0,
            wait_distance=wait,
            curb_seconds=curb,
            sense=3 if curb else 0,
        ),
        seen_memory=2 if curb else 0,
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    env = JaxEnv(car, [track], s, n)
    assert len(ref.discs) > 0 and env.k_obs >= len(ref.discs)
    step = jax.jit(env.step)

    def synced() -> Cars:
        c = as_cars(ref)
        pad = env.k_obs - len(ref.discs)
        discs = np.r_[ref.discs, np.tile([FAR, FAR, 0.0], (pad, 1))]
        v = np.r_[ref.disc_velocity, np.zeros((pad, 2))]
        rest = np.r_[ref.disc_pause, np.zeros(pad)]
        return c._replace(
            discs=jnp.asarray(np.broadcast_to(discs, (n, *discs.shape)), jnp.float32),
            disc_v=jnp.asarray(np.broadcast_to(v, (n, *v.shape)), jnp.float32),
            disc_pause=jnp.asarray(np.broadcast_to(rest, (n, *rest.shape)), jnp.float32),
        )

    rng = np.random.default_rng(0)
    beams = s.lidar.beams
    crashed = seen = dangerous = 0
    for k in range(150):
        a = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-0.3, 1, n), np.zeros(n)])
        cars, out = step(synced(), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        assert np.asarray(out.end) == pytest.approx(r.end)
        crashed += int((r.end == 1).sum())
        live = ~(r.terminated | r.truncated)
        # the people walk the same way in both (a car starting over gets new ones)
        m = len(ref.discs)
        for i in np.flatnonzero(live):
            assert np.asarray(cars.discs[i, :m]) == pytest.approx(ref.discs, abs=1e-4)
        obs = np.array(out.obs)
        boundary = np.asarray(cars.segment) != ref.segment
        obs[boundary, beams + 6] = r.obs[boundary, beams + 6]
        assert obs[live] == pytest.approx(r.obs[live], abs=2e-3)
        danger = np.asarray(out.terms)[:, rewards.DANGER]
        assert danger[live] == pytest.approx(r.terms[live, rewards.DANGER])
        dangerous += int((r.terms[:, rewards.DANGER] > 0).sum())
        if curb:  # someone in range, now and then
            seen += int((r.obs[:, -1] < 1).sum())
    assert crashed > 0 or wait > 0
    assert seen > 0 or not curb
    assert dangerous > 0


def test_gates_open_and_close_like_the_numpy_env() -> None:
    from sdc.sim.gates import GateSettings

    s = EnvSettings(
        cars=8,
        drift=True,
        lidar=LidarSettings(noise=0.0),
        gates=GateSettings(per_10m=0.6, period=(2.0, 4.0)),
        memory=1,
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    env = JaxEnv(car, [track], s, 8)
    assert len(ref.gates) > 0 and ref.obs_size == env.obs_size
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    beams = s.lidar.beams
    crashed, shut, near = 0, 0, 0
    for k in range(200):
        a = np.column_stack([rng.uniform(-0.3, 0.3, 8), rng.uniform(0.2, 1, 8), np.zeros(8)])
        cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        assert np.asarray(out.end) == pytest.approx(r.end)
        crashed += int((r.end == 1).sum())
        live = ~(r.terminated | r.truncated)
        obs = np.array(out.obs)
        boundary = np.asarray(cars.segment) != ref.segment
        obs[boundary, beams + 6] = r.obs[boundary, beams + 6]
        # beams grazing a post may stop a sphere-tracing step apart: 1 cm in 10 m
        assert obs[live, :beams] == pytest.approx(r.obs[live, :beams], abs=1e-2)
        assert obs[live, beams:] == pytest.approx(r.obs[live, beams:], abs=2e-3)
        sig = r.obs[:, beams + 8 : beams + 11]
        near += int((sig[:, 0] < 1).sum())
        shut += int((sig[:, 1] == 0).sum())
    assert crashed > 0 and near > 0 and shut > 0


def test_crowd_curriculum_sets_how_many_people() -> None:
    """With the crowd curriculum a car gets a random share of the people up to its ceiling:
    none at 0, on average about half of them at 1."""
    from sdc.sim.obstacles import ObstacleSettings

    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter")

    def people(start: float) -> float:
        s = EnvSettings(
            cars=64, obstacles=ObstacleSettings(per_10m=3.0, crowd_start=start, clear=0.5)
        )
        env = JaxEnv(car, [track], s, 64)
        cars, _ = env.reset(jax.random.key(0))
        return float((np.asarray(cars.discs[..., 2]) > 0).sum(axis=1).mean() / env.k_obs)

    full = people(1.0)
    assert people(0.0) == 0.0
    assert 0.3 * full < people(0.999) < 0.7 * full


def test_modes_keep_a_large_crash_weight() -> None:
    for name, w in rewards.MODES.items():
        assert w.crash >= 10, name
        w.check_discount(0.995)  # stopping is never cheaper than crashing
    safe, normal, sport = (rewards.MODES[k] for k in ("safe", "normal", "sport"))
    assert sport.speed > normal.speed > safe.speed
    assert safe.danger > normal.danger > sport.danger
