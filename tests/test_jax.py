"""The JAX simulator against the NumPy reference, and a JAX run from start to best.keras."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.jax.agents.sac import SAC, keras_weights  # noqa: E402
from sdc.jax.sim import Cars, JaxEnv  # noqa: E402
from sdc.sim.car import Car  # noqa: E402
from sdc.sim.env import BatchedEnv, EnvSettings  # noqa: E402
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
    )


@pytest.mark.parametrize("drift", [False, True])
def test_steps_like_the_numpy_env(drift: bool) -> None:
    s = EnvSettings(
        cars=8,
        drift=drift,
        lidar=LidarSettings(noise=0.0),
        surface=SurfaceSettings(patches_per_10m=0.5 if drift else 0.0),
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter" if drift else "red")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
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
        assert np.asarray(out.obs)[live] == pytest.approx(r.obs[live], abs=2e-3)
        assert np.asarray(out.terms) == pytest.approx(r.terms, abs=2e-3)
    assert ended > 0  # the comparison covered crashes too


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
    terms = rng.standard_normal((8, 7)).astype(np.float32)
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
