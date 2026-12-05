"""Runs and policies saved before the comfort reward terms widened the context still load,
drive the same, and can seed new runs."""

import numpy as np
import pytest

from sdc.agents.base import Transitions
from sdc.agents.ddqn import DDQN, DDQNSettings
from sdc.agents.nets import widen_columns, widen_rows
from sdc.agents.policy import load_player
from sdc.agents.sac import SAC, SACSettings
from sdc.paths import runs_dir
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.env import DISCRETE_ACTIONS, EnvSettings
from sdc.training.trainer import Trainer, TrainSettings

OBS = 4  # not OBS + NEW + 3 == 16, the hidden width, or kernels share a shape
NEW = 2 + len(rewards.TERMS)  # car part, drift flag, weights
OLD = NEW - 2  # before jerk and g_force


def contexts(n, seed=0):
    """Old contexts, and the same with the new weight slots at 0, as the env now makes them."""
    old = np.random.default_rng(seed).normal(size=(n, OLD)).astype(np.float32)
    return old, widen_columns(old, NEW)


def default_weights(n):
    return np.tile(rewards.RewardWeights().vector(), (n, 1))


def obs(n, seed=1):
    return np.random.default_rng(seed).normal(size=(n, OBS)).astype(np.float32)


def test_widening_puts_zero_rows_before_the_trailing_inputs():
    k = np.arange(6.0).reshape(3, 2)
    assert widen_rows(k, 5).tolist() == [[0, 1], [2, 3], [4, 5], [0, 0], [0, 0]]
    assert widen_rows(k, 4, trailing=1).tolist() == [[0, 1], [2, 3], [0, 0], [4, 5]]
    with pytest.raises(ValueError):
        widen_rows(k, 2)


def drop_new_terms(folder):
    """What the old code saved: replay terms without the new ones."""
    with np.load(folder / "replay.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["terms"] = arrays["terms"][:, :-2]
    np.savez(folder / "replay.npz", **arrays)


def old_sac(tmp_path):
    s = SACSettings(learning_starts=32, batch_size=32, replay_size=200, hidden=(16, 16))
    agent = SAC(OBS, OLD, s, seed=3)
    old_ctx, _ = contexts(64)
    terms = np.random.default_rng(2).normal(size=(64, len(rewards.TERMS)))
    action = agent.act(obs(64), old_ctx)
    agent.replay.add(Transitions(obs(64), old_ctx, action, terms, obs(64, 5), np.zeros(64, bool)))
    agent.transitions = 64
    agent.update(default_weights, steps=2)  # so the optimiser's moments aren't all 0
    for net in (agent.actor, *agent.critics):  # trained, so no weights are left at zero
        net.set_weights([w + 0.01 for w in net.get_weights()])
    agent.save_state(tmp_path / "state")
    drop_new_terms(tmp_path / "state")
    agent.save_policy(tmp_path / "actor.keras")
    return agent, s


def test_old_sac_checkpoint_resumes_unchanged(tmp_path):
    old, s = old_sac(tmp_path)
    new = SAC(OBS, NEW, s, seed=9)
    new.load_state(tmp_path / "state")
    old_ctx, new_ctx = contexts(20, seed=4)
    o = obs(20, seed=6)
    assert new.act(o, new_ctx, deterministic=True) == pytest.approx(
        old.act(o, old_ctx, deterministic=True), abs=1e-6
    )
    a = np.random.default_rng(7).uniform(-1, 1, (20, 3)).astype(np.float32)
    for k in range(2):
        before = old.critics[k](np.hstack([o, old_ctx, a])).numpy()
        after = new.critics[k](np.hstack([o, new_ctx, a])).numpy()
        assert after == pytest.approx(before, abs=1e-6)
        before = old.targets[k](np.hstack([o, old_ctx, a])).numpy()
        assert new.targets[k](np.hstack([o, new_ctx, a])).numpy() == pytest.approx(before, abs=1e-6)
    # the moments of the first critic kernel have zero rows where the new columns are
    moments = [v for v in new.critic_opt.variables if tuple(v.shape) == (OBS + NEW + 3, 16)]
    assert len(moments) == 4 and all(v.numpy()[:OBS].any() for v in moments)
    assert not any(v.numpy()[OBS + OLD : OBS + NEW].any() for v in moments)
    assert new.replay.size == 64 and new.replay.context.shape[1] == NEW
    assert not new.replay.context[:64, OLD:].any() and not new.replay.terms[:64, -2:].any()
    assert new.updates == old.updates and new.alpha == pytest.approx(old.alpha)
    new.update(default_weights)  # and it learns on


def test_old_sac_policy_plays_with_the_new_context(tmp_path):
    old, _ = old_sac(tmp_path)
    player = load_player(tmp_path / "actor.keras", OBS, NEW)
    assert isinstance(player, SAC) and player.context_size == OLD
    old_ctx, new_ctx = contexts(20, seed=4)
    o = obs(20, seed=6)
    same = old.act(o, old_ctx, deterministic=True)
    assert player.act(o, new_ctx, deterministic=True) == pytest.approx(same, abs=1e-6)
    with pytest.raises(ValueError):
        load_player(tmp_path / "actor.keras", OBS, OLD - 1)
    # and an agent of the new width takes the old policy too
    wide = SAC(OBS, NEW, SACSettings(hidden=(16, 16), replay_size=10, batch_size=1))
    wide.load_policy(tmp_path / "actor.keras")
    assert wide.act(o, new_ctx, deterministic=True) == pytest.approx(same, abs=1e-6)


def test_old_ddqn_checkpoint_and_policy_load_unchanged(tmp_path):
    s = DDQNSettings(batch_size=16, learning_starts=16, replay_size=100, hidden=(16,))
    old = DDQN(OBS, OLD, 4, s, seed=0)
    old_ctx, new_ctx = contexts(32)
    terms = np.zeros((32, len(rewards.TERMS)))
    batch = Transitions(obs(32), old_ctx, np.zeros(32, int), terms, obs(32, 2), np.zeros(32, bool))
    old.add(batch)
    old.save_state(tmp_path / "state")
    drop_new_terms(tmp_path / "state")
    old.save_policy(tmp_path / "policy.keras")

    new = DDQN(OBS, NEW, 4, s, seed=1)
    new.load_state(tmp_path / "state")
    o = obs(32, seed=3)
    x_old, x_new = np.hstack([o, old_ctx]), np.hstack([o, new_ctx])
    for net in ("online", "target", "policy"):
        before = getattr(old, net)(x_old).numpy()
        assert getattr(new, net)(x_new).numpy() == pytest.approx(before, abs=1e-6)
    assert new.replay.size == 32 and not new.replay.context[:32, OLD:].any()

    player = load_player(tmp_path / "policy.keras", OBS, NEW)
    assert isinstance(player, DDQN) and player.context_size == OLD
    assert (player.act(o, new_ctx, True) == old.act(o, old_ctx, True)).mean() > 0.9  # epsilon
    q = player._q(np.hstack([o, old_ctx])).numpy()
    assert q == pytest.approx(old.policy(x_old).numpy(), abs=1e-6)


def tiny(algorithm, **kw):
    return TrainSettings(
        algorithm=algorithm,
        train_tracks=1,
        eval_tracks=1,
        env=EnvSettings(cars=2),
        sac=SACSettings(hidden=(16, 16), replay_size=100, batch_size=8, learning_starts=8),
        agent=DDQNSettings(hidden=(16,), replay_size=100, batch_size=8, learning_starts=8),
        **kw,
    )


def test_a_new_run_starts_from_an_old_racer(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    sizes = Trainer(tmp_path / "scratch", tiny("sac")).env
    n_obs, old_ctx = sizes.obs_size, sizes.context_size - 2
    racer = SAC(n_obs, old_ctx, tiny("sac").sac, seed=4)
    for net in (racer.actor, *racer.critics, *racer.targets):
        net.set_weights([w + 0.01 for w in net.get_weights()])
    racer.log_alpha.assign(-1.5)
    racer.transitions = racer.updates = 1000
    racer.save_state(runs_dir() / "racer" / "checkpoint")

    comfort = tiny("sac", init_from="racer").replace(
        env=EnvSettings(cars=2, rewards=rewards.RewardWeights(jerk=0.1, g_force=0.1))
    )
    trainer = Trainer(tmp_path / "comfort", comfort)
    agent = trainer.agent
    assert isinstance(agent, SAC) and agent.context_size == sizes.context_size
    assert agent.transitions == agent.updates == 0 and agent.replay.size == 0
    assert agent.alpha == pytest.approx(np.exp(-1.5))
    o = np.random.default_rng(2).normal(size=(10, n_obs)).astype(np.float32)
    ctx = np.random.default_rng(3).normal(size=(10, old_ctx)).astype(np.float32)
    wide = widen_columns(ctx, sizes.context_size)
    same = racer.act(o, ctx, deterministic=True)
    assert agent.act(o, wide, deterministic=True) == pytest.approx(same, abs=1e-6)
    a = np.zeros((10, 3), np.float32)
    for old, new in zip(racer.critics + racer.targets, agent.critics + agent.targets, strict=True):
        assert new(np.hstack([o, wide, a])).numpy() == pytest.approx(
            old(np.hstack([o, ctx, a])).numpy(), abs=1e-6
        )
    # resuming the new run doesn't start it over from the racer
    agent.critics[0].set_weights([w * 0 for w in agent.critics[0].get_weights()])
    trainer.checkpoint()
    again = Trainer(tmp_path / "comfort")
    assert isinstance(again.agent, SAC) and not again.agent.critics[0].get_weights()[0].any()


def test_without_a_checkpoint_the_best_policy_seeds_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    sizes = Trainer(tmp_path / "scratch", tiny("ddqn")).env
    n_obs, old_ctx = sizes.obs_size, sizes.context_size - 2
    old = DDQN(n_obs, old_ctx, len(DISCRETE_ACTIONS), tiny("ddqn").agent, seed=2)
    (runs_dir() / "dq").mkdir(parents=True)
    old.save_policy(runs_dir() / "dq" / "best.keras")
    agent = Trainer(tmp_path / "new", tiny("ddqn", init_from="dq")).agent
    assert isinstance(agent, DDQN)
    x = np.random.default_rng(0).normal(size=(5, n_obs + old_ctx)).astype(np.float32)
    wide = widen_columns(x, n_obs + sizes.context_size)
    for net in (agent.online, agent.target, agent.policy):
        assert net(wide).numpy() == pytest.approx(old.policy(x).numpy(), abs=1e-6)

    with pytest.raises(SettingsError):
        Trainer(tmp_path / "missing", tiny("ddqn", init_from="nothing"))
    with pytest.raises(SettingsError):
        tiny("sac", init_from=" ").validate()
