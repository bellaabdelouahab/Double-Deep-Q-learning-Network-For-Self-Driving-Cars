import numpy as np
import pytest

from sdc.agents.base import Transitions
from sdc.agents.policy import load_player
from sdc.agents.sac import SAC, SACSettings, from_env, to_env
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.env import DISCRETE_ACTIONS, EnvSettings
from sdc.training.trainer import Trainer, TrainSettings

K = len(rewards.TERMS)  # reward weights sit at the end of the context
WEIGHTS = np.eye(K)[0]  # progress only


def fixed(n):
    return np.tile(WEIGHTS, (n, 1))


def small(**kw):
    defaults = dict(learning_starts=64, batch_size=64, replay_size=4096, hidden=(32, 32))
    return SACSettings(**{**defaults, **kw})


def test_handbrake_maps_both_ways():
    squashed = np.array([[0.3, -1.0, -1.0], [-0.2, 0.5, 1.0], [0.0, 0.0, 0.4]], np.float32)
    assert to_env(squashed)[:, 2] == pytest.approx([0.0, 1.0, 0.4])
    assert from_env(to_env(squashed)) == pytest.approx(squashed)
    assert to_env(np.zeros((1, 3)))[0, 2] == 0.0  # a neutral actor leaves it off
    old = to_env(squashed, "half")
    assert old[:, 2] == pytest.approx([0.0, 1.0, 0.7])
    assert from_env(old, "half") == pytest.approx(squashed)


def test_old_runs_keep_the_half_handbrake_they_trained_with():
    assert SACSettings().handbrake_rest == "off"
    assert SACSettings.from_dict({"schema": 1}).handbrake_rest == "half"


def test_settings_check_their_values():
    with pytest.raises(SettingsError):
        SACSettings(tau=0.0).validate()
    assert TrainSettings().algorithm == "ddqn"


def test_learns_the_best_steering_of_a_bandit():
    """One-step episodes that pay most for steering at 0.5."""
    agent = SAC(2, K, small(learning_rate=1e-3), seed=0)
    context = WEIGHTS[None].astype(np.float32)
    rng = np.random.default_rng(0)
    for _ in range(40):
        obs = rng.normal(size=(64, 2)).astype(np.float32)
        ctx = np.repeat(context, 64, axis=0)
        action = agent.act(obs, ctx)
        terms = np.zeros((64, len(rewards.TERMS)), np.float32)
        terms[:, 0] = 1 - np.abs(action[:, 0] - 0.5)
        agent.add(Transitions(obs, ctx, action, terms, obs, np.ones(64, bool)))
        if agent.ready():
            stats = agent.update(fixed, steps=8)
    assert set(stats) == set(SAC.STATS)
    obs = rng.normal(size=(256, 2)).astype(np.float32)
    steer = agent.act(obs, np.repeat(context, 256, axis=0), deterministic=True)[:, 0]
    assert abs(float(np.mean(steer)) - 0.5) < 0.2


def test_state_round_trips(tmp_path):
    agent = SAC(2, K, small(), seed=1)
    obs = np.ones((70, 2), np.float32)
    ctx = np.repeat(WEIGHTS[None], 70, axis=0).astype(np.float32)
    action = agent.act(obs, ctx)
    terms = np.ones((70, len(rewards.TERMS)))
    agent.add(Transitions(obs, ctx, action, terms, obs, np.zeros(70, bool)))
    agent.update(fixed, steps=2)
    agent.save_state(tmp_path / "state")
    agent.save_policy(tmp_path / "actor.keras")

    copy = SAC(2, K, small(), seed=99)
    copy.load_state(tmp_path / "state")
    assert copy.updates == 2 and copy.replay.size == 70
    assert copy.alpha == pytest.approx(agent.alpha)
    same = agent.act(obs, ctx, deterministic=True)
    assert copy.act(obs, ctx, deterministic=True) == pytest.approx(same)
    assert agent.update(fixed)["q"] == pytest.approx(copy.update(fixed)["q"], rel=1e-4)

    player = load_player(tmp_path / "actor.keras", 2, K)
    assert isinstance(player, SAC)
    assert player.act(obs, ctx, deterministic=True) == pytest.approx(same)


def test_demos_become_controls():
    agent = SAC(2, K, small(), seed=0)
    n = len(DISCRETE_ACTIONS)
    agent.add_demos(
        Transitions(
            np.zeros((n, 2)),
            np.zeros((n, len(rewards.TERMS))),
            np.arange(n),
            np.zeros((n, len(rewards.TERMS))),
            np.zeros((n, 2)),
            np.zeros(n, bool),
        )
    )
    assert to_env(agent.replay.action[:n]) == pytest.approx(DISCRETE_ACTIONS)
    assert agent.transitions == 0  # demos don't count as driving


def test_trainer_runs_sac_and_resumes(tmp_path):
    settings = TrainSettings(
        algorithm="sac",
        transitions=1200,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=2,
        eval_every=600,
        checkpoint_every=600,
        log_every=400,
        env=EnvSettings(cars=4, episode_seconds=5.0, drift=True),
        sac=small(learning_starts=200, batch_size=32),
    )
    trainer = Trainer(tmp_path / "run", settings)
    trainer.run()
    assert trainer.agent.updates > 0
    header = (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    assert "entropy" in header and "alpha" in header
    assert isinstance(
        load_player(
            tmp_path / "run" / "best.keras", trainer.env.obs_size, trainer.env.context_size
        ),
        SAC,
    )

    resumed = Trainer(tmp_path / "run")
    assert isinstance(resumed.agent, SAC)
    assert resumed.agent.updates == trainer.agent.updates
