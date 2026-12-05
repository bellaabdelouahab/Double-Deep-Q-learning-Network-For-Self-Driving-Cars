import numpy as np
import pytest

from sdc.agents.base import Transitions, relabel
from sdc.agents.ddqn import DDQN, DDQNSettings, NStep, Replay
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.env import EnvSettings
from sdc.training.trainer import Trainer, TrainSettings

K = len(rewards.TERMS)  # reward weights sit at the end of the context
WEIGHTS = np.eye(K)[0]  # progress only


def fixed(n):
    return np.tile(WEIGHTS, (n, 1))


def batch(n, obs=2, context=K, seed=0):
    rng = np.random.default_rng(seed)
    return Transitions(
        obs=rng.normal(size=(n, obs)).astype(np.float32),
        context=rng.normal(size=(n, context)).astype(np.float32),
        action=rng.integers(3, size=n),
        terms=rng.normal(size=(n, len(rewards.TERMS))).astype(np.float32),
        next_obs=rng.normal(size=(n, obs)).astype(np.float32),
        terminated=rng.random(n) < 0.1,
    )


def test_relabel_swaps_the_weights_in_the_context():
    terms = np.array([[0.5, 0.2, 1.0, 0.0, 0.1, 0.3, 0.05, 0.0]])
    context = np.zeros((1, 11), np.float32)
    w = np.array([[2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    reward, new = relabel(context, terms, w)
    assert reward == pytest.approx([(1.0 - 1.0) / 4])
    assert new[0, -8:] == pytest.approx([0.5, 0, 0.25, 0.25, 0, 0, 0, 0])
    assert (context == 0).all()  # the stored context isn't touched
    assert reward == pytest.approx(rewards.combine(terms, w))


def test_replay_wraps_and_round_trips(tmp_path):
    replay = Replay(capacity=10, obs_size=2, context_size=K)
    for k in range(3):
        replay.add(batch(4, seed=k), np.full(4, 0.9, np.float32))
    assert replay.size == 10 and replay.next == 2
    newest = batch(4, seed=2).obs
    assert replay.obs[[8, 9, 0, 1]] == pytest.approx(newest)

    replay.save(tmp_path / "r.npz")
    small = Replay(capacity=4, obs_size=2, context_size=K)
    small.load(tmp_path / "r.npz")
    assert small.size == 4
    assert small.obs == pytest.approx(newest)  # keeps the newest


def chain_world(agent, episodes, length=3, rng=None):
    """Walk along a chain; reaching the right end pays 1 and ends the episode."""
    rng = rng or np.random.default_rng(0)
    context = WEIGHTS[None].astype(np.float32)  # what relabelling puts there anyway
    for _ in range(episodes):
        pos = 0
        for _ in range(10):
            obs = np.eye(length, dtype=np.float32)[[pos]]
            a = int(rng.integers(2))  # explore uniformly, learning is off-policy
            nxt = min(max(pos + (1 if a == 1 else -1), 0), length - 1)
            done = nxt == length - 1
            terms = np.array([[float(done), 0, 0, 0, 0, 0, 0, 0]], np.float32)
            agent.add(
                Transitions(
                    obs,
                    context,
                    np.array([a]),
                    terms,
                    np.eye(length, dtype=np.float32)[[nxt]],
                    np.array([done]),
                )
            )
            pos = nxt
            if done:
                break


def test_ddqn_learns_discounted_values_on_a_chain():
    s = DDQNSettings(
        gamma=0.9,
        batch_size=32,
        learning_starts=32,
        replay_size=5000,
        hidden=(32,),
        learning_rate=3e-3,
        target_update=50,
        n_step=1,
        reward_scale=1.0,  # so the values are the plain discounted rewards
        average_decay=0.0,
    )
    agent = DDQN(obs_size=3, context_size=K, actions=2, settings=s, seed=0)
    chain_world(agent, episodes=300)
    for _ in range(1500):
        agent.update(fixed)
    context = np.tile(WEIGHTS, (2, 1)).astype(np.float32)
    q = agent.online(np.hstack([np.eye(3)[:2], context]).astype(np.float32)).numpy()
    # going right from the middle pays 1 now; from the start, 1 a step later
    assert q[1, 1] == pytest.approx(1.0, abs=0.1)
    assert q[0, 1] == pytest.approx(0.9, abs=0.1)
    assert (q[:, 1] > q[:, 0]).all()
    obs = np.eye(3, dtype=np.float32)[:2]
    assert agent.act(obs, context, deterministic=True).tolist() == [1, 1]


def test_n_step_sums_terms_and_stops_at_episode_ends():
    joiner = NStep(n=3, gamma=0.5)
    steps = []
    for k in range(3):
        b = batch(3, seed=k)
        b.terms = np.full((3, len(rewards.TERMS)), float(k + 1), np.float32)
        b.next_obs = np.full((3, 2), float(k + 1), np.float32)
        b.terminated = np.array([k == 1, False, False])  # car 0 crashes on the 2nd step
        b.truncated = np.array([False, k == 0, False])  # car 1 runs out of time on the 1st
        steps.append(b)
    assert joiner.push(steps[0]) is None
    assert joiner.push(steps[1]) is None
    out, discount = joiner.push(steps[2])
    assert out.terms[:, 0] == pytest.approx([1 + 0.5 * 2, 1, 1 + 0.5 * 2 + 0.25 * 3])
    assert out.next_obs[:, 0] == pytest.approx([2, 1, 3])
    assert out.terminated.tolist() == [True, False, False]
    assert discount == pytest.approx([0.25, 0.5, 0.125])
    assert np.array_equal(out.obs, steps[0].obs)


def test_epsilon_decays_linearly():
    agent = DDQN(2, K, 3, DDQNSettings(epsilon_transitions=100, epsilon_end=0.1), seed=0)
    assert agent.epsilon == 1.0
    agent.add(batch(50))
    assert agent.epsilon == pytest.approx(0.55)
    agent.add(batch(100))
    assert agent.epsilon == pytest.approx(0.1)


def test_state_and_policy_round_trip(tmp_path):
    s = DDQNSettings(batch_size=16, learning_starts=16, replay_size=100, hidden=(16,), n_step=1)
    agent = DDQN(2, K, 3, s, seed=0)
    agent.add(batch(64))
    for _ in range(5):
        agent.update(fixed)
    agent.save_state(tmp_path / "state")
    agent.save_policy(tmp_path / "policy.keras")

    other = DDQN(2, K, 3, s, seed=1)
    other.load_state(tmp_path / "state")
    assert (other.transitions, other.updates, other.replay.size) == (64, 5, 64)
    for a, b in zip(agent.optimizer.variables, other.optimizer.variables, strict=True):
        assert np.array_equal(a.numpy(), b.numpy())
    x = np.random.default_rng(0).normal(size=(8, 2 + K)).astype(np.float32)
    assert np.allclose(agent.online(x), other.online(x))
    assert np.allclose(agent.target(x), other.target(x))

    viewer = DDQN(2, K, 3, s, seed=2)
    viewer.load_policy(tmp_path / "policy.keras")
    assert np.allclose(agent.policy(x), viewer.policy(x))

    # the next update is the same too, rng included
    assert agent.update(fixed) == pytest.approx(other.update(fixed))


def test_steps_in_one_call_match_single_steps():
    s = DDQNSettings(
        batch_size=16, learning_starts=16, replay_size=100, hidden=(16,), target_update=3
    )
    one, many = DDQN(2, K, 3, s, seed=0), DDQN(2, K, 3, s, seed=0)
    for agent in (one, many):
        agent.add(batch(64))
    singles = [one.update(fixed) for _ in range(4)]
    stats = many.update(fixed, steps=4)  # crosses a target copy after the third
    assert many.updates == 4
    assert stats["loss"] == pytest.approx(np.mean([r["loss"] for r in singles]), rel=1e-4)
    x = np.random.default_rng(0).normal(size=(8, 2 + K)).astype(np.float32)
    assert np.allclose(one.online(x), many.online(x), atol=1e-5)
    assert np.allclose(one.target(x), many.target(x), atol=1e-5)


def test_settings_are_checked():
    with pytest.raises(SettingsError):
        DDQNSettings(gamma=1.0)
    with pytest.raises(SettingsError):
        DDQNSettings(epsilon_start=0.1, epsilon_end=0.5)
    with pytest.raises(SettingsError):
        DDQNSettings(reward_scale=0.0)
    with pytest.raises(SettingsError):
        DDQNSettings(average_decay=1.0)


def test_old_settings_keep_learning_without_scaling_or_averaging():
    old = DDQNSettings().to_dict()
    old["schema"] = 1
    del old["reward_scale"], old["average_decay"]
    loaded = DDQNSettings.from_dict(old)
    assert (loaded.reward_scale, loaded.average_decay) == (1.0, 0.0)
    old["reward_scale"] = 10.0  # the stability experiments set it under schema 1
    assert DDQNSettings.from_dict(old).reward_scale == 10.0


def test_average_trails_the_online_weights_and_is_what_acts(tmp_path):
    s = DDQNSettings(
        batch_size=16, learning_starts=16, replay_size=100, hidden=(16,), average_decay=0.9
    )
    agent = DDQN(2, K, 3, s, seed=0)
    start = agent.online.get_weights()
    agent.add(batch(64))
    agent.update(fixed)
    # one step: average = 0.9 * start + 0.1 * online
    after = zip(agent.policy.get_weights(), start, agent.online.get_weights(), strict=True)
    for avg, w0, w in after:
        assert avg == pytest.approx(0.9 * w0 + 0.1 * w, abs=1e-6)
    for _ in range(4):
        agent.update(fixed)

    x = np.random.default_rng(0).normal(size=(8, 2 + K)).astype(np.float32)
    greedy = agent.policy(x).numpy().argmax(axis=1)
    assert agent.act(x[:, :2], x[:, 2:], deterministic=True).tolist() == greedy.tolist()

    agent.save_state(tmp_path / "state")
    agent.save_policy(tmp_path / "policy.keras")
    other = DDQN(2, K, 3, s, seed=1)
    other.load_state(tmp_path / "state")
    assert np.allclose(agent.policy(x), other.policy(x))
    assert np.allclose(agent.online(x), other.online(x))

    plain = DDQN(2, K, 3, DDQNSettings(batch_size=1, replay_size=1, hidden=(16,)), seed=2)
    plain.load_policy(tmp_path / "policy.keras")  # the saved policy is the average
    assert np.allclose(agent.policy(x), plain.online(x))


def tiny_run(**kw):
    return TrainSettings(
        transitions=kw.pop("transitions", 1600),
        train_tracks=1,
        eval_tracks=1,
        eval_cars=2,
        eval_every=800,
        checkpoint_every=800,
        log_every=400,
        env=EnvSettings(cars=4, episode_seconds=5.0),
        agent=DDQNSettings(learning_starts=200, batch_size=32, replay_size=5000, hidden=(16,)),
        **kw,
    )


def test_trainer_writes_a_run_and_resumes(tmp_path):
    folder = tmp_path / "run"
    trainer = Trainer(folder, tiny_run())
    trainer.run()
    assert trainer.transitions >= 1600
    for name in ("settings.json", "train.csv", "eval.csv", "best.keras"):
        assert (folder / name).exists()
    assert (folder / "checkpoint" / "replay.npz").exists()
    evals = (folder / "eval.csv").read_text().splitlines()
    assert evals[0].startswith("transitions,laps,crash_rate") and len(evals) == 3

    resumed = Trainer(folder)
    assert resumed.transitions == trainer.transitions
    assert resumed.agent.updates == trainer.agent.updates
    assert resumed.agent.replay.size == trainer.agent.replay.size


def test_trainer_refuses_different_settings_for_an_existing_run(tmp_path):
    Trainer(tmp_path / "run", tiny_run())
    with pytest.raises(SettingsError, match="different settings"):
        Trainer(tmp_path / "run", tiny_run(seed=5))


def test_replay_saves_oldest_first_after_wrapping(tmp_path):

    replay = Replay(4, obs_size=1, context_size=1)
    for k in range(6):  # wraps: holds 2, 3, 4, 5 with 4 and 5 at the front
        replay.add(
            Transitions(
                np.full((1, 1), k),
                np.zeros((1, 1)),
                np.array([k]),
                np.zeros((1, len(rewards.TERMS))),
                np.zeros((1, 1)),
                np.zeros(1),
            ),
            np.ones(1),
        )
    replay.save(tmp_path / "r.npz")
    small = Replay(3, obs_size=1, context_size=1)
    small.load(tmp_path / "r.npz")
    assert list(small.action[:3]) == [3, 4, 5]  # the newest kept, in order
