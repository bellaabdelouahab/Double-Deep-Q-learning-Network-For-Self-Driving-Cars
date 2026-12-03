"""Double DQN (van Hasselt, Guez & Silver, 2015), everything in one file.

Settings, replay buffer, network, acting and the update step. The paper's target (eq. 4):

    y = r + γ · Q_target(s', argmax_a Q_online(s', a))      and y = r when s' is terminal

The online network picks the next action and the target network scores it, which removes
most of DQN's overestimation. `n_step` > 1 gives the n-step version used by Rainbow (Hessel
et al., 2017): r becomes the discounted sum of the next n rewards and γ becomes γⁿ. It's off by
default: without a correction it also credits the exploration's random actions, and in our
runs it learned slower than the plain target.
"""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from sdc.agents.base import Transitions, WeightSampler, relabel
from sdc.agents.nets import fit, load_model_weights, load_weights, mlp, widen_columns
from sdc.settings import Migrations, Settings, SettingsError
from sdc.sim import rewards


def _keep_old_learning(values: dict[str, Any]) -> dict[str, Any]:
    # schema 2 made reward scaling and averaging the default; older runs learned without them
    return {"reward_scale": 1.0, "average_decay": 0.0, **values}


@dataclass(frozen=True)
class DDQNSettings(Settings):
    SCHEMA: ClassVar[int] = 2
    MIGRATIONS: ClassVar[Migrations] = {1: _keep_old_learning}

    gamma: float = 0.995
    learning_rate: float = 1e-4  # 3e-4 collapsed one seed of two in the stability runs
    batch_size: int = 256
    replay_size: int = 1_000_000
    learning_starts: int = 10_000  # transitions before the first update
    replay_ratio: float = 0.25  # gradient updates per transition
    target_update: int = 2_000  # gradient updates between hard copies to the target net
    n_step: int = 1
    # rewards are divided by the total weight, so a step of good driving is worth ~0.015 and
    # the values of the 30 actions differ by far less than the network's noise; scaling them
    # up for learning keeps the greedy action from flipping with every update
    reward_scale: float = 10.0  # x30 was no better (docs/HANDOFF.md)
    # acting, evaluation and saved policies use an exponential moving average of the online
    # weights when > 0 (per update; 0.999 ~ the last 1,000 updates). The target net still copies
    # the online one, so this smooths the policy's churn without slowing learning.
    average_decay: float = 0.999
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_transitions: int = 60_000  # linear decay; slower decays learned much later in tests
    epsilon_eval: float = 0.001  # the paper's tuned evaluation epsilon
    hidden: tuple[int, ...] = (256, 256)
    grad_clip: float = 10.0

    def validate(self) -> None:
        if not 0 < self.gamma < 1:
            raise SettingsError("gamma must be in (0, 1)")
        if self.batch_size < 1 or self.replay_size < self.batch_size:
            raise SettingsError("replay must hold at least one batch")
        if self.n_step < 1:
            raise SettingsError("n_step must be at least 1")
        if self.reward_scale <= 0:
            raise SettingsError("reward_scale must be positive")
        if not 0 <= self.average_decay < 1:
            raise SettingsError("average_decay must be in [0, 1)")
        if self.replay_ratio <= 0 or self.target_update < 1:
            raise SettingsError("replay_ratio and target_update must be positive")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise SettingsError("need 0 <= epsilon_end <= epsilon_start <= 1")


class Replay:
    """Fixed-size ring buffer of transitions, rewards kept as separate terms."""

    def __init__(self, capacity: int, obs_size: int, context_size: int) -> None:
        self.capacity = capacity
        self.size = 0
        self.next = 0
        self.obs = np.zeros((capacity, obs_size), np.float32)
        self.next_obs = np.zeros((capacity, obs_size), np.float32)
        self.context = np.zeros((capacity, context_size), np.float32)
        self.action = np.zeros(capacity, np.int32)
        self.terms = np.zeros((capacity, len(rewards.TERMS)), np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.discount = np.zeros(capacity, np.float32)  # γ^steps, steps <= n

    def add(self, batch: Transitions, discount: np.ndarray) -> None:
        rows = (self.next + np.arange(len(batch.action))) % self.capacity
        self.obs[rows] = batch.obs
        self.next_obs[rows] = batch.next_obs
        self.context[rows] = batch.context
        self.action[rows] = batch.action
        self.terms[rows] = batch.terms
        self.terminated[rows] = batch.terminated
        self.discount[rows] = discount
        self.next = int(rows[-1] + 1) % self.capacity
        self.size = min(self.size + len(rows), self.capacity)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        i = rng.integers(self.size, size=n)
        return {name: getattr(self, name)[i] for name in self._fields}

    _fields = ("obs", "next_obs", "context", "action", "terms", "terminated", "discount")

    def save(self, path: Path) -> None:
        # stored oldest first, so loading into a different capacity keeps the newest.
        # Uncompressed: compressing a big buffer took minutes, which made stopping hang.
        if self.size < self.capacity:  # not wrapped yet: views, no copy
            arrays = {f: getattr(self, f)[: self.size] for f in self._fields}
        else:
            arrays = {f: np.roll(getattr(self, f), -self.next, axis=0) for f in self._fields}
        np.savez(path, **arrays)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            n = min(len(data["action"]), self.capacity)
            for f in self._fields:  # older runs: a narrower context, fewer reward terms
                target = getattr(self, f)
                target[:n] = widen_columns(data[f][-n:], target.shape[-1])
        self.size, self.next = n, n % self.capacity


class NStep:
    """Joins each car's next n steps into one transition (stopping early at an episode end).

    Terms are summed with discounting, Σ γᵏ φₖ, which keeps relabelling exact because the
    reward is linear in the terms.
    """

    def __init__(self, n: int, gamma: float) -> None:
        self.n, self.gamma = n, gamma
        self.window: deque[Transitions] = deque(maxlen=n)

    def push(self, batch: Transitions) -> tuple[Transitions, np.ndarray] | None:
        self.window.append(batch)
        if len(self.window) < self.n:
            return None
        first = self.window[0]
        cars = len(first.action)
        alive = np.ones(cars, dtype=bool)
        terms = np.zeros_like(first.terms)
        next_obs = first.next_obs.copy()
        terminated = np.zeros(cars, dtype=bool)
        steps = np.zeros(cars)
        for k, b in enumerate(self.window):
            terms[alive] += self.gamma**k * b.terms[alive]
            next_obs[alive] = b.next_obs[alive]
            terminated[alive] = b.terminated[alive]
            steps[alive] = k + 1
            ended = b.terminated | (b.truncated if b.truncated is not None else False)
            alive &= ~ended
        out = Transitions(first.obs, first.context, first.action, terms, next_obs, terminated)
        return out, (self.gamma**steps).astype(np.float32)


def q_network(inputs: int, actions: int, hidden: tuple[int, ...]) -> keras.Model:
    return mlp(inputs, actions, hidden)


class DDQN:
    STATS: tuple[str, ...] = ("loss", "q")

    def __init__(
        self,
        obs_size: int,
        context_size: int,
        actions: int,
        settings: DDQNSettings | None = None,
        seed: int = 0,
    ) -> None:
        self.settings = s = settings or DDQNSettings()
        self.actions = actions
        self.rng = np.random.default_rng(seed)
        keras.utils.set_random_seed(seed)
        self.obs_size, self.context_size = obs_size, context_size
        inputs = obs_size + context_size
        self.online = q_network(inputs, actions, s.hidden)
        self.target = q_network(inputs, actions, s.hidden)
        self.target.set_weights(self.online.get_weights())
        # the net that acts: the online one, or its moving average
        self.policy = self.online
        if s.average_decay > 0:
            self.policy = q_network(inputs, actions, s.hidden)
            self.policy.set_weights(self.online.get_weights())
        self.optimizer = keras.optimizers.Adam(s.learning_rate, global_clipnorm=s.grad_clip)
        self.optimizer.build(self.online.trainable_variables)
        self.loss = keras.losses.Huber()
        self.replay = Replay(s.replay_size, obs_size, context_size)
        self.n_step = NStep(s.n_step, s.gamma)
        self.transitions = 0  # seen, across all cars
        self.updates = 0

        spec = tf.TensorSpec([None, inputs], tf.float32)
        self._q = tf.function(self.policy, input_signature=[spec])
        self._train = tf.function(self._train_steps, reduce_retracing=True)

    @property
    def epsilon(self) -> float:
        s = self.settings
        done = min(self.transitions / s.epsilon_transitions, 1.0)
        return s.epsilon_start + (s.epsilon_end - s.epsilon_start) * done

    def act(self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False) -> Any:
        # a policy trained before reward terms were added sees just the context it knew
        x = np.hstack([obs, context[:, : self.context_size]])
        q = self._q(tf.constant(x, tf.float32)).numpy()
        greedy = q.argmax(axis=1)
        eps = self.settings.epsilon_eval if deterministic else self.epsilon
        explore = self.rng.random(len(greedy)) < eps
        return np.where(explore, self.rng.integers(self.actions, size=len(greedy)), greedy)

    def env_actions(self, action: np.ndarray) -> np.ndarray:
        from sdc.sim.env import DISCRETE_ACTIONS

        return DISCRETE_ACTIONS[action]

    def add(self, batch: Transitions) -> None:
        """Add one step of every car, in the same car order each time."""
        self.transitions += len(batch.action)
        joined = self.n_step.push(batch)
        if joined is not None:
            self.replay.add(*joined)

    def add_demos(self, batch: Transitions) -> None:
        """Recorded drives, straight into replay as single steps. They aren't experience this
        run collected, so the transition budget and the exploration schedule ignore them."""
        discount = np.full(len(batch.action), self.settings.gamma, np.float32)
        self.replay.add(batch, discount)

    def ready(self) -> bool:
        return self.replay.size >= max(self.settings.learning_starts, self.settings.batch_size)

    def update(self, weights: WeightSampler, steps: int = 1) -> dict[str, float]:
        """`steps` gradient steps, run in one graph call: calling TensorFlow once per step cost
        more than the steps themselves. Mean loss and Q over the steps."""
        s = self.settings
        total, loss_sum, q_sum = steps, 0.0, 0.0
        while steps > 0:
            # stop at the next target copy, so it happens between the same steps as before
            k = min(steps, s.target_update - self.updates % s.target_update)
            n = k * s.batch_size
            b = self.replay.sample(self.rng, n)
            reward, context = relabel(b["context"], b["terms"], weights(n))
            reward = reward * np.float32(s.reward_scale)
            x = np.hstack([b["obs"], context])
            x_next = np.hstack([b["next_obs"], context])
            batches = [
                a.reshape(k, s.batch_size, *a.shape[1:])
                for a in (x, b["action"], reward, x_next, b["terminated"], b["discount"])
            ]
            loss, q = self._train(*batches)
            loss_sum += float(loss) * k
            q_sum += float(q) * k
            self.updates += k
            steps -= k
            if self.updates % s.target_update == 0:
                self.target.set_weights(self.online.get_weights())
        return {"loss": loss_sum / total, "q": q_sum / total}

    def _train_steps(
        self,
        x: tf.Tensor,
        action: tf.Tensor,
        reward: tf.Tensor,
        x_next: tf.Tensor,
        done: tf.Tensor,
        discount: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        loss_sum, q_sum = tf.constant(0.0), tf.constant(0.0)
        for i in tf.range(tf.shape(x)[0]):
            loss, q = self._train_step(x[i], action[i], reward[i], x_next[i], done[i], discount[i])
            loss_sum += loss
            q_sum += q
        steps = tf.cast(tf.shape(x)[0], tf.float32)
        return loss_sum / steps, q_sum / steps

    def _train_step(
        self,
        x: tf.Tensor,
        action: tf.Tensor,
        reward: tf.Tensor,
        x_next: tf.Tensor,
        done: tf.Tensor,
        discount: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        # eq. 4: choose the next action with the online net, evaluate it with the target net
        next_action = tf.argmax(self.online(x_next), axis=1)
        next_q = tf.gather(self.target(x_next), next_action, batch_dims=1)
        y = tf.stop_gradient(reward + discount * (1.0 - done) * next_q)
        with tf.GradientTape() as tape:
            q = tf.gather(self.online(x, training=True), action, batch_dims=1)
            loss = self.loss(y, q)
        variables = self.online.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables, strict=True))
        if self.policy is not self.online:
            d = self.settings.average_decay
            for avg, w in zip(self.policy.weights, self.online.weights, strict=True):
                avg.assign(d * avg + (1.0 - d) * w)
        return loss, tf.reduce_mean(q)

    # --- saving ---

    def save_state(self, folder: Path, replay: bool = True) -> None:
        """Everything needed to resume training. The replay buffer can be large."""
        folder.mkdir(parents=True, exist_ok=True)
        self.online.save_weights(folder / "online.weights.h5")
        self.target.save_weights(folder / "target.weights.h5")
        if self.policy is not self.online:
            self.policy.save_weights(folder / "average.weights.h5")
        np.savez(folder / "optimizer.npz", *[v.numpy() for v in self.optimizer.variables])
        counters = {
            "transitions": self.transitions,
            "updates": self.updates,
            "rng": self.rng.bit_generator.state,
            "settings": self.settings.to_dict(),
        }
        (folder / "agent.json").write_text(json.dumps(counters))
        if replay:
            self.replay.save(folder / "replay.npz")

    def load_state(self, folder: Path) -> None:
        """Resume from `save_state`, also one saved before reward terms were added: the first
        layers get zero weights for the new context columns, which changes nothing."""
        self.warm_start(folder)
        with np.load(folder / "optimizer.npz") as data:
            saved = [data[key] for key in data.files]
        like = [v.numpy() for v in self.optimizer.variables]
        for v, value in zip(self.optimizer.variables, fit(saved, like), strict=True):
            v.assign(value)
        counters = json.loads((folder / "agent.json").read_text())
        self.transitions, self.updates = counters["transitions"], counters["updates"]
        self.rng.bit_generator.state = counters["rng"]
        if (folder / "replay.npz").exists():
            self.replay.load(folder / "replay.npz")

    def warm_start(self, folder: Path) -> None:
        """Only the networks from a `save_state` folder, to start a new run from a trained one:
        no counters, optimiser state or replay."""
        load_weights(self.online, folder / "online.weights.h5")
        load_weights(self.target, folder / "target.weights.h5")
        if self.policy is not self.online:
            average = folder / "average.weights.h5"
            load_weights(self.policy, average if average.exists() else folder / "online.weights.h5")

    def save_policy(self, path: Path) -> None:
        self.policy.save(path)

    def load_policy(self, path: Path) -> None:
        load_model_weights(self.online, path)
        weights = self.online.get_weights()
        self.target.set_weights(weights)
        self.policy.set_weights(weights)
