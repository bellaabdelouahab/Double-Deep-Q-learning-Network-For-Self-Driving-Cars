"""Soft Actor-Critic (Haarnoja et al., 2018, with automatic entropy tuning), all in one file.

Continuous steering, throttle and handbrake. The actor outputs a Gaussian per control, squashed
by tanh into [-1, 1] (paper appendix C). Two critics, each with a slowly following target copy
(tau), and the smaller of the two targets is used, against overestimation (eq. 5 with the
clipped double-Q of TD3):

    y = r + gamma * (min_i Q_target_i(s', a') - alpha * log pi(a'|s'))    a' ~ pi(s')

The actor maximises min_i Q_i(s, a) - alpha * log pi(a|s), and alpha is tuned so the policy's
entropy stays near -(number of controls) (eq. 17-18).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from sdc.agents.base import Transitions, WeightSampler, relabel
from sdc.agents.nets import fit, load_model_weights, load_weights, mlp, widen_columns
from sdc.settings import Migrations, Settings, SettingsError
from sdc.sim import rewards

CONTROLS = 3  # steer, throttle, handbrake
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def _half_handbrake(values: dict[str, Any]) -> dict[str, Any]:
    # schema 1 put a neutral actor output at half handbrake; runs trained so keep it
    return {"handbrake_rest": "half", **values}


@dataclass(frozen=True)
class SACSettings(Settings):
    SCHEMA: ClassVar[int] = 2
    MIGRATIONS: ClassVar[Migrations] = {1: _half_handbrake}

    gamma: float = 0.995
    learning_rate: float = 3e-4
    batch_size: int = 256
    replay_size: int = 1_000_000
    learning_starts: int = 10_000  # transitions of random driving before the first update
    replay_ratio: float = 0.25  # gradient updates per transition
    # where the handbrake sits for a neutral actor output: "off" (the lower half of its range
    # is off) or "half", schema 1's mapping, which made every policy fight a half-pulled brake
    handbrake_rest: Literal["off", "half"] = "off"
    tau: float = 0.005  # how fast the target critics follow
    # rewards are ~0.015 per step of good driving; scaled up they stand out from the
    # entropy bonus and the critics' noise (the same problem DDQN had)
    reward_scale: float = 10.0
    initial_alpha: float = 0.1
    hidden: tuple[int, ...] = (256, 256)
    grad_clip: float = 10.0

    def validate(self) -> None:
        if not 0 < self.gamma < 1:
            raise SettingsError("gamma must be in (0, 1)")
        if self.batch_size < 1 or self.replay_size < self.batch_size:
            raise SettingsError("replay must hold at least one batch")
        if not 0 < self.tau <= 1 or self.replay_ratio <= 0:
            raise SettingsError("tau must be in (0, 1] and replay_ratio positive")
        if self.reward_scale <= 0 or self.initial_alpha <= 0:
            raise SettingsError("reward_scale and initial_alpha must be positive")


def to_env(action: np.ndarray, rest: str = "off") -> np.ndarray:
    """Squashed actions in [-1, 1] to env controls; the handbrake goes to [0, 1]."""
    out = np.array(action, dtype=np.float64, copy=True)
    out[:, 2] = np.maximum(out[:, 2], 0) if rest == "off" else (out[:, 2] + 1) / 2
    return out


def from_env(controls: np.ndarray, rest: str = "off") -> np.ndarray:
    """Env controls back to squashed actions; an unpulled handbrake goes to -1."""
    out = np.array(controls, dtype=np.float32, copy=True)
    pulled = out[:, 2] > 0
    out[:, 2] = np.where(pulled, out[:, 2] if rest == "off" else 2 * out[:, 2] - 1, -1.0)
    return out


class Replay:
    """Fixed-size ring buffer, rewards kept as separate terms so they can be re-weighted."""

    _fields = ("obs", "next_obs", "context", "action", "terms", "terminated")

    def __init__(self, capacity: int, obs_size: int, context_size: int) -> None:
        self.capacity, self.size, self.next = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_size), np.float32)
        self.next_obs = np.zeros((capacity, obs_size), np.float32)
        self.context = np.zeros((capacity, context_size), np.float32)
        self.action = np.zeros((capacity, CONTROLS), np.float32)
        self.terms = np.zeros((capacity, len(rewards.TERMS)), np.float32)
        self.terminated = np.zeros(capacity, np.float32)

    def add(self, batch: Transitions) -> None:
        rows = (self.next + np.arange(len(batch.action))) % self.capacity
        for f in self._fields:
            getattr(self, f)[rows] = getattr(batch, f)
        self.next = int(rows[-1] + 1) % self.capacity
        self.size = min(self.size + len(rows), self.capacity)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        i = rng.integers(self.size, size=n)
        return {f: getattr(self, f)[i] for f in self._fields}

    def save(self, path: Path) -> None:
        if self.size < self.capacity:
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


class SAC:
    STATS: tuple[str, ...] = ("loss", "q", "entropy", "alpha")

    def __init__(
        self,
        obs_size: int,
        context_size: int,
        settings: SACSettings | None = None,
        seed: int = 0,
    ) -> None:
        self.settings = s = settings or SACSettings()
        self.rng = np.random.default_rng(seed)
        keras.utils.set_random_seed(seed)
        self.obs_size, self.context_size = obs_size, context_size
        self.noise = tf.random.Generator.from_seed(seed)
        inputs = obs_size + context_size
        self.actor = mlp(inputs, 2 * CONTROLS, s.hidden)  # mean and log std per control
        self.critics = [mlp(inputs + CONTROLS, 1, s.hidden) for _ in range(2)]
        self.targets = [mlp(inputs + CONTROLS, 1, s.hidden) for _ in range(2)]
        for target, critic in zip(self.targets, self.critics, strict=True):
            target.set_weights(critic.get_weights())
        self.log_alpha = tf.Variable(np.log(s.initial_alpha), dtype=tf.float32)
        self.target_entropy = -float(CONTROLS)
        self.actor_opt, self.critic_opt, self.alpha_opt = (
            keras.optimizers.Adam(s.learning_rate, global_clipnorm=s.grad_clip) for _ in range(3)
        )
        self.critic_vars = [v for c in self.critics for v in c.trainable_variables]
        self.actor_opt.build(self.actor.trainable_variables)
        self.critic_opt.build(self.critic_vars)
        self.alpha_opt.build([self.log_alpha])
        self.replay = Replay(s.replay_size, obs_size, context_size)
        self.transitions = 0
        self.updates = 0

        spec = tf.TensorSpec([None, inputs], tf.float32)
        self._mean = tf.function(self._deterministic, input_signature=[spec])
        self._sample = tf.function(lambda x: self._policy(x)[0], input_signature=[spec])
        # XLA fuses each step's many small ops; ~1.6x faster even on a CPU
        self._train = tf.function(self._train_steps, jit_compile=True, reduce_retracing=True)

    @property
    def alpha(self) -> float:
        return float(tf.exp(self.log_alpha))

    # --- acting ---

    def _deterministic(self, x: tf.Tensor) -> tf.Tensor:
        mean, _ = tf.split(self.actor(x), 2, axis=-1)
        return tf.tanh(mean)

    def _policy(self, x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """A sampled squashed action and its log probability (appendix C, eq. 21)."""
        mean, log_std = tf.split(self.actor(x), 2, axis=-1)
        log_std = tf.clip_by_value(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = tf.exp(log_std)
        u = mean + std * self.noise.normal(tf.shape(mean))
        a = tf.tanh(u)
        gauss = -0.5 * (((u - mean) / std) ** 2 + 2 * log_std + np.log(2 * np.pi))
        log_prob = tf.reduce_sum(gauss - tf.math.log(1 - a**2 + 1e-6), axis=-1)
        return a, log_prob

    def act(self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False) -> Any:
        """Squashed actions in [-1, 1], (cars, 3). Random until learning starts."""
        if not deterministic and not self.ready():
            return self.rng.uniform(-1, 1, (len(obs), CONTROLS)).astype(np.float32)
        # a policy trained before reward terms were added sees just the context it knew
        x = tf.constant(np.hstack([obs, context[:, : self.context_size]]), tf.float32)
        return (self._mean(x) if deterministic else self._sample(x)).numpy()

    def env_actions(self, action: np.ndarray) -> np.ndarray:
        return to_env(action, self.settings.handbrake_rest)

    # --- learning ---

    def add(self, batch: Transitions) -> None:
        self.transitions += len(batch.action)
        self.replay.add(batch)

    def add_demos(self, batch: Transitions) -> None:
        """Recorded drives (stored as discrete action indices) into replay as controls."""
        from sdc.sim.env import DISCRETE_ACTIONS

        controls = from_env(
            DISCRETE_ACTIONS[np.asarray(batch.action, dtype=np.int64)], self.settings.handbrake_rest
        )
        self.replay.add(
            Transitions(
                batch.obs, batch.context, controls, batch.terms, batch.next_obs, batch.terminated
            )
        )

    def ready(self) -> bool:
        return self.replay.size >= max(self.settings.learning_starts, self.settings.batch_size)

    def update(self, weights: WeightSampler, steps: int = 1) -> dict[str, float]:
        s = self.settings
        n = steps * s.batch_size
        b = self.replay.sample(self.rng, n)
        reward, context = relabel(b["context"], b["terms"], weights(n))
        reward = reward * np.float32(s.reward_scale)
        x = np.hstack([b["obs"], context])
        x_next = np.hstack([b["next_obs"], context])
        batches = [
            a.reshape(steps, s.batch_size, *a.shape[1:])
            for a in (x, b["action"], reward, x_next, b["terminated"])
        ]
        loss, q, entropy = self._train(*batches)
        self.updates += steps
        return {"loss": float(loss), "q": float(q), "entropy": float(entropy), "alpha": self.alpha}

    def _q(self, nets: list[keras.Model], x: tf.Tensor, a: tf.Tensor) -> tf.Tensor:
        xa = tf.concat([x, a], axis=-1)
        return tf.minimum(nets[0](xa)[:, 0], nets[1](xa)[:, 0])

    def _train_step(
        self, x: tf.Tensor, a: tf.Tensor, r: tf.Tensor, x_next: tf.Tensor, done: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        s = self.settings
        alpha = tf.exp(self.log_alpha)
        a_next, logp_next = self._policy(x_next)
        q_next = self._q(self.targets, x_next, a_next) - alpha * logp_next
        y = tf.stop_gradient(r + s.gamma * (1.0 - done) * q_next)
        xa = tf.concat([x, a], axis=-1)
        with tf.GradientTape() as tape:
            q1, q2 = self.critics[0](xa)[:, 0], self.critics[1](xa)[:, 0]
            critic_loss = 0.5 * tf.reduce_mean((q1 - y) ** 2 + (q2 - y) ** 2)
        grads = tape.gradient(critic_loss, self.critic_vars)
        self.critic_opt.apply_gradients(zip(grads, self.critic_vars, strict=True))

        with tf.GradientTape() as tape:
            a_new, logp = self._policy(x)
            actor_loss = tf.reduce_mean(alpha * logp - self._q(self.critics, x, a_new))
        variables = self.actor.trainable_variables
        grads = tape.gradient(actor_loss, variables)
        self.actor_opt.apply_gradients(zip(grads, variables, strict=True))

        with tf.GradientTape() as tape:
            alpha_loss = -tf.reduce_mean(
                self.log_alpha * tf.stop_gradient(logp + self.target_entropy)
            )
        grads = tape.gradient(alpha_loss, [self.log_alpha])
        self.alpha_opt.apply_gradients(zip(grads, [self.log_alpha], strict=True))

        for target, critic in zip(self.targets, self.critics, strict=True):
            for t, c in zip(target.weights, critic.weights, strict=True):
                t.assign((1 - s.tau) * t + s.tau * c)
        return critic_loss, tf.reduce_mean(q1), -tf.reduce_mean(logp)

    def _train_steps(
        self, x: tf.Tensor, a: tf.Tensor, r: tf.Tensor, x_next: tf.Tensor, done: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Several gradient steps in one graph call; mean loss, Q and entropy."""
        total = [tf.constant(0.0), tf.constant(0.0), tf.constant(0.0)]
        for i in tf.range(tf.shape(x)[0]):
            out = self._train_step(x[i], a[i], r[i], x_next[i], done[i])
            total = [t + o for t, o in zip(total, out, strict=True)]
        steps = tf.cast(tf.shape(x)[0], tf.float32)
        return total[0] / steps, total[1] / steps, total[2] / steps

    # --- saving ---

    def _nets(self) -> dict[str, keras.Model]:
        return {
            "actor": self.actor,
            "critic0": self.critics[0],
            "critic1": self.critics[1],
            "target0": self.targets[0],
            "target1": self.targets[1],
        }

    def _optimizers(self) -> dict[str, keras.optimizers.Optimizer]:
        return {"actor": self.actor_opt, "critic": self.critic_opt, "alpha": self.alpha_opt}

    @staticmethod
    def _trailing(name: str) -> int:
        """Inputs after the context: the critics' action."""
        return 0 if name in ("actor", "alpha") else CONTROLS

    def save_state(self, folder: Path, replay: bool = True) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, net in self._nets().items():
            net.save_weights(folder / f"{name}.weights.h5")
        for name, opt in self._optimizers().items():
            np.savez(folder / f"{name}_optimizer.npz", *[v.numpy() for v in opt.variables])
        counters = {
            "transitions": self.transitions,
            "updates": self.updates,
            "log_alpha": float(self.log_alpha.numpy()),
            "rng": self.rng.bit_generator.state,
            "noise": self.noise.state.numpy().tolist(),
            "settings": self.settings.to_dict(),
        }
        (folder / "agent.json").write_text(json.dumps(counters))
        if replay:
            self.replay.save(folder / "replay.npz")

    def load_state(self, folder: Path) -> None:
        """Resume from `save_state`, also one saved before reward terms were added: its
        first layers get zero weights for the new context columns, which changes nothing."""
        self.warm_start(folder)
        for name, opt in self._optimizers().items():
            with np.load(folder / f"{name}_optimizer.npz") as data:
                saved = [data[key] for key in data.files]
            like = [v.numpy() for v in opt.variables]
            for v, value in zip(opt.variables, fit(saved, like, self._trailing(name)), strict=True):
                v.assign(value)
        counters = json.loads((folder / "agent.json").read_text())
        self.transitions, self.updates = counters["transitions"], counters["updates"]
        self.rng.bit_generator.state = counters["rng"]
        self.noise.state.assign(np.array(counters["noise"], dtype=np.int64))
        if (folder / "replay.npz").exists():
            self.replay.load(folder / "replay.npz")

    def warm_start(self, folder: Path) -> None:
        """Only the networks and alpha from a `save_state` folder, to start a new run from a
        trained one: no counters, optimiser state or replay."""
        for name, net in self._nets().items():
            load_weights(net, folder / f"{name}.weights.h5", self._trailing(name))
        self.log_alpha.assign(json.loads((folder / "agent.json").read_text())["log_alpha"])

    def save_policy(self, path: Path) -> None:
        self.actor.save(path)

    def load_policy(self, path: Path) -> None:
        load_model_weights(self.actor, path)
