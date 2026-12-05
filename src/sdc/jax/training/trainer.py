"""Training with everything on the GPU: thousands of cars and SAC compiled into one call.

Each call drives every car `steps_per_call` steps, stores them in a replay buffer that never
leaves the device, then makes that many transitions' worth of updates. Only logs,
evaluations and checkpoints come back to the host. Evaluation runs the exported actor on the
NumPy env, so a JAX-trained policy is scored by the reference simulator, the way every other
run is, and its run folder is like any other (`best.keras`, `eval.csv`, `train.csv`).

Checkpoints from before reward terms were added (a narrower context) resume with zero weights
for the new context columns, and `init_from` starts a new run from another one's networks,
saved by this trainer or by the Keras one.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from sdc.agents import sac as keras_sac
from sdc.agents.nets import fit, widen_rows
from sdc.jax.agents.sac import SAC, Batch, State, from_keras, keras_weights
from sdc.jax.sim import JaxEnv
from sdc.jax.training import archive, generalist
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import End
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackPool
from sdc.training import evolve, scenarios
from sdc.training.context import Curriculum
from sdc.training.explore import learnability_weights
from sdc.training.library import EvalRecorder
from sdc.training.trainer import TrainSettings, evaluate, init_run, track_file, training_pool

log = logging.getLogger(__name__)


class Replay:
    """Ring buffer on the device. Each row keeps the reward weights it was driven with, from
    which `JaxEnv.contexts` rebuilds its context (the rest of it is the same for every car)."""

    @staticmethod
    def empty(capacity: int, obs: int) -> dict[str, jax.Array]:
        return {
            "obs": jnp.zeros((capacity, obs), jnp.float32),
            "next_obs": jnp.zeros((capacity, obs), jnp.float32),
            "action": jnp.zeros((capacity, 3), jnp.float32),
            "terms": jnp.zeros((capacity, len(rewards.TERMS)), jnp.float32),
            "weights": jnp.zeros((capacity, len(rewards.TERMS)), jnp.float32),
            "terminated": jnp.zeros(capacity, jnp.float32),
        }


# `Cars` fields newer than some checkpoints, oldest first: a checkpoint missing k fields
# lacks the last k
NEWER_CARS = ("history", "seen", "discs", "disc_v", "disc_pause", "crowd", "gate_phase")


def widened(saved: list[np.ndarray], like: Any) -> list[np.ndarray]:
    """Checkpoint leaves for the tree `like`. The agent's first-layer kernels, and their Adam
    moments, from before reward terms were added get zero rows for the new context columns:
    at the end of the actor's inputs, before the action in the critics'."""
    paths = jax.tree_util.tree_flatten_with_path(like)[0]
    missing = len(paths) - len(saved)
    if not 0 <= missing <= len(NEWER_CARS):
        raise SettingsError(f"a checkpoint of {len(saved)} arrays doesn't fit {len(paths)}")
    # cars' fields added since the checkpoint was saved start empty
    absent = NEWER_CARS[len(NEWER_CARS) - missing :]
    saved = list(saved)
    for i, (path, leaf) in enumerate(paths):
        if any(jax.tree_util.keystr(path).endswith("." + f) for f in absent):
            saved.insert(i, np.zeros(leaf.shape, leaf.dtype))
    if len(saved) != len(paths):
        raise SettingsError(
            f"a checkpoint of {len(saved) - missing} arrays doesn't fit {len(paths)}"
        )
    out = []
    for (path, leaf), array in zip(paths, saved, strict=True):
        key = jax.tree_util.keystr(path)
        if array.shape != leaf.shape and key.startswith("['sac']"):
            critic = ".critic" in key or ".target" in key
            array = widen_rows(array, leaf.shape[0], keras_sac.CONTROLS if critic else 0)
        out.append(array)
    return out


class JaxTrainer:
    def __init__(self, folder: Path, settings: TrainSettings | None = None) -> None:
        self.folder = folder
        saved = folder / "settings.json"
        if saved.exists():
            self.settings = s = TrainSettings.load(saved)
            if settings is not None and settings != s:
                raise SettingsError(f"{folder} already holds a run with different settings")
        else:
            self.settings = s = settings or TrainSettings()
            folder.mkdir(parents=True, exist_ok=True)
            s.save(saved)
        if s.jax is None or s.algorithm != "sac":
            raise SettingsError("the JAX trainer trains SAC, with `jax` settings")
        if s.safety is not None or s.demos:
            raise SettingsError("the JAX trainer has no safety layer or demos yet")
        jx = s.jax
        self.car = Car.builtin(s.car)
        drawn = [Track.load(str(track_file(name))) for name in s.track_files]
        pool, self.held_out = training_pool(s, drawn)
        self.eval_tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
        weights = None if pool.weights is None else list(pool.weights)
        self.env = env = JaxEnv(self.car, pool.tracks, s.env, jx.cars, weights)
        self.tracks, self.track_weights = list(pool.tracks), weights
        self.next_evolve = s.explore.evolve_every
        self.generations = 0
        # learnability reweighs the scenarios within their share of the pool
        self.pool_weights = np.full(len(pool), 1 / len(pool))
        if pool.weights is not None:
            self.pool_weights = pool.weights
        self.scenario = np.array([t.scenario is not None for t in pool.tracks])
        decay = round(max(s.transitions - s.sac.learning_starts, 0) * s.sac.replay_ratio)
        self.sac = SAC(env.obs_size + env.context_size, s.sac, jx.final_learning_rate, decay)
        # plays the exported actor in evaluations, and saves it as best.keras; on the CPU,
        # so TensorFlow doesn't take the GPU memory JAX has reserved
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        self.player = keras_sac.SAC(
            env.obs_size, env.context_size, s.sac.replace(batch_size=1, replay_size=1)
        )
        self.updates_per_call = max(1, round(jx.cars * jx.steps_per_call * s.sac.replay_ratio))
        self.transitions = self.updates = self.episodes = 0
        self.best = self.best_scenarios = -np.inf
        self.next_reweight = s.explore.reweight_every
        self.next_eval, self.next_checkpoint = s.eval_every, s.checkpoint_every
        self.next_log = s.log_every
        key = jax.random.key(s.seed)
        cars, obs = env.reset(key)
        # a generalist draws each car's reward weights as its episode starts (see generalist.py)
        self.curriculum: Curriculum | None = None
        self.base = jnp.asarray(s.env.rewards.vector(), jnp.float32)
        extra: dict[str, Any] = {}
        if s.generalist.enabled:
            self.curriculum = Curriculum(s.generalist, s.env.rewards, s.env.drift, s.sac.gamma)
            self.curriculum.stage = stage = generalist.jax_stage(self.curriculum.stage)
            extra = {
                "stage": jnp.asarray(stage, jnp.int32),
                "weights": self._episode_weights(stage, jax.random.fold_in(key, 3)),
            }
        self.carry = {
            "cars": cars,
            "obs": obs,
            "ret": jnp.zeros(jx.cars),
            "sac": self.sac.init(jax.random.fold_in(key, 1)),
            "replay": Replay.empty(s.sac.replay_size, env.obs_size),
            "next": jnp.zeros((), jnp.int32),
            "size": jnp.zeros((), jnp.int32),
            "key": jax.random.fold_in(key, 2),
            **extra,
            **self._explore_carry(cars),
        }
        self._call = jax.jit(self._iteration, donate_argnums=0)
        if (folder / "checkpoint" / "trainer.json").exists():
            self._resume()
            if self.curriculum is not None:
                self.curriculum.stage = int(self.carry["stage"])
        elif s.init_from is not None:
            self._warm_start(s.init_from)

    def _explore_carry(self, cars: Any) -> dict[str, Any]:
        """What learnability and the archive keep in the carry; nothing when they are off."""
        ex, out = self.settings.explore, dict[str, Any]()
        if ex.learnability:
            out["success"] = jnp.full(len(self.scenario), 0.5)
            out["logits"] = jnp.log(jnp.asarray(self.pool_weights, jnp.float32))
        if ex.archive:
            out["archive"] = archive.empty(ex, cars, len(self.scenario))
        return out

    def _episode_weights(self, stage: jax.Array | int, key: jax.Array) -> jax.Array:
        """Reward weights for every car starting an episode at a curriculum stage, (cars, T);
        the run's own until weights are sampled."""
        n = self.env.n
        base = jnp.broadcast_to(self.base, (n, self.base.shape[0]))
        if self.curriculum is None:
            return base
        s = self.settings
        drawn = generalist.sample_weights(s.generalist, s.sac.gamma, key, n)
        return jnp.where(jnp.asarray(stage) >= generalist.SAMPLED, drawn, base)

    # --- the compiled part ---

    def _iteration(self, carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
        """`steps_per_call` env steps, then their updates. Returns the new carry and sums of
        (episodes, laps, crashes, returns, loss, q, entropy) for the log."""
        s, env, sac, ex = self.settings, self.env, self.sac, self.settings.explore
        n, capacity, batch = env.n, s.sac.replay_size, s.sac.batch_size
        ready_at = max(s.sac.learning_starts, batch)
        base = jnp.broadcast_to(self.base, (n, self.base.shape[0]))
        stage = carry.get("stage", jnp.zeros((), jnp.int32))
        relabelling = (stage >= generalist.SAMPLED) & (s.generalist.relabel_share > 0)

        def drive(carry: dict[str, Any], _: None) -> tuple[dict[str, Any], jax.Array]:
            key, k1, k2, k3, k4 = jax.random.split(carry["key"], 5)
            obs = carry["obs"]
            weights = carry.get("weights", base)
            x = jnp.concatenate([obs, env.contexts(weights)], axis=1)
            ready = carry["size"] >= ready_at
            a = jnp.where(
                ready,
                sac.policy(carry["sac"].actor, x, k1)[0],
                jax.random.uniform(k2, (n, 3), minval=-1.0, maxval=1.0),
            )
            hb = jnp.maximum(a[:, 2], 0) if s.sac.handbrake_rest == "off" else (a[:, 2] + 1) / 2
            restart = None
            if "archive" in carry:
                states, use, slot = archive.draw(ex, carry["archive"], jax.random.fold_in(k4, 7))
                restart = (states, use)
            before = carry["cars"]
            cars, out = env.step(before, a.at[:, 2].set(hb), k3, carry.get("logits"), restart)
            done = out.terminated | out.truncated
            rows = (carry["next"] + jnp.arange(n)) % capacity
            replay = carry["replay"]
            replay = {
                "obs": replay["obs"].at[rows].set(obs),
                "next_obs": replay["next_obs"]
                .at[rows]
                .set(jnp.where(done[:, None], out.final_obs, out.obs)),
                "action": replay["action"].at[rows].set(a),
                "terms": replay["terms"].at[rows].set(out.terms.astype(jnp.float32)),
                "weights": replay["weights"].at[rows].set(weights),
                "terminated": replay["terminated"].at[rows].set(out.terminated),
            }
            ret = carry["ret"] + generalist.combine(out.terms, weights)
            crashed = (out.end == End.CRASH) | (out.end == End.SPIN) | (out.end == End.STALL)
            stats = jnp.stack(
                [
                    done.sum(),
                    jnp.where(done, out.episode_laps, 0.0).sum(),
                    (crashed & done).sum(),
                    jnp.where(done, ret, 0.0).sum(),
                ]
            )
            carry = {
                **carry,
                "cars": cars,
                "obs": out.obs,
                "ret": jnp.where(done, 0.0, ret),
                "replay": replay,
                "next": (carry["next"] + n) % capacity,
                "size": jnp.minimum(carry["size"] + n, capacity),
                "key": key,
            }
            # an episode succeeds if it times out or covers success_laps (training/explore.py)
            success = (out.end == End.TIME) | (out.episode_laps >= ex.success_laps)
            placed = done  # episodes from the track's own start
            if "archive" in carry:
                placed = done & (carry["archive"].origin < 0)
                carry["archive"] = self._archive_step(
                    carry["archive"], cars, done, success, use, slot
                )
            if "success" in carry:  # counted on the track they drove
                carry["success"] = archive.ema(
                    carry["success"], before.track, placed, success, ex.success_rate
                )
            if "weights" in carry:  # cars starting over draw their next episode's weights
                fresh = self._episode_weights(stage, k4)
                carry["weights"] = jnp.where(done[:, None], fresh, weights)
            return carry, stats

        steps = s.jax.steps_per_call  # type: ignore[union-attr]
        carry, driven = jax.lax.scan(drive, carry, None, steps)

        def learn(state_key: tuple[Any, jax.Array], _: None) -> tuple[Any, jax.Array]:
            state, key = state_key
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            i = jax.random.randint(k1, (batch,), 0, carry["size"])
            r = carry["replay"]
            # a share of the rows learn under fresh weights (Curriculum.relabel); NaN keeps
            # the ones they were driven with
            g = s.generalist
            fresh = relabelling & (jax.random.uniform(k3, (batch,)) < g.relabel_share)
            drawn = generalist.sample_weights(g, s.sac.gamma, k4, batch)
            new = jnp.where(fresh[:, None], drawn, jnp.nan)
            reward, ctx = generalist.relabel(env.contexts(r["weights"][i]), r["terms"][i], new)
            b = Batch(
                jnp.concatenate([r["obs"][i], ctx], axis=1),
                r["action"][i],
                reward * s.sac.reward_scale,
                jnp.concatenate([r["next_obs"][i], ctx], axis=1),
                r["terminated"][i],
            )
            state, stats = sac.update(state, b, k2)
            return (state, key), stats

        def train(carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
            (state, key), stats = jax.lax.scan(
                learn, (carry["sac"], carry["key"]), None, self.updates_per_call
            )
            return {**carry, "sac": state, "key": key}, stats.mean(axis=0)

        def wait(carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
            return carry, jnp.full(3, jnp.nan)

        carry, learned = jax.lax.cond(carry["size"] >= ready_at, train, wait, carry)
        return carry, jnp.concatenate([driven.sum(axis=0), learned])

    def _archive_step(
        self,
        a: archive.Archive,
        cars: Any,
        done: jax.Array,
        success: jax.Array,
        use: jax.Array,
        slot: jax.Array,
    ) -> archive.Archive:
        """The archive after a step: the success of the episodes that ended from its states,
        where the new ones start from, and the live cars' cells."""
        ex = self.settings.explore
        p = archive.ema(a.p, a.origin, done & (a.origin >= 0), success, ex.success_rate)
        origin = jnp.where(done, jnp.where(use, slot, -1), a.origin)
        a = a._replace(p=p, origin=origin)
        return archive.keep(ex, a, cars, archive.cells(ex, self.env.tracks, cars), ~done)

    # --- the loop ---

    def run(self) -> None:
        s = self.settings
        per_call = self.env.n * s.jax.steps_per_call  # type: ignore[union-attr]
        sums, started, started_at = np.zeros(4), time.perf_counter(), self.transitions
        learned = np.full(3, np.nan)
        while self.transitions < s.transitions:
            self.carry, out = self._call(self.carry)
            out = np.asarray(out)
            sums += out[:4]
            if not np.isnan(out[4]):
                learned = out[4:]
                self.updates += self.updates_per_call
            if s.explore.learnability and self.updates >= self.next_reweight:
                self._reweight()
                while self.next_reweight <= self.updates:
                    self.next_reweight += s.explore.reweight_every
            self.transitions += per_call
            self.episodes += int(out[0])
            if s.explore.evolve_every and self.transitions >= self.next_evolve:
                self._evolve()
                while self.next_evolve <= self.transitions:
                    self.next_evolve += s.explore.evolve_every
            if self.transitions >= self.next_log:
                ended = max(sums[0], 1)
                alpha = float(jnp.exp(self.carry["sac"].log_alpha))
                row = {
                    "transitions": self.transitions,
                    "updates": self.updates,
                    **({"stage": self.curriculum.stage} if self.curriculum else {}),
                    "epsilon": 0.0,
                    "per_second": round(
                        (self.transitions - started_at) / (time.perf_counter() - started)
                    ),
                    "episodes": self.episodes,
                    "return": round(sums[3] / ended, 4),
                    "laps": round(sums[1] / ended, 4),
                    "crash": round(sums[2] / ended, 4),
                    **{
                        k: round(float(v), 4)
                        for k, v in zip(("loss", "q", "entropy"), learned, strict=True)
                    },
                    "alpha": round(alpha, 4),
                    **self._explore_row(),
                    **self._crowd(sums[2] / ended),
                }
                self._write("train.csv", row)
                log.info(" ".join(f"{k}={v}" for k, v in row.items()))
                sums[:] = 0
                while self.next_log <= self.transitions:
                    self.next_log += s.log_every
            if self.transitions >= self.next_eval:
                self._evaluate()
                while self.next_eval <= self.transitions:
                    self.next_eval += s.eval_every
            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                while self.next_checkpoint <= self.transitions:
                    self.next_checkpoint += s.checkpoint_every
        self.checkpoint()

    def _crowd(self, crash: float) -> dict[str, float]:
        """The crowd curriculum (ObstacleSettings.crowd_start): raise the ceiling on the share
        of people while the training crash rate stays below `crowd_hold`. Its log column."""
        o = self.settings.env.obstacles
        if o.per_10m <= 0 or o.crowd_start >= 1:
            return {}
        cars = self.carry["cars"]
        level = float(cars.crowd[0])
        if crash < o.crowd_hold and level < 1:
            level = min(1.0, level + o.crowd_step)
            self.carry = {
                **self.carry,
                "cars": cars._replace(crowd=jnp.full_like(cars.crowd, level)),
            }
        return {"crowd": round(level, 3)}

    def _reweight(self) -> None:
        """Draw the scenarios by learnability from now on."""
        p = np.asarray(self.carry["success"])
        w = learnability_weights(self.pool_weights, self.scenario, p, self.settings.explore.floor)
        self.carry = {**self.carry, "logits": jnp.log(jnp.asarray(w, jnp.float32))}

    def _evolve(self) -> None:
        """Swap mastered scenarios for harder children of frontier ones (training/evolve.py),
        rebuild the env on the new tracks, and start the cars on them afresh."""
        s, ex = self.settings, self.settings.explore
        p = np.asarray(self.carry["success"])
        rng = np.random.default_rng([s.seed, self.generations])
        self.generations += 1
        mastered = float((p[self.scenario] > ex.evolve_mastered).mean())
        replaced = evolve.evolve(
            self.tracks, self.scenario, p, ex.evolve_mastered, ex.evolve_share, rng,
            f"g{self.generations}",
        )  # fmt: skip
        self._write(
            "evolve.csv",
            {
                "transitions": self.transitions,
                "generation": self.generations,
                "mastered": round(mastered, 4),
                "replaced": len(replaced),
                "success": round(float(p[self.scenario].mean()), 4),
            },
        )
        log.info("evolve: %d mastered scenarios replaced (%.0f%% mastered)", len(replaced),
                 100 * mastered)  # fmt: skip
        if not replaced:
            return
        self.env = env = JaxEnv(self.car, self.tracks, s.env, self.env.n, self.track_weights)
        self._call = jax.jit(self._iteration, donate_argnums=0)
        new = np.zeros(len(self.tracks), bool)
        new[replaced] = True
        success = jnp.where(jnp.asarray(new), 0.5, self.carry["success"])
        c = self.carry["cars"]
        on_new = jnp.asarray(new)[c.track]
        key = jax.random.fold_in(self.carry["key"], 10_000 + self.generations)
        k1, k2, k3 = jax.random.split(key, 3)
        fresh = env._place(c, on_new, k1, self.carry.get("logits"))
        fresh = fresh._replace(scan=env.lidar(fresh, k2))
        obs = env.observe(fresh, k3)
        self.carry = {
            **self.carry,
            "cars": fresh._replace(
                history=jnp.where(
                    on_new[:, None, None], env.remember(fresh, obs).history, fresh.history
                )
            ),
            "obs": jnp.where(on_new[:, None], obs, self.carry["obs"]),
            "ret": jnp.where(on_new, 0.0, self.carry["ret"]),
            "success": success,
        }

    def _explore_row(self) -> dict[str, Any]:
        """Log columns of learnability and the archive: the scenarios' mean success, the
        states archived and the cells any car has reached."""
        row: dict[str, Any] = {}
        if "success" in self.carry and self.scenario.any():
            p = np.asarray(self.carry["success"])[self.scenario]
            row["success"] = round(float(p.mean()), 4)
        if "archive" in self.carry:
            a = self.carry["archive"]
            row["archive"] = int((a.cell >= 0).sum())
            row["cells"] = int((a.visits > 0).sum())
        return row

    def _evaluate(self) -> None:
        s = self.settings
        self.player.actor.set_weights(keras_weights(self.carry["sac"].actor))
        recorder = EvalRecorder() if s.keep_episodes else None
        env = s.env if s.eval_seconds is None else s.env.replace(episode_seconds=s.eval_seconds)
        result = evaluate(
            self.player, self.car, self.eval_tracks, env, s.eval_cars, s.seed, recorder=recorder
        )
        assert result is not None  # nothing stops it
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{self.transitions}.npz")
        row = {"transitions": self.transitions, **result.as_row()}
        self._write("eval.csv", row)
        log.info("eval at %d: %s", self.transitions, result.as_row())
        if self.held_out:
            rows = scenarios.evaluate(
                self.player, self.car, self.held_out, env, s.eval_cars, s.seed
            )
            for r in rows:
                self._write("scenarios.csv", {"transitions": self.transitions, **r})
            # the policy best on the held-out scenarios: mean progress over their families
            score = float(np.mean([r["progress"] for r in rows if r["group"] == "family"]))
            if score > self.best_scenarios:
                self.best_scenarios = score
                self.player.save_policy(self.folder / "best_scenarios.keras")
                log.info("best on the held-out scenarios: %.4f m", score)
        if result.laps > self.best:
            self.best = result.laps
            self.player.save_policy(self.folder / "best.keras")
        # a generalist is scored at the run's own weights, like the Keras trainer's
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            self.curriculum.stage = generalist.jax_stage(self.curriculum.stage)
            self.carry = {**self.carry, "stage": jnp.asarray(self.curriculum.stage, jnp.int32)}
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)

    # --- saving ---

    def _saved(self) -> dict[str, Any]:
        """What a checkpoint keeps: the agent and the cars, not the replay buffer."""
        return {k: v for k, v in self.carry.items() if k != "replay"}

    def checkpoint(self) -> None:
        final, new, old = (
            self.folder / n for n in ("checkpoint", "checkpoint.new", "checkpoint.old")
        )
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        saved = self._saved()
        saved["key"] = jax.random.key_data(saved["key"])
        leaves = [np.asarray(v) for v in jax.tree.leaves(saved)]
        np.savez(new / "state.npz", *leaves)
        counters = {
            "transitions": self.transitions,
            "updates": self.updates,
            "episodes": self.episodes,
            "best": self.best,
            "best_scenarios": self.best_scenarios,
            "next_reweight": self.next_reweight,
            "next_eval": self.next_eval,
            "next_checkpoint": self.next_checkpoint,
            "next_log": self.next_log,
        }
        (new / "trainer.json").write_text(json.dumps(counters))
        if final.exists():
            shutil.rmtree(old, ignore_errors=True)
            final.rename(old)
        new.rename(final)
        shutil.rmtree(old, ignore_errors=True)

    def _resume(self) -> None:
        folder = self.folder / "checkpoint"
        like = self._saved()
        like["key"] = jax.random.key_data(like["key"])
        leaves = [jnp.asarray(a) for a in widened(self._leaves(folder), like)]
        loaded = jax.tree.unflatten(jax.tree.structure(like), leaves)
        loaded["key"] = jax.random.wrap_key_data(loaded["key"])
        # the replay starts empty again: it refills before learning resumes
        self.carry = {**self.carry, **loaded, "next": jnp.zeros((), jnp.int32),
                      "size": jnp.zeros((), jnp.int32)}  # fmt: skip
        counters = json.loads((folder / "trainer.json").read_text())
        for k, v in counters.items():
            setattr(self, k, v)
        log.info("resumed %s at %d transitions", self.folder, self.transitions)

    @staticmethod
    def _leaves(folder: Path) -> list[np.ndarray]:
        with np.load(folder / "state.npz") as data:
            return [data[f"arr_{i}"] for i in range(len(data.files))]

    def _warm_start(self, name: str) -> None:
        """The networks and alpha of the run `name` (this trainer's, or the Keras one's, or
        just its best actor), with fresh optimisers, counters and replay."""
        folder = init_run(name)
        st = cast(State, self.carry["sac"])
        checkpoint = folder / "checkpoint"
        if (checkpoint / "state.npz").exists():  # a JAX run; its cars may differ, not its agent
            like = self._saved()
            like["key"] = jax.random.key_data(like["key"])
            leaves = widened(self._leaves(checkpoint), like)
            source = jax.tree.unflatten(jax.tree.structure(like), leaves)["sac"]
            fresh = jax.tree.leaves((st.actor, st.critics, st.targets, st.log_alpha))
            saved = jax.tree.leaves(
                (source.actor, source.critics, source.targets, source.log_alpha)
            )
            weights = jax.tree.unflatten(
                jax.tree.structure((st.actor, st.critics, st.targets, st.log_alpha)),
                [jnp.asarray(a) for a in fit(saved, [np.asarray(f) for f in fresh])],
            )
            actor, critics, targets, log_alpha = weights
        elif (checkpoint / "actor.weights.h5").exists():  # a Keras SAC run
            player = self.player
            player.warm_start(checkpoint)
            actor = from_keras(player.actor.get_weights(), st.actor)
            critics = tuple(
                from_keras(n.get_weights(), p)
                for n, p in zip(player.critics, st.critics, strict=True)
            )
            targets = tuple(
                from_keras(n.get_weights(), p)
                for n, p in zip(player.targets, st.targets, strict=True)
            )
            log_alpha = jnp.asarray(player.log_alpha.numpy())
        elif (folder / "best.keras").exists():
            self.player.load_policy(folder / "best.keras")
            actor = from_keras(self.player.actor.get_weights(), st.actor)
            critics, targets, log_alpha = st.critics, st.targets, st.log_alpha
        else:
            raise SettingsError(f"init_from: {name!r} has no SAC to start from")
        self.carry["sac"] = st._replace(
            actor=actor, critics=critics, targets=targets, log_alpha=log_alpha
        )
        log.info("starting from the networks of %s", name)

    def _write(self, name: str, row: dict[str, Any]) -> None:
        path = self.folder / name
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
