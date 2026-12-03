"""Training loop: collect with the batched env, update the agent, evaluate, checkpoint.

A run folder holds everything about one training run:

    settings.json   the TrainSettings it was started with
    train.csv       training progress every `log_every` transitions
    eval.csv        evaluation results
    best.keras      policy with the best evaluation score so far
    checkpoint/     latest resumable state (agent, replay buffer, counters)

A new run can start from the networks of another (`init_from`), say a trained racer that is
to learn a new goal such as comfort, instead of from scratch.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from sdc.agents.base import Agent, Transitions
from sdc.agents.ddqn import DDQN, DDQNSettings
from sdc.agents.sac import SAC, SACSettings
from sdc.paths import runs_dir, tracks_dir
from sdc.settings import Settings, SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv, End, EnvSettings
from sdc.sim.safety import SafetySettings, guard
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackGenSettings, TrackPool, mix_weights
from sdc.training import scenarios
from sdc.training.context import Curriculum, GeneralistSettings
from sdc.training.demos import load_demos
from sdc.training.explore import ExploreSettings
from sdc.training.library import EvalRecorder
from sdc.training.scenarios import ScenarioSettings

log = logging.getLogger(__name__)

Report = Callable[[str, dict[str, Any]], None]


class Throttle:
    """Holds a loop of fixed simulated steps to `speed` times real time (0 = don't wait)."""

    BEHIND = 0.5  # seconds; further behind than this we start counting again, no catch-up burst

    def __init__(self, step_seconds: float) -> None:
        self.step = step_seconds
        self.speed = 0.0
        self.start, self.simulated = 0.0, 0.0

    def wait(self, speed: float, sleep: Callable[[float], None] = time.sleep) -> None:
        now = time.perf_counter()
        if speed <= 0:
            self.speed = 0.0
            return
        if speed != self.speed:
            self.speed, self.start, self.simulated = speed, now, 0.0
        self.simulated += self.step
        ahead = self.start + self.simulated / speed - now
        if ahead > 0:
            sleep(ahead)
        elif ahead < -self.BEHIND:
            self.start, self.simulated = now, 0.0


@dataclass(frozen=True)
class JaxSettings(Settings):
    """Training on the GPU from end to end (src/sdc/jax), SAC only."""

    SCHEMA: ClassVar[int] = 1

    cars: int = 1024
    steps_per_call: int = 16  # env steps compiled into one call, followed by their updates
    # the learning rate at the end of the run, reached on a cosine from sac.learning_rate;
    # None keeps it constant. Late in long runs a high rate keeps pushing speed up and
    # crashes follow, so it settles what was learnt instead
    final_learning_rate: float | None = None

    def validate(self) -> None:
        if self.cars < 1 or self.steps_per_call < 1:
            raise SettingsError("jax: cars and steps_per_call must be positive")
        if self.final_learning_rate is not None and self.final_learning_rate <= 0:
            raise SettingsError("jax: final_learning_rate must be positive")


@dataclass(frozen=True)
class TrainSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    transitions: int = 1_000_000
    seed: int = 0
    car: str = "red"
    train_tracks: int = 32
    eval_tracks: int = 4  # generated with a different seed, never trained on
    eval_cars: int = 4  # per evaluation track, random start points and directions
    eval_every: int = 50_000
    # length of an evaluation drive; None = the training episodes'. Longer than those, laps
    # measure endurance instead of hitting the ceiling of speed x episode length
    eval_seconds: float | None = None
    # the safety brake (sim/safety.py) between the policy and the car, in training and
    # evaluation alike, so the policy learns to drive inside it; None = off
    safety: SafetySettings | None = None
    checkpoint_every: int = 100_000
    log_every: int = 10_000
    keep_replay: bool = True  # include the replay buffer in checkpoints
    keep_episodes: bool = True  # save every evaluation's drives for the library
    demos: tuple[str, ...] = ()  # recorded drives (see training/demos.py) put in replay first
    # saved tracks (names in the tracks folder, or paths) trained on with the generated ones;
    # with train_tracks 0, only these
    track_files: tuple[str, ...] = ()
    # ddqn: 30 discrete actions; sac: continuous controls, the main driver from Phase 6 on
    algorithm: Literal["ddqn", "sac"] = "ddqn"
    # set: train on the GPU with the JAX simulator and SAC (pip install sdc[jax])
    jax: JaxSettings | None = None
    env: EnvSettings = field(default_factory=EnvSettings)
    agent: DDQNSettings = field(default_factory=DDQNSettings)
    sac: SACSettings = field(default_factory=SACSettings)
    tracks: TrackGenSettings = field(default_factory=TrackGenSettings)
    # one model for many settings (training/context.py); off: everything as in `env`
    generalist: GeneralistSettings = field(default_factory=GeneralistSettings)
    # a run in the library whose networks (actor, critics, targets, alpha; not its counters or
    # replay) a new run starts from: its checkpoint, or just best.keras's actor without one.
    # Older, narrower networks get zero weights for the context columns added since
    init_from: str | None = None
    # a scenario library mixed into the training tracks, and evaluated on (scenarios.csv)
    scenarios: ScenarioSettings = field(default_factory=ScenarioSettings)
    # where episodes start: scenarios by learnability, archived states (JAX trainer only)
    explore: ExploreSettings = field(default_factory=ExploreSettings)

    def validate(self) -> None:
        if min(self.transitions, self.eval_tracks, self.eval_cars) < 1:
            raise SettingsError("transitions, eval_tracks and eval_cars must be positive")
        if self.eval_seconds is not None and self.eval_seconds <= 0:
            raise SettingsError("eval_seconds must be positive")
        if self.train_tracks < 0 or (
            self.train_tracks + len(self.track_files) < 1 and not self.scenarios.enabled
        ):
            raise SettingsError("need at least one training track")
        if min(self.eval_every, self.checkpoint_every, self.log_every) < 1:
            raise SettingsError("intervals must be positive")
        self.env.rewards.check_discount(self.learner.gamma)
        if self.init_from is not None and not self.init_from.strip():
            raise SettingsError("init_from must name a run")
        if self.explore.active and self.jax is None:
            raise SettingsError("explore: only the JAX trainer has learnability and archives")
        if self.explore.learnability and not self.scenarios.enabled:
            raise SettingsError("explore: learnability weighs scenarios; set scenarios.library")

    @property
    def learner(self) -> DDQNSettings | SACSettings:
        """The settings of the agent this run trains."""
        return self.sac if self.algorithm == "sac" else self.agent


def track_file(name: str) -> Path:
    """A saved track by its name in the tracks folder, or a path to one."""
    path = Path(name)
    return path if path.suffix == ".json" else tracks_dir() / f"{name}.track.json"


@dataclass
class EvalResult:
    laps: float  # mean laps (progress / track length) per episode, the score
    crash_rate: float
    mean_return: float
    mean_speed: float  # m/s along the track
    # comfort: the mean g the passengers feel, and how much the controls move per second
    mean_g: float = 0.0
    jerk: float = 0.0

    def as_row(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def training_pool(s: TrainSettings, drawn: list[Track]) -> tuple[TrackPool, list[Track]]:
    """The tracks a run trains on (generated, drawn, then library scenarios drawn
    `scenarios.share` of the time) and the held-out scenarios it is evaluated on."""
    train, held = scenarios.load(s.scenarios, s.seed)
    pool = TrackPool(s.train_tracks, seed=s.seed, settings=s.tracks, extra=drawn + train)
    if train:
        pool.weights = mix_weights(len(pool) - len(train), len(train), s.scenarios.share)
        log.info("training on %d scenarios, %d held out", len(train), len(held))
    return pool, held


def init_run(name: str) -> Path:
    """The run folder `init_from` names, checked to hold something to start from."""
    folder = runs_dir() / name
    if not (folder / "checkpoint").is_dir() and not (folder / "best.keras").exists():
        raise SettingsError(f"init_from: no run {name!r} with a checkpoint or best.keras")
    return folder


def warm_start(agent: DDQN | SAC, name: str) -> None:
    """Start `agent` from the networks of the run `name`: its checkpoint, else its best
    actor. Counters, optimiser state and replay start fresh."""
    folder = init_run(name)
    saved = "actor.weights.h5" if isinstance(agent, SAC) else "online.weights.h5"
    if (folder / "checkpoint" / saved).exists():
        agent.warm_start(folder / "checkpoint")
        log.info("starting from the checkpoint of %s", name)
    elif (folder / "best.keras").exists():
        agent.load_policy(folder / "best.keras")
        log.info("starting from the best policy of %s", name)
    else:
        raise SettingsError(f"init_from: {name!r} has no {agent.__class__.__name__} to start from")


def make_agent(s: TrainSettings, obs_size: int, context_size: int) -> DDQN | SAC:
    if s.algorithm == "sac":
        return SAC(obs_size, context_size, s.sac, s.seed)
    return DDQN(obs_size, context_size, len(DISCRETE_ACTIONS), s.agent, s.seed)


def evaluate(
    agent: Agent,
    car: Car,
    tracks: list[Track],
    settings: EnvSettings,
    cars: int,
    seed: int,
    stop: Callable[[], bool] = lambda: False,
    recorder: EvalRecorder | None = None,
    safety: SafetySettings | None = None,
) -> EvalResult | None:
    """One deterministic episode per car on every track, same starts every time.
    None if `stop()` turned true before it finished."""
    env = BatchedEnv(car, tracks[0], settings.replace(cars=cars), seed=seed)
    laps, crashes, returns, speeds, gs, jerks = [], [], [], [], [], []
    for k, track in enumerate(tracks):
        obs = env.reset(seed=seed + k, track=track)
        total, felt, moved = np.zeros(cars), np.zeros(cars), np.zeros(cars)
        finished = np.zeros(cars, dtype=bool)
        track_laps, ends = np.zeros(cars), [""] * cars
        if recorder is not None:
            recorder.start(track)
        while not finished.all():
            if stop():
                return None
            controls = agent.env_actions(agent.act(obs, env.context, deterministic=True))
            if safety is not None:
                controls = guard(env, controls, safety)[0]
            if recorder is not None:
                recorder.record(env, controls, ~finished)
            out = env.step(controls)
            total += np.where(finished, 0, out.reward)
            felt += np.where(finished, 0, out.terms[:, rewards.G_FORCE])
            moved += np.where(finished, 0, out.terms[:, rewards.JERK])
            done = (out.terminated | out.truncated) & ~finished
            for i in np.flatnonzero(done):
                laps.append(out.episode_progress[i] / track.length)
                track_laps[i], ends[i] = laps[-1], End(int(out.end[i])).name.lower()
                crashes.append(out.end[i] in (End.CRASH, End.SPIN, End.STALL))
                returns.append(total[i])
                seconds = out.episode_steps[i] * env.agent_dt
                speeds.append(out.episode_progress[i] / seconds)
                gs.append(felt[i] / seconds)
                jerks.append(moved[i] / seconds)
            finished |= done
            obs = out.obs
        if recorder is not None:
            recorder.finish(list(track_laps), ends)
    return EvalResult(
        float(np.mean(laps)),
        float(np.mean(crashes)),
        float(np.mean(returns)),
        float(np.mean(speeds)),
        float(np.mean(gs)),
        float(np.mean(jerks)),
    )


class Trainer:
    def __init__(self, folder: Path, settings: TrainSettings | None = None) -> None:
        """Start a new run in `folder`, or resume the one already there."""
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

        self.car = Car.builtin(s.car)
        drawn = [Track.load(str(track_file(name))) for name in s.track_files]
        self.pool, self.held_out = training_pool(s, drawn)
        self.eval_tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
        self.env = BatchedEnv(self.car, self.pool, s.env, seed=s.seed)
        self.agent = make_agent(s, self.env.obs_size, self.env.context_size)
        weights = s.env.rewards.vector()
        self.weights = lambda n: np.tile(weights, (n, 1))
        self.curriculum: Curriculum | None = None
        if s.generalist.enabled:
            curriculum = Curriculum(s.generalist, s.env.rewards, s.env.drift, s.learner.gamma)
            self.curriculum = curriculum
            self.env.sampler = curriculum.episode
            relabel_rng = np.random.default_rng(s.seed + 20_000)
            self.weights = lambda n: curriculum.relabel(relabel_rng, n)
        self.best = -np.inf
        self.episodes = 0
        self.report: Report = lambda kind, data: None
        self.next_eval = s.eval_every
        self.next_checkpoint = s.checkpoint_every
        self.next_log = s.log_every
        if not (folder / "checkpoint").exists() and (folder / "checkpoint.old").exists():
            (folder / "checkpoint.old").rename(folder / "checkpoint")  # crashed mid-swap
        if (folder / "checkpoint" / "trainer.json").exists():
            self._resume()  # the demos are in the saved replay already, or were dropped with it
            return
        if s.init_from is not None:
            warm_start(self.agent, s.init_from)
        if s.demos:
            demos = load_demos(s.demos, self.env.obs_size, self.env.context_size)
            self.agent.add_demos(demos)
            log.info("added %d demonstration steps", len(demos.action))

    @property
    def transitions(self) -> int:
        return self.agent.transitions

    @property
    def exploration(self) -> float:
        """DDQN's epsilon; SAC explores through its own randomness, shown as 0."""
        return self.agent.epsilon if isinstance(self.agent, DDQN) else 0.0

    def run(
        self,
        stop: Callable[[], bool] = lambda: False,
        report: Report | None = None,
        pace: Callable[[], float] | None = None,
    ) -> None:
        """Train until `transitions` or `stop()`.

        `report(kind, data)` gets "start", "track" (when the env moves to another track),
        "frame" (where the cars are), "log", "eval" and "done". `pace()` returns how many times
        real time to run at, 0 for flat out; the UI uses both to watch training live.
        """
        s = self.settings
        self.report = report or (lambda kind, data: None)
        obs = self.env.reset()
        context = self.env.context
        update_debt = 0.0
        episode_return = np.zeros(self.env.n)
        recent: dict[str, list[float]] = {"return": [], "laps": [], "crash": []}
        stats = dict.fromkeys(self.agent.STATS, float("nan"))
        started, started_at = time.perf_counter(), self.transitions
        lidar = self.env.lidar
        self.report("start", {"angles": lidar.angles, "mount": lidar.mount, "goal": s.transitions})
        shown_track: Track | None = None
        throttle = Throttle(self.env.agent_dt)
        last_frame = 0.0

        while self.transitions < s.transitions and not stop():
            action = self.agent.act(obs, context)
            controls = self.agent.env_actions(action)
            if s.safety is not None:
                controls = guard(self.env, controls, s.safety)[0]
            out = self.env.step(controls)
            speed = pace() if pace is not None else 0.0
            if self.env.track is not shown_track:
                shown_track = self.env.track
                self.report("track", {"spec": shown_track.spec})
            if report is not None and (speed > 0 or time.perf_counter() - last_frame > 0.1):
                self.report("frame", self._frame())
                last_frame = time.perf_counter()
            throttle.wait(speed)
            done = out.terminated | out.truncated
            next_obs = np.where(done[:, None], out.final_obs, out.obs)
            self.agent.add(
                Transitions(
                    obs, context, action, out.terms, next_obs, out.terminated, out.truncated
                )
            )
            obs = out.obs
            if done.any():
                context = self.env.context  # a new episode may drive with other settings

            episode_return += out.reward
            self.episodes += int(done.sum())
            for i in np.flatnonzero(done):
                recent["return"].append(episode_return[i])
                recent["laps"].append(out.episode_progress[i] / self.env.track.length)
                recent["crash"].append(float(out.end[i] in (End.CRASH, End.SPIN, End.STALL)))
            episode_return[done] = 0.0

            if self.agent.ready():
                update_debt += self.env.n * s.learner.replay_ratio
                if update_debt >= 1:
                    steps = int(update_debt)
                    stats = self.agent.update(self.weights, steps)
                    update_debt -= steps

            if self.transitions >= self.next_log:
                elapsed = time.perf_counter() - started
                row = {
                    "transitions": self.transitions,
                    "updates": self.agent.updates,
                    **({"stage": self.curriculum.stage} if self.curriculum else {}),
                    "epsilon": round(self.exploration, 4),
                    "per_second": round((self.transitions - started_at) / elapsed),
                    "episodes": self.episodes,
                    **{k: round(float(np.mean(v)), 4) if v else "" for k, v in recent.items()},
                    **{k: round(v, 4) for k, v in stats.items()},
                }
                self._write("train.csv", row)
                self.report("log", row)
                log.info(" ".join(f"{k}={v}" for k, v in row.items()))
                recent = {k: [] for k in recent}
                self.next_log += s.log_every

            if self.transitions >= self.next_eval:
                if self._evaluate(stop) is None:
                    break  # stopped mid-evaluation: it's redone here after a resume
                self.next_eval += s.eval_every
                obs = self.env.reset()  # the next track from the pool
                episode_return[:] = 0.0

            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                self.next_checkpoint += s.checkpoint_every

        self.checkpoint()
        self.report("done", {"transitions": self.transitions})

    def _frame(self) -> dict[str, Any]:
        st, env = self.env.state, self.env
        return {
            "x": st.x.copy(),
            "y": st.y.copy(),
            "yaw": st.yaw.copy(),
            "vx": st.vx.copy(),
            "scan": env.scan.astype(np.float32),
            "laps": env.travelled / env.track.length,
            "transitions": self.transitions,
            "episodes": self.episodes,
            "epsilon": self.exploration,
        }

    def _evaluate(self, stop: Callable[[], bool] = lambda: False) -> EvalResult | None:
        s = self.settings
        recorder = EvalRecorder() if s.keep_episodes else None
        env = s.env if s.eval_seconds is None else s.env.replace(episode_seconds=s.eval_seconds)
        result = evaluate(
            self.agent,
            self.car,
            self.eval_tracks,
            env,
            s.eval_cars,
            s.seed,
            stop,
            recorder,
            s.safety,
        )
        if result is None:
            return None  # stopped halfway; it runs again at the same point after a resume
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{self.transitions}.npz")
        row = {"transitions": self.transitions, **result.as_row()}
        self._write("eval.csv", row)
        log.info("eval at %d: %s", self.transitions, result.as_row())
        if self.held_out:
            self._write_scenarios(
                scenarios.evaluate(self.agent, self.car, self.held_out, env, s.eval_cars, s.seed)
            )
        if result.laps > self.best:
            self.best = result.laps
            self.agent.save_policy(self.folder / "best.keras")
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)
        self.report("eval", {**row, "best": self.best})
        return result

    def checkpoint(self) -> None:
        """Save everything needed to resume. Written beside the old checkpoint and swapped in
        at the end, so a crash halfway (out of memory, window closed) never leaves a broken one.
        """
        final, new, old = (
            self.folder / n for n in ("checkpoint", "checkpoint.new", "checkpoint.old")
        )
        shutil.rmtree(new, ignore_errors=True)
        folder = new
        self.agent.save_state(folder, replay=self.settings.keep_replay)
        state: dict[str, Any] = {
            "best": self.best,
            "episodes": self.episodes,
            "next_eval": self.next_eval,
            "next_checkpoint": self.next_checkpoint,
            "next_log": self.next_log,
            "env_rng": self.env.rng.bit_generator.state,
        }
        if self.curriculum is not None:
            state["stage"] = self.curriculum.stage
        (folder / "trainer.json").write_text(json.dumps(state))
        # Windows can't rename over a folder, so: current -> old, new -> current, drop old
        if final.exists():
            shutil.rmtree(old, ignore_errors=True)
            final.rename(old)
        new.rename(final)
        shutil.rmtree(old, ignore_errors=True)

    def _resume(self) -> None:
        folder = self.folder / "checkpoint"
        self.agent.load_state(folder)
        state = json.loads((folder / "trainer.json").read_text())
        self.best = state["best"]
        self.episodes = state.get("episodes", 0)  # runs saved before this was kept
        self.next_eval = state["next_eval"]
        self.next_checkpoint = state["next_checkpoint"]
        self.next_log = state["next_log"]
        self.env.rng.bit_generator.state = state["env_rng"]
        if self.curriculum is not None:
            self.curriculum.stage = state.get("stage", self.curriculum.stage)
        log.info("resumed %s at %d transitions", self.folder, self.transitions)

    def _write_scenarios(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self._write("scenarios.csv", {"transitions": self.transitions, **row})

    def _write(self, name: str, row: dict[str, Any]) -> None:
        path = self.folder / name
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
