# Handoff

Where the v2 rewrite stands and what to pick up next. `docs/DESIGN.md` is the spec; this is the
state of the work against it.

## Working with this user

- Never add a `Co-Authored-By` trailer to commits.
- Code should read as written by a person: short docstrings, comments only for a non-obvious why.
- Send screenshots or GIFs of anything visual, after each step, for feedback.
- Open a PR per piece of work, turn on Auto-fix for it, merge it once CI is green, and keep an
  eye on CI for `main` after merging. PR bodies end with the Claude Code line.
- Ask before choosing the server stack for Phase 8 (cloud); for now it's skipped.
- Long jobs (training, test suites, CI waits) go to the background; keep working meanwhile.
- When asked something, answer it directly first.

## Setup

```bash
uv python install 3.12          # Python 3.13+ isn't supported (TensorFlow)
uv sync
uv run pytest -q                # ~230 tests, ~3.5 min on the 4-core VPS
uv run sdc drive --cars 1       # the window (needs a display)
uv run sdc train NAME --settings FILE.json
```

`SDC_DATA_DIR` moves runs, tracks and demos away from the OS data folder; use it for
experiments so they don't mix with the user's own runs.

## Phases

| Phase | State |
|---|---|
| 0-2: legacy fixes, foundations, simulator | done |
| 3: DDQN + trainer | done; stable enough (below), churn remains |
| 4: interface | done: bottom menu, training from the UI, demos, chase camera, steering sliders |
| 5: track editor | done; 5b (train on drawn tracks) is in the PR that added this file |
| 6: drift physics + SAC | done: dynamic bicycle with Pacejka tyres, `algorithm: "sac"` in the trainer |
| 7: library | done: evaluation drives recorded, Library panel, `sdc runs/replay/import` |
| 8: cloud | step A built, and `sdc cloud --kaggle` runs it in one command (2 x T4); steps B (live) and C (relay) not started |
| JAX path | done: `src/sdc/jax` (sim, SAC, trainer) trains on the GPU; evaluation on the NumPy env |
| 9: generalist | done: per-episode drift and weights, relabelling, 3-stage curriculum; car profiles still fixed |
| 10: hardening | done: per-car physics, `randomise` (mass, grip, power, steering, LiDAR noise, delays); hardware run config |
| 11: ROS | later |

## Current work: training the drifter

The goal (the user's words): a professional drifter, fast and hungry for points, that uses
drifting as a racing technique. Everything the plan needs is built; what remains is training.

**Runs on the VPS** (`SDC_DATA_DIR=~/Self-Driving-Car/sdc-data-py312`, logs in `logs/`).
Stopped runs keep `best.keras` and their checkpoints and resume with the same command.

| run | what | state |
|---|---|---|
| `ddqn_2m` | DDQN, grip physics | done: best 3.57 laps at 1.4M, churn after |
| `sac_drift` | SAC drift, old physics (4.8 m/s motor) | stopped at 700k, ~3.45 |
| `sac_general` | generalist curriculum, old physics | stopped at 1.3M, 3.0-3.5 |
| `sac_drift_v2` | SAC drift, calibrated physics, patches | stopped at 1.1M: best 4.51 laps / 6.27 m/s at 900k |
| `sac_drifter` | same on the `drifter` car | stopped at ~1.2M: best 3.86 at 900k |
| `style_weight3`, `style_angle` | 400k drift-style tests on `drifter` | running (`experiments/drift`) |
| `sac_obstacles` | `sac_drift_v2` + obstacles, 500k | running (`experiments/safety`) |

**Lessons from the night of 2026-12-02** (read these before training more):

- **Laps had a ceiling.** Episodes are 60 s, so laps <= speed x 60 / track length: ~4.5 on
  the eval tracks at 6.3 m/s, 5.75 even at top speed. `sac_drift_v2` reached it with no
  crashes; in 10-minute drives the same model does 45 laps (15 of 16 without a crash). Use
  `eval_seconds` (longer eval drives) and read speed, not just laps. Training episodes stay
  60 s on purpose: more resets, more variety. Timeouts are stored as truncation (bootstrapped),
  so the 60 s doesn't teach the car the world ends.
- **It doesn't drift.** `experiments/drift/slides.py`: `sac_drift_v2` never passes 10° of rear
  slip; it races at the edge of grip. The drift reward (4-25° ramp, cap 1.5) doesn't buy real
  slides. The style tests try a higher weight and a 10-35° band. Race vs drift contest is the
  generalist's job: reward weights are inputs, so one model switches style.
- **Unexpected things aren't handled.** `experiments/safety`: obstacles the policy never saw
  crash it on ~100% of drives, and the safety brake alone doesn't help (it stops, can't go
  round, stalls). Avoidance has to be trained (`sac_obstacles`); the brake stays as a last
  resort. Moving obstacles would also need memory (stacked scans or a recurrent layer).
- **Shorter experiments.** 300-500k with eval every 50k answers a question in 1-2 hours;
  2M only for a final run.
- **Network.** 2 x 256 is enough for one skill (no plateau on the training tracks). If it caps
  with obstacles, try a 300k A/B at 2-3x width, and widen the trained model (Net2Net style)
  instead of restarting.

**Watching them.** `sdc runs` lists runs; `sdc replay sac_drift_v2` plays the best evaluation, and
the Library panel (6) steps through training. `sdc view sac_drift` drives with the run's own
car, physics and weights. `python experiments/generalist/style.py <run folder>` drives one
policy under five styles.

**DDQN, for the record.** Defaults are lr 1e-4, `reward_scale` 10 and `average_decay` 0.999
(rescored at 400k over 128 episodes: 2.91 laps mean over 3 seeds, against ~1.4 before). It
still churns: argmax over 30 near-duplicate actions flips between updates, and one wrong
action is a crash. SAC has no argmax and is the main driver from Phase 6 on.

**GPU training (JAX), added after the above.** `src/sdc/jax` mirrors the package
(`sim/{track,physics,collision,lidar,env}.py`, `agents/sac.py`, `training/trainer.py`) and
trains end to end on the GPU (`"jax": {...}` in settings). Evaluation exports the actor to
Keras and scores it on the NumPy env, so Kaggle-trained models work locally. On a Kaggle T4:
~4.5-7k transitions/s (sim alone ~465k steps/s) against ~150-280/s on the VPS. Details and
findings are in DESIGN 10.7; short version, on 10-minute runs (~2.5M transitions, 4 eval
tracks):

- Steadiest recipe: batch 1024, 1 update per 16 transitions.
- Drift reward peaked ~7.0 laps and then degraded with crashes. Race reward (progress 1,
  speed 0.5, time 0.05, crash 10, drift 0) reached 7.78 (lr 6e-4) / 7.86 (lr 3e-4), noisy.
- Race + `jax.final_learning_rate` (3e-4 -> 3e-5, cosine) held 0 crashes from ~1.3M on:
  best 7.54 / 7.72 laps over 2 seeds, 32 eval drives.
- Reference: ideal laps with the real motor curve ~8.23 on the eval tracks; a pro driver is
  90-95% of that (7.4-7.8).
- Recipe: `experiments/jax/race_gpu.json` (race + comfort, the default: mean best 7.99 laps over 3 seeds, best 8.21 ≈ the ideal 8.23); `race_disturbed.json` adds disturbances.

**Kaggle.** `sdc cloud experiments/jax/race_gpu.json experiments/jax/race_disturbed.json --run race --run disturbed --kaggle --wait`
pushes a hash-pinned worker as a Kaggle script, one run per GPU, live logs prefixed by run
name, `--seconds` as a safety stop with checkpoint, `--no-deps` install in ~10 s. It refuses
to push while that kernel is queued or running (never stack versions; the account allows 2
GPU sessions). `--wait` follows and imports the zips.

**Comfort.** Reward terms `jerk` and `g_force` (weight 0 by default) are appended to
`rewards.TERMS`; evaluation reports `mean_g` and `jerk`. Appending keeps the leading context
columns of older models. Loading/resuming them by zero-row widening is in progress on
another branch.

**Speed (CPU).** An update of batch 256 costs ~15 ms on one ARM core: real maths, not overhead
(fused multi-step updates gave ~15%, XLA nothing). SAC does three networks per update, so it
runs at ~150-280 transitions/s here depending on what else runs. A GPU should give roughly
8-10x on updates; beyond that the simulation has to move to the GPU too (JAX). The user's call
(the night of 2026-12-02): only consider the JAX rewrite if training needs much more than ~2M
transitions; Phase 8 (cloud) is skipped until then. (Superseded: the JAX path and Kaggle
are built, see above.)

**Next steps**

1. Read the results of `sac_drift` and `sac_general`; replay them (`sdc replay`).
2. If the drifter plateaus: raise the drift weight, or add a tuned `drift_reward.cap`; style.py
   shows whether the policy responds to the weights.
3. `experiments/hardening/sac_hardware.json` (hardware profile + randomisation) hasn't been
   run yet; it needs a free core.
4. Roadmap, in progress on other branches: generalist goal weights in JAX; warm start
   (`init_from`) with input widening; mid-run disturbances (pull, brake failure, sensitivity,
   hidden inputs) in both sims. LSTM memory after that.
5. Car profile randomisation for the generalist: the physics now takes per-car parameters
   (Phase 10), so `Curriculum.episode` could draw them too.

## Branches

- `main`: everything merged and green (Phases 6, 7, 9 and 10 merged on 2026-12-02).
- `phase-3/stable-training`: merged; `ddqn_2m` was started from it.
- `phase-3/stability`: soft target updates. Kept as a record only.

## Things that bite

- **Training from the UI uses the `spawn` start method** on every OS, so a script that starts
  it must keep its window imports under `if __name__ == "__main__"`.
- **Don't import TensorFlow in the UI process.** The viewer imports TensorFlow only when a
  policy is loaded; training runs in a child process and gets settings changes as `overrides`.
- **Checkpoints are swapped in whole** (`checkpoint.new` -> `checkpoint`), so killing a run
  never leaves a broken one. Stop training interrupts evaluation, and kills after 60 s.
- **Two physics models.** `drift: false` is the kinematic grip model; `drift: true` the
  dynamic bicycle (`step_drift`), which blends into the grip model below ~blend speed and in
  reverse, so parking and slow turns behave the same in both.
- **Per-car settings.** Each car has its own reward weights, drift mode, physics row,
  LiDAR noise and delays (`env.car_*`), drawn at its reset by `env.sampler` (generalist) and
  `settings.randomise` (Phase 10). The trainer refreshes the context after resets.
- **Evaluation drives are recorded** to `episodes/<n>.npz` (about 0.5 MB each); the Library
  panel and `sdc replay` read them.
- **SAC is chosen per run** (`"algorithm": "sac"`, settings under `"sac"`); the default is
  still DDQN. `agents/policy.load_player` tells a saved policy's kind from its output size.
- **pyglet:** draw-group orders are shared across a batch, so panel backgrounds use negative
  orders. Labels use `dpi=96`.
- **Track drawing** (`ui/editor.py`): the pen steers like a car with a minimum radius of
  1.6 x half the width, trails the mouse by 1.2 m, and backs up 6 points when it's boxed in.
  Only the changed end is checked (`find_problems(start=...)`).

## Feedback from the user so far

- The training UI and menu look good. "No that UI is good, move forward."
- Drawing had to feel smooth, not refuse points; fixed with the steering pen. Closing a loop
  needed L / a button and a reason when it fails.
- Driving should feel like a game: chase camera (V), gradual steering, no reset when idle.
  Honest take given to them: it's grip physics on a 0.9 m RC-scale car, so it's not like a
  racing game until Phase 6 adds sliding.
- Earlier note, since corrected: a GPU does help (updates are compute-bound, see Speed above),
  but this CPU box is always on and free. The Oracle VPS (4 ARM cores, 23 GB) is slower per run than the user's 12-core PC, but
  it's always on: use it for long, unattended runs.
