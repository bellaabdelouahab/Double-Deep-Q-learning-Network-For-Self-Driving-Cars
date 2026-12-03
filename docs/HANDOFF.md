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
| 8: cloud | skipped for now (the user's call; maybe later with JAX) |
| 9: generalist | done: per-episode drift and weights, relabelling, 3-stage curriculum; car profiles still fixed |
| 10: hardening | done: per-car physics, `randomise` (mass, grip, power, steering, LiDAR noise, delays); hardware run config |
| 11: ROS | later |

## Current work: training the drifter

The goal (the user's words): a professional drifter, fast and hungry for points, that uses
drifting as a racing technique. Everything the plan needs is built; what remains is training.

**Runs on the VPS** (`SDC_DATA_DIR=~/Self-Driving-Car/sdc-data-py312`, logs in `logs/`):

| run | what | settings |
|---|---|---|
| `ddqn_2m` | DDQN, grip physics, 2M transitions | `experiments/stability/ddqn_2m.json` (on the phase-3 branch) |
| `sac_drift` | SAC, drift physics, progress 1 + speed 0.25 + drift 1, 2M | `experiments/drift/sac_drift.json` |
| `sac_general` | SAC generalist curriculum, 3M | `experiments/generalist/sac_general.json` |
| `sac_drift_v2` | SAC drift on the calibrated physics, low-grip patches, 2M | `experiments/drift/sac_drift_v2.json` |

**Results so far** (eval laps, 16 drives on 4 held-out tracks):

- `ddqn_2m` finished: best 3.57 at 1.4M, then churn (1.52 at 1.8M, 2.88 at 2M). Use the
  best checkpoint, not the last.
- `sac_drift`: 3.32 at 200k, 3.48-3.49 from 500k, no crashes since 200k.
- `sac_general`: 3.42 at 100k, ~3.1-3.2 since while the curriculum mixes drift in.
- A drift specialist can't drive grip physics (0.17 laps), which is what the generalist is for.

**Physics changed under the first three runs.** After they started, the motor was found to
top out near 4.8 m/s of the rated 8 (rolling plus air drag ate the curve); PR 27 calibrates it
so full throttle reaches `max_speed`. They were trained, and score, at the old speed. Also
added since: front/rear drive split (`drive_front`), LiDAR sweep distortion (`lidar.sweep`, on
in the hardware run), wheelspin on the rear encoder. `sac_drift_v2` is the first run on all of
it; compare it with `sac_drift` by eval speed as well as laps.

**Watching them.** `sdc runs` lists runs; `sdc replay sac_drift` plays the best evaluation, and
the Library panel (6) steps through training. `sdc view sac_drift` drives with the run's own
car, physics and weights. `python experiments/generalist/style.py <run folder>` drives one
policy under five styles.

**DDQN, for the record.** Defaults are lr 1e-4, `reward_scale` 10 and `average_decay` 0.999
(rescored at 400k over 128 episodes: 2.91 laps mean over 3 seeds, against ~1.4 before). It
still churns: argmax over 30 near-duplicate actions flips between updates, and one wrong
action is a crash. SAC has no argmax and is the main driver from Phase 6 on.

**Speed.** An update of batch 256 costs ~15 ms on one ARM core: real maths, not overhead
(fused multi-step updates gave ~15%, XLA nothing). SAC does three networks per update, so it
runs at ~150-280 transitions/s here depending on what else runs. A GPU should give roughly
8-10x on updates; beyond that the simulation has to move to the GPU too (JAX). The user's call
(the night of 2026-12-02): only consider the JAX rewrite if training needs much more than ~2M
transitions; Phase 8 (cloud) is skipped until then.

**Next steps**

1. Read the results of `sac_drift` and `sac_general`; replay them (`sdc replay`).
2. If the drifter plateaus: raise the drift weight, or add a tuned `drift_reward.cap`; style.py
   shows whether the policy responds to the weights.
3. `experiments/hardening/sac_hardware.json` (hardware profile + randomisation) hasn't been
   run yet; it needs a free core.
4. Car profile randomisation for the generalist: the physics now takes per-car parameters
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
