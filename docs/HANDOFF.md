# Handoff

Where the v2 rewrite stands and what to pick up next. `docs/DESIGN.md` is the spec; this is the
state of the work against it.

## Working with this user

- Never add a `Co-Authored-By` trailer to commits.
- Code should read as written by a person: short docstrings, comments only for a non-obvious why.
- Send screenshots or GIFs of anything visual, after each step, for feedback.
- Open a PR per piece of work, turn on Auto-fix for it, merge it once CI is green, and keep an
  eye on CI for `main` after merging. PR bodies end with the Claude Code line.
- Ask before choosing the server stack for Phase 8 (cloud).
- Long jobs (training, test suites, CI waits) go to the background; keep working meanwhile.
- When asked something, answer it directly first.

## Setup

```bash
uv python install 3.12          # Python 3.13+ isn't supported (TensorFlow)
uv sync
uv run pytest -q                # ~190 tests, ~2.5 min on 12 cores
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

## Current work: stable DDQN training

**Decided.** DDQN defaults are now lr 1e-4, `reward_scale` 10 and `average_decay` 0.999
(settings schema 2; older runs migrate to scale 1 and no averaging, so they resume as they
learned). Rescored over 128 episodes at 400k transitions, 3 seeds each:

| config | final policy (laps) | mean | best policy mean |
|---|---|---|---|
| lr 1e-4, no scaling (earlier runs) | 1.1-1.6 | ~1.4 | |
| scale 10 | 2.16, 3.04, 2.37 | 2.52 | 2.78 |
| scale 30 | 3.07, 2.82, 2.03 | 2.64 | 2.78 |
| **scale 10 + average 0.999** | 2.55, 2.98, 3.19 | **2.91** | 2.94 |

- Re-evaluating one policy with other start seeds moves it by about +-0.2 laps, so these gaps
  are real. x30 is no better than x10 (within seed spread).
- Averaging gives the best final policy and the best worst seed (2.55), and in two seeds of
  three the final policy was also the best one. It does **not** remove mid-run dips in the
  16-episode evaluations (one seed went 3.61 -> 2.19 -> 1.65 -> 3.25), so `best.keras`, chosen by
  evaluation, is still the policy to use.
- Runs from this round (Python 3.12, VPS) are in `experiments/stability` (`scale10`, `scale30`,
  `avg10`); `rescore.py` uses the averaged weights when a checkpoint has them.

**Why it still churns.** DDQN acts by argmax over 30 values; every update moves all of them a
little, so near-ties flip (policy churn, Schaul et al. 2022). With drift off, the 15 handbrake
actions mostly duplicate braking, which makes near-ties common. One wrong action is a crash
that ends the episode, so small changes show up as big swings in laps. More tuning of DDQN has
little left to give; SAC (continuous actions, no argmax) is the planned main driver anyway.

**Speed.** Before learning starts a run collects ~3,500 transitions/s; with learning it's
~240/s on the VPS (3 runs at once). An update of batch 256 costs ~15 ms of real maths on one
ARM core, not call overhead: running a step's updates in one graph call (now the default) gave
~15%, and XLA nothing. A GPU should therefore give roughly 8-10x until the CPU simulation is
the limit. Beyond that needs the simulation on the GPU too (JAX), a design decision for Phase 6.

**Next steps**

1. Optional, cheap: drop the handbrake actions while drift is off (30 -> 15) and compare.
2. Try a Kaggle/Colab GPU run with the current code to confirm the update speed-up.
3. Phase 6 (drift physics + SAC), the user's call; decide there whether SAC and the
   simulation are written in JAX.

## Branches

- `main`: everything merged and green.
- `phase-3/stable-training`: reward scaling, averaged policy, one-call updates, the new
  defaults and the experiment settings. Ready to merge.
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
- Kaggle GPU doesn't speed this up: the time goes to the CPU simulation, and the network is
  tiny. The Oracle VPS (4 ARM cores, 23 GB) is slower per run than the user's 12-core PC, but
  it's always on: use it for long, unattended runs.
