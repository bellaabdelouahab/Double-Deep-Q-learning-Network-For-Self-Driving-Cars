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
| 3: DDQN + trainer | done, but training is unstable (below). **This is the current work.** |
| 4: interface | done: bottom menu, training from the UI, demos, chase camera, steering sliders |
| 5: track editor | done; 5b (train on drawn tracks) is in the PR that added this file |
| 6: drift physics + SAC | next, once training is stable (the user's call) |
| 7-11: library, cloud, generalist, hardening, ROS | later |

## Current work: stable DDQN training

**Problem.** The evaluation score (laps per 60 s episode on 4 unseen tracks) swings between
evaluations, e.g. 2.20 -> 0.09 -> 1.46 laps in one run.

**Measured so far** (400k transitions, `experiments/stability` has the settings):

| run | change | evaluations every 50k (laps) |
|---|---|---|
| v_s0, v_s1 | defaults, lr 3e-4 | best 2.7 (rescored), other seed collapses to 0.01 |
| lr_s1, lr_s2 | lr 1e-4 | 2.20 -> 0.09 -> 1.46; 1.64 final |
| soft target, tau 0.001, 3 seeds | lr 1e-4 | best 0.24-0.77: much worse, not merged (branch `phase-3/stability`) |
| time penalty 0.1, 3 seeds | lr 3e-4 | collapses late |

- **The score's own noise is small.** Re-evaluating one saved policy with different start
  seeds moves it by about +-0.2 laps, so the swings are real changes in the policy (policy
  churn), not measurement luck.
- **Likely cause: reward scale.** `rewards.combine` divides by the total weight (~11), so a
  step of good driving is worth ~0.015 and a crash -0.9. The 30 action values differ by far
  less than the network's noise, so the greedy action flips with each update. Training logs
  show mean Q ~0.01 and loss ~0.0004.
- **Reward scaling works.** `reward_scale` (branch `phase-3/stable-training`, not merged)
  multiplies rewards for learning only. Results at x10 (lr 1e-4) to 400k, evaluations every
  50k from 200k to 400k (laps):

  | run | 200k | 250k | 300k | 350k | 400k | final crash rate |
  |---|---|---|---|---|---|---|
  | scale10_s0 | 1.35 | 0.66 | 2.38 | 1.36 | 3.02 | 6% |
  | scale10_s2 | 2.20 | 2.35 | 3.24 | 2.92 | 2.94 | 25% |
  | lr_s0 (baseline, no scaling) | 2.11 | 0.00 | 0.62 | 1.16 | 1.11 | 94% |

  Scaling roughly doubles the final score (about 3.0 laps against 1.1-1.6 for every baseline)
  and learns about 100k transitions earlier. Seed 0 still dips mid-run, so it isn't fully
  stable yet.

**Next steps**

1. Rerun `scale10_s1` (it died at start-up from memory pressure). On a 4-core machine run at
   most 3 jobs at once; each takes ~2-3 GB of RAM.
2. Try `reward_scale` 30.
3. Try an exponential moving average of the online weights, for acting and evaluation only, to
   remove the remaining dips. It smooths churn without slowing the targets, unlike the soft
   target that failed.
4. Rescore the candidates' best and final policies over 128 episodes
   (`uv run python experiments/stability/rescore.py $SDC_DATA_DIR/runs RUN ...`) and judge on
   the final 128-episode score and how much the last few evaluations move, across seeds.
5. Make the winner the default (with lr 1e-4) and merge `phase-3/stable-training`.
6. Still unstable after that? Not tried yet: fewer actions (the 15 handbrake actions mostly
   duplicate braking in the grip model); more evaluation episodes (`eval_cars` 8).

## Branches

- `main`: everything merged and green.
- `phase-3/stable-training`: `reward_scale` + experiment settings + `rescore.py`. Merge once the
  experiment decides it.
- `phase-3/stability`: soft target updates. Kept as a record only.

## Things that bite

- **Training from the UI uses the `spawn` start method** on every OS, so a script that starts
  it must keep its window imports under `if __name__ == "__main__"`.
- **Don't import TensorFlow in the UI process.** The viewer imports TensorFlow only when a
  policy is loaded; training runs in a child process and gets settings changes as `overrides`.
- **Checkpoints are swapped in whole** (`checkpoint.new` -> `checkpoint`), so killing a run
  never leaves a broken one. Stop training interrupts evaluation, and kills after 60 s.
- **The car's physics is grip only.** Tyres never slide, so the `drift` reward weight does
  nothing yet; that's Phase 6.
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
