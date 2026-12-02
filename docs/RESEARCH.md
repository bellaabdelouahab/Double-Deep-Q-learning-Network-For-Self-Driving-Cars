# Research notes: a driver that adapts

Brainstorming, not a plan. The main goal comes first (below); this is the track to come back
to. Written down so the ideas and the reasons behind them aren't lost.

## The main goal comes first

Train the current setup into a driver that drifts the way a professional does: hungry for
points, fast, and drifting because it's the fastest way round a corner, not for its own sake.
That means turning in early, sliding wide on entry, holding the slide close to the apex and
straightening out of it. The pieces:

- **Sliding physics** (Phase 6). Tyres never slide today, so no network can learn to drift yet.
- **Rewards that pay for speed, not for showing off.** Already the design (DESIGN 9.2): drift
  pays only while moving forward and making progress, and is capped, so a slide has to be
  worth it. Progress per step already rewards speed.
- **Finer control** than 30 fixed button combinations: continuous controls (SAC), or a score per
  control (see H1).
- **Much more training**, so a GPU (8-10x on the current code) and later possibly JAX.

## What we found that started this

- DDQN scores all 30 combinations of steering, throttle and handbrake and takes the best.
  Many are near-copies, so their scores tie and the winner flips after small updates.
  The skill wobbles between evaluations (one run: 3.61 -> 1.65 -> 3.25 laps), and longer
  training won't remove it.
- The same network hard-wires what it sees and what it controls: 32 LiDAR distances in,
  30 combinations out. A camera, an obstacle detector or nitro means a new network from scratch.

Both problems have one root: **the network's shape is tied to the car's sensors and controls.**

## The idea

A driver that, like a person, keeps its skill when the car changes and adapts quickly:
drifting added, then nitro, then the brake removed and only the handbrake left, or a new sensor.

1. **Inputs described, not wired.** Each piece of input is an item with a tag saying what it is
   ("LiDAR beam at 30 deg", "speed", "camera patch", "obstacle at x, y"). The network reads any
   number of items. A new sensor means new items of a new kind; the network stays the same
   shape. Tokens and attention are one way to do this; simpler ones exist (below).
2. **Controls described, not wired.** Each control (steering, throttle, brake, handbrake,
   nitro) is an item that asks "what value should I take?" and gets its own scores. Adding
   nitro adds an item, removing the brake drops one.
3. **The car is told what changed.** DESIGN section 8 already feeds the car its settings (grip,
   mass, drift on/off) as context, so one model serves many cars. This extends that context.

## Why this needn't be unreliable like an LLM

LLMs make things up mainly because they are trained to produce *plausible* text and always
answer. Attention isn't the cause; it's only a way to combine a changing number of inputs.
Our driver learns from consequences: a crash costs points, progress earns them. So we take
the *structure* (flexible inputs and outputs), not the LLM recipe. Reliability comes from:

- **Knowing when it doesn't know.** Several value heads trained side by side (an ensemble).
  Where they disagree the situation is unfamiliar, and the car can slow down and be careful
  instead of guessing. This is the driving version of "don't hallucinate", and averaging the
  heads also damps the wobble.
- **Separating understanding the car from choosing actions.** A person adapting to nitro
  doesn't relearn driving; they learn what nitro does. A model that predicts "what happens if
  I do X" (a world model) could be the only part that needs updating when the car changes,
  with the driving skill on top kept as it is.

## Ways to read a changing set of inputs (attention is one)

| Option | How | Trade-off |
|---|---|---|
| Set encoder (Deep Sets) | encode each item alone, then sum or max | simplest and cheap; no item-to-item reasoning |
| Attention | items look at each other | flexible, heavier; needs a GPU |
| Graph network | items are nodes, links are known relations (beam neighbours, car and obstacles) | builds in structure we know |

Start with the simplest that works and move up only when a test shows it's needed.

## Hypotheses, each one testable

- **H1.** A score per control (5 small choices) wobbles less than 30 combinations, at the
  same training budget. Cheap: runs on the current server. It's also the first step toward
  described controls.
- **H2.** With described inputs, a new sensor needs a fraction of from-scratch training.
- **H3.** With described controls, the car recovers after a control is added or removed much
  faster than retraining.
- **H4.** Adapting makes the car forget the old setup unless old experience stays in training.
  The replay buffer already relabels old experience with new reward weights, a head start.
- **H5.** Disagreement between ensemble heads predicts crashes before they happen, and slowing
  down when they disagree cuts crashes on unseen tracks.
- **H6.** A separate world model makes adapting to new physics (drift, nitro) faster than
  training one network end to end.

## An adaptation benchmark (possibly the contribution in itself)

We own the simulator, so we can change one thing at a time and measure:

- **Changes:** drift on; nitro added; brake removed (handbrake only); a sensor added, removed or
  made noisy; a heavier car; a new kind of track.
- **Measures:** transitions to recover 90% of the old score; how much of the old skill is lost
  (forgetting); crash rate on unseen tracks; how much the score wobbles.
- **Compared against:** training from scratch, the current fixed network fine-tuned, and the
  new designs.

## How we work on it

- Designs come from our own measurements, like the two problems above, not from copying papers.
- Before claiming anything is new, check the literature. Known building blocks: per-control
  output heads (action branching), tokenized robot inputs (cross-robot policies), ensembles for
  uncertainty, world models, continual learning. What we combine, and the benchmark, is where
  something new could be.
- Every claim is tested over several seeds and judged on rescored policies, as in the
  stability work.

## Open questions for later

- Tokens and attention, or something else entirely for a changing set of inputs and controls?
- Can the car be *told* about a new control (its description) and use it before any training?
- How to keep reactions fast enough for a real car (20 Hz now) with a heavier network?
