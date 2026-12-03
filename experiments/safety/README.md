# Obstacles and the safety layer

`obstacles.py <run> [count] [seconds]` drops obstacles a policy never trained with onto its
evaluation tracks, with and without `sim/safety.py`'s brake rule. On `sac_drift_v2` (best
model, 60 s drives, 6 obstacles per track, 24 layouts):

| | laps | crashed | speed |
|---|---|---|---|
| clean | 3.77 | 25% | 6.38 |
| clean + safety | 2.99 | 25% | 4.90 |
| 6 obstacles | 0.41 | 100% | 5.05 |
| 6 obstacles + safety | 0.35 | 96% | 2.76 |

A policy that never saw an obstacle hits nearly every one, and braking alone doesn't save it:
it stops, has no idea how to go round, and stalls. Avoiding has to be learnt; the brake rule
is the last resort under it, not a replacement.

`sac_obstacles.json`: `sac_drift_v2` with obstacles in training (0.5 per 10 m, a new layout
every 10 s, kept 4 m from every car), evaluated on 120 s drives with new layouts.

Steering to the more open side while braking (tried on `safety/avoid`, not merged) made it
worse: in corners the rule fires on the outer wall and steers into it, so even clean drives
crashed. The hand-written rule stays a plain brake.

`sac_obstacles` (run folder `sac_obstacles2`) uses SAC schema 2, where a neutral actor output
leaves the handbrake off.

**The brake works once it holds.** The first rule let go below 0.3 m/s, so the policy crept
on into what it had stopped for. Holding forward throttle at zero while the path is blocked
(reversing and steering still allowed) changes everything, same model, never trained with
obstacles, 24 layouts:

| | hit | stopped safely | laps |
|---|---|---|---|
| no safety | 100% | 0% | 0.41 |
| safety, letting go at 0.3 m/s | 96% | 0% | 0.35 |
| safety, holding | 8% | 92% | 0.22 |

"Stopped" ends a drive as a stall, which training counts as a failure but on a road is the
safe outcome. On clean tracks it also stops in half the drives: in tight corners the arc the
car is on runs into the outer wall before the policy turns in. The rule needs the policy's
own plan (or a few steps of look-ahead) to tell a corner from an obstacle.

**Braking for the arc the policy steers for**, not the one it is on, removes the false alarm
of a corner it is already turning into and keeps the brake for what is really in the way.
Same model, same layouts: hits 0% with obstacles and on clean tracks (the clean hit was a
spin into a wall), but it stops 75% of clean drives: this racer drives closer to walls than
its stopping distance, as a race driver at the limit does.

`sac_shielded.json`: train with the brake in the loop (`safety`), so stopping costs the policy
time and it learns to drive inside its stopping envelope (shielded RL, Alshiekh et al. 2018).
`sac_obstacles2`, trained 500k with obstacles but no shield, still hit 92% of unseen layouts.

**Graded, not all-or-nothing** (the user's call: a real car doesn't slam the brakes for
something far away). The guard works out the deceleration a stop in the free room ahead
needs, leaves the policy alone below `comfort` of the hardest stop, and above it brakes just
as hard as needed. With `comfort` 0.3 it stepped in early and often against a policy that
brakes late (braking 60% of the time, 12% hits); at 0.7: 0% hits on clean tracks, 8% with
unseen obstacles, 92% safe stops. Shielded training is what should let it drive with less.
Next for moving obstacles: closing speed from successive scans, or memory in the policy.

**Moving obstacles.** Obstacles are now discs the LiDAR and the crash check test directly
(`world_at`), so they can walk: `obstacles.speed` and `turn_seconds` (a new random heading
every so often, back the way they came as often as not). Walking at 0.75-1.5 m/s they beat
the static guard (92% hits, 88% while the car was moving). `safety.walkers` assumes anything
seen may walk at that speed, and widens the watched path by how far it could get before the
car stops (the worst-case lateral rule of RSS, Shalev-Shwartz et al. 2017): hits while moving
88% to 25%; most of the remaining hits are obstacles walking into a car that already stopped.

| walking obstacles, 1.5 m/s | hit | hit while moving | stopped |
|---|---|---|---|
| no safety | 100% | 100% | 0% |
| safety | 92% | 88% | 8% |
| safety, walkers 1.5 | 54% | 25% | 46% |
