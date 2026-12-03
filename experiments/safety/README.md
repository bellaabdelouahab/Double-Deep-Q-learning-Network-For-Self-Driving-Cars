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
