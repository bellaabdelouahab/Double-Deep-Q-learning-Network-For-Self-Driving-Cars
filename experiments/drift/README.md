# Drifting with SAC

`sac_drift.json`: SAC on the drift physics for 2M transitions. The reward is progress 1,
speed 0.25 and drift 1, so a slide through a corner pays as much as driving it cleanly, up to
the cap. Everything else matches the 2M DDQN run in `../stability`.

```bash
SDC_DATA_DIR=... uv run sdc train sac_drift --settings experiments/drift/sac_drift.json
```

`sac_drift_v2.json`: the same on the fuller physics (load transfer, proportional handbrake,
motor lag, tyre relaxation, drag) with a few low-grip patches per track.

`sac_drifter.json`: `sac_drift_v2` on the built-in `drifter` car (hard tyres, 45° lock,
rear-biased brake), which slides on partial throttle like an RC drift chassis.

**Does it drift?** `slides.py <run folder> [transitions]` prints how much an evaluation's
drives slide. `sac_drift_v2` at 900k (4.5 laps, the 60 s ceiling) never passes 10° of rear
slip: it races at the edge of grip. `sac_drifter` passes 10° 4% of the time.

`style_weight3.json` and `style_angle.json`: 400k-transition tests on the drifter car of two
ways to get real slides: drift weight 3, or paying only for 10-35° of slip. They evaluate
with 120 s drives (`eval_seconds`), past the 60 s lap ceiling.

Results at 400k (both on SAC schema 1, which held a half-pulled handbrake at rest):
`style_weight3` slides (15% of the time past 10°, 3% past 25°) but crashes on 60-80% of
120 s drives; `style_angle` never passes 10°: paying only from 10° gives no gradient from the
small slips a policy finds first. `style_weight3_v2` repeats the first on schema 2.

`style_weight3_v2` (schema 2): at 200k 7.18 laps in 120 s with no crashes, sliding past 10°
24% of the time: the first policy that drifts and survives (`best.keras`). After that the
drift pay outweighs the crash penalty: by 300k it slides past 10° 56% of the time and crashes
every drive. `style_crash30.json` keeps drift 3 and raises crash to 30 (time to 0.15, so
stopping still costs more than crashing).

`style_crash30`: drift 3, crash 30, time 0.15. Safe (6.95 laps in 120 s, 6% crashes at 350k)
but timid: past 10° only 2-9% of the time. The crash penalty trades drifting for survival
directly. `style_crash20.json` (crash 20, time 0.1) is the middle.
