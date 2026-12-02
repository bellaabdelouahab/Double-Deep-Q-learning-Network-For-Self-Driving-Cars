# Drifting with SAC

`sac_drift.json`: SAC on the drift physics for 2M transitions. The reward is progress 1,
speed 0.25 and drift 1, so a slide through a corner pays as much as driving it cleanly, up to
the cap. Everything else matches the 2M DDQN run in `../stability`.

```bash
SDC_DATA_DIR=... uv run sdc train sac_drift --settings experiments/drift/sac_drift.json
```
