# Hardening for a real car

`sac_hardware.json`: SAC on drift physics with the `hardware` observation profile (LiDAR, IMU
and wheel speed only: no grip, no track-relative features) and domain randomisation. Each
episode draws its car's mass, grip, power and steering speed, its LiDAR noise and one or two
steps of action delay and up to one of observation delay. Evaluation uses the same
randomisation with fixed seeds, so its scores compare across the run.

```bash
SDC_DATA_DIR=... uv run sdc train sac_hardware --settings experiments/hardening/sac_hardware.json
```
