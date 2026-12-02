# One driver for many settings

`sac_general.json`: SAC on the drift settings of `../drift`, with the generalist curriculum.
It starts on fixed settings, mixes in drift off once evaluation reaches 1.5 laps, then
samples the reward weights per episode and relabels half of each batch.

```bash
SDC_DATA_DIR=... uv run sdc train sac_general --settings experiments/generalist/sac_general.json
python experiments/generalist/style.py $SDC_DATA_DIR/runs/sac_general
```

`style.py` drives the evaluation tracks under five styles. A generalist should slide more as
the drift weight goes up, and not at all with drift off. Evaluation during training always
uses the run's own settings (drift on, progress 1, speed 0.25, drift 1).
