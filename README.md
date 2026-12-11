# wake-word

Custom [openWakeWord](https://github.com/dscripka/openWakeWord) model for **"computer please help me"**, for use in Home Assistant.

```
scripts/setup.sh              # venv + vendored deps (TORCH_CPU=1 on machines without a GPU)
.venv/bin/python scripts/download_data.py   # ~18 GB of noise/RIR/feature data into data/
scripts/train.sh              # generate -> augment -> train, config in config.yaml
```

`scripts/record.py` is an optional recorder for real-voice test clips (`recordings/`).
Trained models go in `models/`. In Home Assistant, copy the `.tflite` into `/share/openwakeword/`.
