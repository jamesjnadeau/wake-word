# wake-word

Custom [openWakeWord](https://github.com/dscripka/openWakeWord) model for **"computer please help me"**, for use in Home Assistant.

```
scripts/setup.sh              # venv + vendored deps (TORCH_CPU=1 on machines without a GPU)
.venv/bin/python scripts/download_data.py   # ~18 GB of noise/RIR/feature data into data/
scripts/train.sh              # generate -> augment -> train, config in config.yaml
```

`scripts/record.py` is an optional recorder for real-voice test clips (`recordings/`).
Trained models go in `models/`. In Home Assistant, copy the `.tflite` into `/share/openwakeword/`.

## Project notes and agent skills
- `docs/HANDOFF.md`: current state, what to rebuild on a new machine, open decision.
- `docs/home-assistant-prompts.md`: prompts for an agent with Home Assistant access (openWakeWord add-on; Voice PE microWakeWord).
- `skills/`: training procedures and pitfalls (Hermes skill format, plain markdown) for both frameworks.
- `microwakeword/README.md`: how the ESPHome model was built and evaluated.
