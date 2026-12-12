---
name: microwakeword-custom-training
description: "Use when training a microWakeWord/ESPHome wake word."
---

# microWakeWord custom training (GPU box <gpu-box>, repo ~/code/wake-word/microwakeword)

Pipeline: Piper TTS positives (+ hard-negative near-miss phrases) -> `make_features.py` (augment + spectrogram mmap) -> `python -m microwakeword.model_train_eval` (mixednet, stride 3) -> quantized streaming .tflite + hand-written ESPHome v2 JSON. Whole run ~2 h on an RTX 3060 (training ~53 min for 30k steps).

## Pitfalls
- Use its own venv (py3.11, `tensorflow[and-cuda]>=2.18`, numpy 2); do not mix with the openWakeWord torch-2.1 venv. Piper generation still uses the openWakeWord `.venv` (piper-sample-generator tag v2.0.0).
- Extra installs needed: `tensorboard` (trainer crashes at step 500 without it), `datasets<4` + soundfile (datasets 4 needs torchcodec).
- `make_features.py` skips a split if its `wakeword_mmap` dir exists; a crashed run leaves an EMPTY dir -> rmdir it before rerunning.
- Quantized export asserts spectrogram length % stride == 0; with clip_duration_ms 2000 and stride 3 it fails. Either pick clip_duration_ms where 1+int((N-480)/480) % 3 == 2 (e.g. 2040) or delete the assert in vendor utils.py (calibration only). `--train 0 --use_weights best_weights` re-exports without retraining.
- tensor_arena_size: binary-search `tflite_micro` Interpreter.from_bytes(arena_size=n) (`measure_arena.py`, own venv). Calibrate: okay_nabu measures 24,009 vs published 26,080 (x1.086).
- Built-in test only measures ambient FAPH + synthetic recall. Also run per-phrase near-miss checks (`check_phrases.py`); the first model fired 95% on "the computer needs help please" despite 0 FA/h ambient. Add keyword-permutation sentences as hard negatives.
- Long sleeps (>=600s) are promoted to background; keep foreground checks under 300s. Background-notification turns can't run `rm -r`, heredocs or python -c; use write_file/patch.
