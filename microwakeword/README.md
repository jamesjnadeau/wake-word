# microWakeWord model: "computer please help me"

On-device (ESPHome `micro_wake_word`) model, e.g. for Home Assistant Voice PE (ESP32-S3).
Separate from the openWakeWord model in `models/`. Files: `models/microwakeword/computer_please_help_me.{tflite,json}`.

```yaml
micro_wake_word:
  models:
    - model: https://raw.githubusercontent.com/jamesjnadeau/wake-word/main/models/microwakeword/computer_please_help_me.json
```

## How it was built
- Hardware: RTX 3060 (box 192.168.55.14), TensorFlow 2.22 (CUDA), Python 3.11. Training 30,000 steps took ~53 min.
- Data: 30,000 Piper TTS positives (libritts_r, mixed speakers, speeds 0.75-1.25x, varied noise scales), 9,000 hard-negative
  clips (11 near-miss phrases), augmentation with MIT RIRs + AudioSet/FMA noise, upstream negative sets (speech, no_speech, dinner_party).
  No real-voice recordings were used (none were made). Data licences are mixed: **non-commercial personal use**.
- Architecture: upstream default mixednet, stride 3 (see `training_parameters.yaml`).
- Scripts: `setup.sh`, `download_negatives.sh`, `make_features.py`, `training_parameters.yaml`, `measure_arena.py`,
  `check_hard_negatives.py`, `check_phrases.py`. Venv-side patch: `patches/utils_stride_assert.patch`.

## Deviations from the upstream notebook
1. `clip_duration_ms` 1500 -> 2000: speech span of the phrase is p50 1.4 s / p90 1.8 s / max 2.9 s. 4% of clips are longer than 2.0 s and lose their start.
   The default architecture's receptive field (~1.5 s) was NOT enlarged; not tested whether that matters.
2. Added hard-negative feature set (`generated_negative_features`, truth=false) and two training phases ([20000, 10000] steps, negative weights [20, 40], lr [1e-3, 5e-4]).
3. FMA: used the 120 FMA clips already in `data/` (from openWakeWord), not the notebook's `fma_xsmall`. AudioSet: one parquet shard.
4. Removed `assert spectrogram.shape[0] % stride == 0` in `microwakeword/utils.py` (calibration only); 2000 ms gives a spectrogram length not divisible by the stride and the export crashed on it.
5. No pitch control exists in Piper's generator; pitch variety comes only from the PitchShift augmentation (p=0.1).

## Evaluation (quantized streaming .tflite, sliding window 5)
Built-in test: positives = held-out synthetic clips (same TTS engine, so optimistic); false accepts measured on the
5.3 h `dinner_party_eval` ambient set.

| cutoff | recall | false accepts / h |
|---|---|---|
| 0.88 (chosen) | 94.7% | 0.00 |
| 0.84 | 95.3% | 0.19 |
| 0.81 | 95.7% | 0.38 |
| 0.72 | 96.6% | 0.56 |
| 0.70 | 96.8% | 0.94 |
| 0.60 | 97.4% | 2.00 |

0.00/h over 5.3 h means "under about 0.2/h"; the sample is small.

### Weakness found by extra checks (not in the built-in test)
Fresh clean TTS, 100 clips per phrase, fraction that fire:

| phrase | @0.97 | @0.88 | @0.72 |
|---|---|---|---|
| computer please help me | 100% | 100% | 100% |
| the computer needs help please | 89% | **95%** | 98% |
| computer please help (no "me") | 26% | **43%** | 54% |
| compute her please help me | 5% | 11% | 12% |
| computer / please help me / hey computer / help me / computer please / etc. | 0% | 0% | 0% |

So the model keys on the words more than their order, and fires early on "computer please help". Raising the cutoff does not fix this.
Also, 5.2% of held-out near-miss clips fire at 0.88 (3.1% at 0.97).

## Manifest
`tensor_arena_size` 28100 = measured minimum 25,847 B (binary search with tflite-micro's Python interpreter, `measure_arena.py`)
x 1.086 headroom. The same method gives 24,009 B for `okay_nabu` against its published 26,080 B (ratio 1.086). Not yet verified on a device.
