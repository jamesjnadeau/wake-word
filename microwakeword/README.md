# microWakeWord model: "computer please help me"

On-device (ESPHome `micro_wake_word`) model, e.g. for Home Assistant Voice PE (ESP32-S3).
Separate from the openWakeWord model in `models/`. Files: `models/microwakeword/computer_please_help_me.{tflite,json}`.
Current version: **v3** (retrained with keyword-permutation / truncation hard negatives). The first model (v1) is in git history (commit cfa65fb).

```yaml
micro_wake_word:
  models:
    - model: https://raw.githubusercontent.com/jamesjnadeau/wake-word/main/models/microwakeword/computer_please_help_me.json
```

## How it was built
- Hardware: RTX 3060 (box 192.168.55.14), TensorFlow 2.22 (CUDA), Python 3.11. v3 training, 30,000 steps: 4,117 s (~69 min). v2 (weight 4): 3,899 s.
- Data: 30,000 Piper TTS positives (libritts_r, mixed speakers, speeds 0.75-1.25x, varied noise scales); hard-negative set 1: 9,000 clips of 11 near-miss phrases (`neg_phrases.txt`);
  hard-negative set 2 (new in v2/v3): 13,000 clips of 12 permutations/truncations (`neg_phrases2.txt`; "computer please help" appears 3x so it gets 3x the clips);
  augmentation with MIT RIRs + AudioSet/FMA noise; upstream negative sets (speech, no_speech, dinner_party).
  No real-voice recordings were used. Data licences are mixed: **non-commercial personal use**.
- Architecture: upstream default mixednet, stride 3 (see `training_parameters.yaml`, `train_cmd.sh`).
- Scripts: `setup.sh`, `download_negatives.sh`, `make_features.py [pos|neg|neg2]`, `training_parameters.yaml`, `train_cmd.sh`, `measure_arena.py`, `check_hard_negatives.py`, `check_phrases.py`. Venv-side patch: `patches/utils_stride_assert.patch`.
- Set 2 phrases: the computer needs help please / please help the computer / computer help me please / help me computer please / computer please help (x3) / computer help please / please help me computer / the computer needs help / help the computer please / computer me please help / computer needs help please.
  Held out from training to test generalisation (`phrases_holdout.txt`): "please computer help me", "help computer please me".

## Deviations from the upstream notebook
1. `clip_duration_ms` 1500 -> 2000: speech span of the phrase is p50 1.4 s / p90 1.8 s / max 2.9 s. 4% of clips are longer than 2.0 s and lose their start. The default architecture receptive field (~1.5 s) was NOT enlarged.
2. Two hard-negative feature sets (truth=false) and two training phases ([20000, 10000] steps, negative weights [20, 40], lr [1e-3, 5e-4]).
3. FMA: used the 120 FMA clips already in `data/` (from openWakeWord). AudioSet: one parquet shard.
4. Removed `assert spectrogram.shape[0] % stride == 0` in `microwakeword/utils.py` (calibration only; patch included).
5. No pitch control in Piper generator; pitch variety comes only from the PitchShift augmentation (p=0.1).

## Evaluation of v3 (quantized streaming .tflite, sliding window 5)
Built-in test: positives = held-out synthetic clips (same TTS engine, so optimistic); false accepts measured on the 5.3 h `dinner_party_eval` ambient set (`results_roc.txt`).

| cutoff | recall | false accepts / h |
|---|---|---|
| 0.81 | 90.0% | 0.00 |
| **0.80 (chosen)** | **90.4%** | **0.19** |
| 0.76 | 91.1% | 0.38 |
| 0.72 | 91.8% | 0.56 |
| 0.61 | 93.0% | 0.75 |
| 0.60 | 93.2% | 0.94 |

Margins are thin: recall is only just above 0.90 at the chosen cutoff, and 0.19/h over 5.3 h is a single event (not a tight estimate). Held-out near-miss test clips: 3.0% fire at 0.80 (set 1), 3.5% (set 2 permutation/truncation split).

### Per-phrase check (fresh clean TTS, 100 clips per phrase, fraction that fires; `check_phrases.py`)
| phrase | v1 @0.88 | v3 @0.97 | v3 @0.88 | v3 @0.80 (chosen) |
|---|---|---|---|---|
| computer please help me (positive) | 100% | 100% | 100% | 100% |
| computer please help me now | - | 100% | 100% | 100% |
| the computer needs help please | 95% | 0% | 0% | 0% |
| computer please help (truncation) | 43% | 0% | 0% | 0% |
| help computer please me (held out) | - | 0% | 2% | 2% |
| please computer help me (held out) | - | 0% | 0% | 0% |
| please help me computer | - | 0% | 0% | 0% |
| compute her please help me | 11% | 2% | 5% | **8%** |
| please help the computer / computer help me please / help me computer please / computer help please / the computer needs help | - | 0% | 0% | 0% |
| computer / please help me / hey computer / help me / computer please / computer help me / computer play music / computer what time is it / please help / please help me out | 0% | 0% | 0% | 0% |

Notes: "-" = not measured for v1. "compute her please help me" is a near-homophone (not a permutation) and is the weakest remaining phrase (8% at 0.80, was 11% in v1). Re-ordered keyword phrases are all <= 2% at the chosen cutoff, including the two held out from training. At 0.80 "computer play music" and "computer please" are 0%.

### Tuning history
- v2: set-2 negatives at sampling weight 4. Fixed most permutations (the computer needs help please 95% -> 21%) but "computer please help" got WORSE (43% -> 70%); built-in recall 93.8% at 0.375 FA/h (cutoff 0.80).
- v3: only change: set-2 sampling weight 4 -> 12. Truncation fell to 0%; recall at a similar false-accept rate fell about 3 points (v2 93.8% -> v3 91.1% at 0.375 FA/h).
- Not tried: widening the mixednet receptive field (`[5],[9,15],[15,21],[31]`), which would also raise the ESP32 arena.
- Trade-off: v3 is stricter than v1 (v1: 94.7% recall at 0.88 / 0 FA/h; v3: 90.4% at 0.80 / 0.19 FA/h). Expect more misses on real voices; all numbers are synthetic-only.

## Manifest
`tensor_arena_size` 28100 = measured minimum 25,847 B (binary search with tflite-micro Python interpreter, `measure_arena.py`; identical for v1 and v3, same architecture) x 1.086 headroom (the same method gives 24,009 B for `okay_nabu` against its published 26,080 B).
`probability_cutoff` 0.80, `sliding_window_size` 5. Not yet verified on a device.
