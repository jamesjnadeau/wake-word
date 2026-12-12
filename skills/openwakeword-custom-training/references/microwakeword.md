# microWakeWord (ESPHome on-device) variant

Use when the target is an ESP32 device (e.g. Home Assistant Voice PE) running ESPHome `micro_wake_word`, not the HA openWakeWord add-on. Different framework (TensorFlow, quantized streaming `.tflite` + JSON manifest), so keep it in its own directory (`microwakeword/`) and venv; never touch the openWakeWord `.venv`, scripts or `models/`.

## Setup (remote GPU box worked well)
- `microwakeword/setup.sh`: `uv venv --python 3.11 microwakeword/.venv`; clone `kahrendt/microWakeWord` to `vendor/`; install the `whatsnowplaying/audio-metadata` fork pinned in the upstream notebook first (unpins `attrs`), then `tensorflow[and-cuda]>=2.18` and `-e ./vendor/microWakeWord` (needs numpy>=2, so it cannot share the openWakeWord env with numpy<2/torch 2.1).
- Reuse from the openWakeWord work: `data/mit_rirs`, `data/audioset_16k`, `data/fma` (16 kHz wavs; the notebook's `fma_16k` equals this), and the existing `.venv` + `vendor/piper-sample-generator` (tag v2.0.0) for TTS. Run feature/training scripts from inside `microwakeword/` so `../data/...` paths resolve.
- Negative spectrogram sets come from HF `kahrendt/microwakeword`: `dinner_party` 0.44 GB, `dinner_party_eval` 0.08, `no_speech` 2.0, `speech` 3.2 (~5.7 GB total; `*_background` variants exist but the notebook skips them). Download on the box that trains; laptop->HF was ~23 MB/s but laptop->remote LAN is far slower, so don't relay. Licenses are mixed: non-commercial personal use only.

## Procedure (mirrors `notebooks/basic_training_notebook.ipynb`)
1. Generate positives: `generate_samples.py "<phrase>" --max-samples 30000 --batch-size 100 --slerp-weights 0.25 0.5 0.75 --noise-scale-ws 0.6 0.8 1.0 --output-dir generated_samples`. CLI exposes slerp/noise-scale-ws/batch only; speed (`length_scales` 0.75/1/1.25) is a function default; there is no pitch option (augmentation `PitchShift` covers it).
2. Generate hard negatives (near-miss phrases, sub-phrases, one phrase per line in a file passed as the text arg) into `generated_hard_negatives`; feed them as a `truth: false` feature set so sub-phrases don't trigger.
3. `make_features.py`: `Clips(split_count=0.1)` + `Augmentation(...)` + `SpectrogramGeneration`, written with `RaggedMmap.from_generator` to `<out>/{training,validation,testing}/wakeword_mmap` (train repeat=2 slide 10; validation slide 10; testing slide 1).
4. `training_parameters.yaml` features list: positives (sampling_weight 2, truncate_start), hard negatives, `speech` 10, `dinner_party` 10, `no_speech` 5, `dinner_party_eval` (weight 0, `split`, used for ambient FA/hr).
5. Train: `python -m microwakeword.model_train_eval --training_config=training_parameters.yaml --train 1 --restore_checkpoint 1 --test_tflite_streaming_quantized 1 --use_weights best_weights mixednet --pointwise_filters "64,64,64,64" --repeat_in_block "1,1,1,1" --mixconv_kernel_sizes '[5], [7,11], [9,15], [23]' --residual_connection "0,0,0,0" --first_conv_filters 32 --first_conv_kernel_size 5 --stride 3`. Output: `trained_models/<dir>/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite` and `tflite_streaming_roc.txt` (recall vs FA/hour per cutoff - use it for the cutoff tradeoff table).
6. Manifest (ESPHome v2): `type: micro`, `wake_word`, `author`, `model` (tflite filename), `trained_languages`, `version: 2`, `micro: {probability_cutoff, sliding_window_size, feature_step_size: 10, tensor_arena_size, minimum_esphome_version}`. Shipped okay_nabu: cutoff 0.97, window 5, arena 26080. Derive the arena from the model (do not guess); if it fails to load on-device, raise it.

## Phrase length vs window
- Measure real speech span of TTS clips (trim by amplitude > 2% of peak) before training. For a 4-word phrase ("computer please help me") span was p50 1.31 s, p90 1.55 s, max 1.92 s; the notebook default `clip_duration_ms: 1500` would clip the start of ~10% of clips, so use 2000.
- The mixednet receptive field comes from its kernels, not `clip_duration_ms`: ~50 ms + sum((k_max-1) * 30 ms) over blocks (stride 3 x 10 ms). Default `[5],[7,11],[9,15],[23]` is ~1.5 s, short of a long phrase; a candidate widening is `[5],[9,15],[15,21],[31]` (~2.1 s). Train the default first as the baseline, widen only if results show the gap, and say so.

## Pitfalls
- Validation/test sets made from the same TTS engine inflate recall; with no real-voice clips say the recall is synthetic-only.
- Same remote-run rules as the openWakeWord sections above (one backgrounded ssh per stage with notify=true; stop by `kill <pid>`; downloads ~2 MB/s on the GPU box).
