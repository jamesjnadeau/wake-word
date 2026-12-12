# Handoff: wake-word project

Goal: custom wake word **"computer please help me"** for Home Assistant. Two independent models exist.

## State (as of last session)
| Target | Files | Status |
|---|---|---|
| HA openWakeWord add-on | `models/computer_please_help_me.{tflite,onnx}` | Trained (GPU run: val recall 0.77, 4.4 FP/h at thr 0.5, bad). Synthetic check OK. **Not installed in HA** (agent had no access). Raise HA threshold ~0.7-0.8. |
| Voice PE / ESPHome microWakeWord | `models/microwakeword/computer_please_help_me.{tflite,json}` | **v4**: trained with 47 real-voice clips recorded on the Voice PE (not in git). Held-out real clips: 6/8 fire (v1: 2/8). Manifest cutoff 0.97, arena 29300. **Not run on a device yet.** Start-up transient: keep cutoff >= 0.7. Details: `microwakeword/README.md`. |

Decision made: v4 trained with real voice (recorded via HA assist_pipeline debug_recording_dir, pulled over Samba, transcript-checked with faster-whisper). Next: test v4 on the Voice PE; if misses persist record more clips (esp. slow/soft/far) and rerun `make_features.py real` + `train_cmd.sh`. Recordings live in `recordings/` (gitignored, personal voice). openWakeWord model unchanged (weak).
No real-voice recordings exist (user declined recording); all numbers are synthetic-only. `scripts/record.py` records test clips if ever wanted.

## What is NOT in git (rebuild it)
`.venv/`, `microwakeword/.venv/`, `vendor/` (cloned by setup scripts), `data/` (~18 GB), `microwakeword/negative_datasets/`, generated clips/features, `output*/`, logs.
Rebuild: `scripts/setup.sh` (set `TORCH_CPU=1` without a GPU) -> `.venv/bin/python scripts/download_data.py` -> `scripts/train.sh config.gpu.yaml`;
microWakeWord (v3 pipeline: `make_features.py pos|neg|neg2`, then `train_cmd.sh training_parameters.yaml`; set-2 phrases in `neg_phrases2.txt`): `microwakeword/setup.sh` -> `microwakeword/download_negatives.sh` -> generate clips -> `make_features.py` -> train (commands in `skills/microwakeword-custom-training` and `skills/openwakeword-custom-training/references/microwakeword.md`, parameters in `microwakeword/training_parameters.yaml`).
`microwakeword/setup.sh` installs `tensorboard` and `datasets<4`. Two helper venvs are NOT created by any script: `.venv-tf` (onnx->tflite for the openWakeWord model) and `microwakeword/.venv-arena` (tflite-micro, for `measure_arena.py`); recipes are in the skills.
Also apply `microwakeword/patches/utils_stride_assert.patch` to `vendor/microWakeWord/microwakeword/utils.py` (or choose `clip_duration_ms` 2040).

## Machines (fill in on the new setup)
- Laptop: no GPU, Wi-Fi, mic via PipeWire (`arecord -D default`), no PortAudio.
- GPU box: RTX 3060 12 GB, 8 cores, reachable by ssh key. Slow link to the laptop (~50 KB/s-3 MB/s); its Hugging Face downloads run ~2-3 MB/s. A USB drive was used to carry the 17 GB feature file.
- Home Assistant: `homeassistant.local`; web UI answers on 8123; ssh/samba not available to the agent. Install prompts: `docs/home-assistant-prompts.md`.

## Skills (for agents)
`skills/` holds the Hermes skills used in this work (SKILL.md + references). To reuse on another Hermes install copy each folder
into `~/.hermes/skills/software-development/`. Other agents can read them as plain markdown (start from `README.md`).

## Rules learned the hard way (short list; full lists are in the skills)
- Never take a sudo password in chat; give the user the command.
- Verify the ONNX export works before a long train run (`train.py` crashes after training if `onnx` is missing and the model is lost).
- The trainers' built-in metrics miss near-miss phrases; run `microwakeword/check_phrases.py` style per-phrase checks.
- Don't report success from a background-exit notification alone; read the log and check output files exist.
