# Handoff: wake-word project

Goal: custom wake word **"computer please help me"** for Home Assistant. Two independent models exist.

## State (as of last session)
| Target | Files | Status |
|---|---|---|
| HA openWakeWord add-on | `models/computer_please_help_me.{tflite,onnx}` | Trained (GPU run: val recall 0.77, 4.4 FP/h at thr 0.5, bad). Synthetic check OK. **Not installed in HA** (agent had no access). Raise HA threshold ~0.7-0.8. |
| Voice PE / ESPHome microWakeWord | `models/microwakeword/computer_please_help_me.{tflite,json}` | **v3 retrained** (permutation/truncation hard negatives). Built-in test: recall 90.4%, 0.19 FA/h at cutoff 0.80 (synthetic). Per-phrase: "the computer needs help please" 0%, "computer please help" 0%, held-out reorderings <=2%, weakest "compute her please help me" 8%. **Not run on a device.** v1 is in git history (cfa65fb). Details: `microwakeword/README.md`. |

Decision made: microWakeWord retrained (v3, about 69 min on the RTX 3060 plus ~10 min data/features since the v1 data was reused); manifest cutoff 0.80, arena 28100. Remaining: real-device and real-voice testing (v3 is stricter than v1, expect some misses); openWakeWord model unchanged (weak).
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
