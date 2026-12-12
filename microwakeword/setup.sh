#!/usr/bin/env bash
# microWakeWord (ESPHome on-device) training env. Separate from the openWakeWord .venv.
# Needs uv, git, wget, unzip. GPU: pip's tensorflow[and-cuda] bundles the CUDA libs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=microwakeword/.venv/bin/python
[ -d microwakeword/.venv ] || uv venv --python 3.11 microwakeword/.venv
[ -d vendor/microWakeWord ] || git clone --depth 1 https://github.com/kahrendt/microWakeWord vendor/microWakeWord
# audio-metadata fork unpins attrs (as in the upstream notebook)
uv pip install -p $PY 'git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f'
uv pip install -p $PY "tensorflow[and-cuda]>=2.18" -e ./vendor/microWakeWord
# tensorboard: trainer crashes at step 500 without it; datasets<4: datasets 4 needs torchcodec to decode audio
uv pip install -p $PY soundfile scipy tqdm pyyaml tensorboard "datasets<4" librosa
echo MWW_SETUP_DONE
