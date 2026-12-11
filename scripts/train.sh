#!/usr/bin/env bash
# Full pipeline: generate -> augment -> train. Usage: scripts/train.sh [config.yaml]
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:-config.yaml}
T=vendor/openWakeWord/openwakeword/train.py
for step in --generate_clips --augment_clips --train_model; do
  .venv/bin/python $T --training_config "$CFG" $step
done
echo TRAIN_DONE
