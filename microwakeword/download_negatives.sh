#!/usr/bin/env bash
# Pre-generated negative spectrogram features for microWakeWord (~5.7 GB), from the upstream notebook.
# NOTE: upstream data mixes licenses; resulting models are for non-commercial personal use.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p negative_datasets
for f in dinner_party dinner_party_eval no_speech speech; do
  [ -d negative_datasets/$f ] && continue
  wget -c -nv -O negative_datasets/$f.zip https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/$f.zip
  unzip -q -o negative_datasets/$f.zip -d negative_datasets && rm negative_datasets/$f.zip
done
echo NEG_DONE
