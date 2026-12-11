#!/usr/bin/env bash
# Sets up venv + vendored repos. Idempotent. Needs `uv`, git, wget.
# TORCH_CPU=1 -> CPU-only torch wheels (laptop). Unset -> default PyPI torch (CUDA, for GPU boxes).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -d .venv ] || uv venv --python 3.10 .venv
[ -d vendor/openWakeWord ] || git clone --depth 1 https://github.com/dscripka/openWakeWord vendor/openWakeWord
if [ ! -d vendor/piper-sample-generator ]; then
  git clone --depth 1 https://github.com/rhasspy/piper-sample-generator vendor/piper-sample-generator
  # train.py needs generate_samples.py, which only exists at the v2.0.0 tag
  git -C vendor/piper-sample-generator fetch --depth 1 origin tag v2.0.0
  git -C vendor/piper-sample-generator checkout -q v2.0.0
fi
mkdir -p vendor/piper-sample-generator/models
[ -s vendor/piper-sample-generator/models/en_US-libritts_r-medium.pt ] || wget -nv -O vendor/piper-sample-generator/models/en_US-libritts_r-medium.pt https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt
uv pip install -p $PY "setuptools<70" wheel pip
uv pip install -p $PY piper-phonemize webrtcvad
uv pip install -p $PY -e ./vendor/openWakeWord
uv pip install -p $PY mutagen==1.47.0 torchinfo==1.8.0 torchmetrics==1.2.0 speechbrain==0.5.14 audiomentations==0.33.0 torch-audiomentations==0.11.0 acoustics==0.2.6 pronouncing==0.2.0 datasets==2.14.6 deep-phonemizer==0.0.19 soundfile onnx==1.16.2 "ml_dtypes<0.5"  # newer onnx/onnxscript/ml_dtypes break with numpy<2 / torch 2.1
# torch 2.1.2: newer torchaudio lacks set_audio_backend (used by torch_audiomentations)
if [ "${TORCH_CPU:-0}" = 1 ]; then
  uv pip install -p $PY torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
else
  uv pip install -p $PY torch==2.1.2 torchaudio==2.1.2
fi
uv pip install -p $PY "pyarrow<15" "numpy<2" "setuptools<70"
M=vendor/openWakeWord/openwakeword/resources/models; mkdir -p $M
for f in embedding_model.onnx embedding_model.tflite melspectrogram.onnx melspectrogram.tflite; do
  [ -s $M/$f ] || wget -nv -O $M/$f https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/$f
done
echo SETUP_DONE
