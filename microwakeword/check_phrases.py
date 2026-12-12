"""Per-phrase false-accept check on clean TTS clips (fresh generation, independent of the training/test splits).
Run in microwakeword/.venv from microwakeword/:
  python check_phrases.py model.tflite phrase_clips_dir   # dir has one sub-dir per phrase (named by slug) of wavs
Each clip is padded with 0.5 s of silence and run through a freshly-reset streaming model."""
import sys, glob, os, numpy as np, scipy.io.wavfile as wav
from numpy.lib.stride_tricks import sliding_window_view
from microwakeword.inference import Model

path, root = sys.argv[1], sys.argv[2]
cuts = [0.97, 0.96, 0.88, 0.80, 0.72, 0.50]
pad = np.zeros(8000, np.int16)
rows = []
for d in sorted(glob.glob(os.path.join(root, "*"))):
    pk = []
    for f in sorted(glob.glob(d + "/*.wav")):
        a = wav.read(f)[1].astype(np.int16)
        p = np.asarray(Model(path, stride=3).predict_clip(np.concatenate([pad, a, pad]), step_ms=10), dtype=float)
        pk.append(sliding_window_view(p, 5).mean(axis=-1).max())
    pk = np.array(pk)
    rows.append((os.path.basename(d), len(pk), [np.mean(pk > c) for c in cuts]))
print(f"{'phrase':34s} {'n':>4s} " + " ".join(f"@{c:.2f}" for c in cuts))
for name, n, r in rows:
    print(f"{name:34s} {n:4d} " + " ".join(f"{x:6.1%}" for x in r))
