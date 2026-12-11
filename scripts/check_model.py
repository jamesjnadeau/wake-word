"""Sanity check: score synthetic positive/negative clips with the trained model. Usage: check_model.py models/x.onnx [clips_dir_pos clips_dir_neg]"""
import sys, glob, numpy as np, scipy.io.wavfile as wav
from openwakeword.model import Model

path = sys.argv[1]
pos = sys.argv[2] if len(sys.argv) > 2 else "output/computer_please_help_me/positive_test"
neg = sys.argv[3] if len(sys.argv) > 3 else "output/computer_please_help_me/negative_test"
m = Model(wakeword_models=[path], inference_framework="onnx" if path.endswith("onnx") else "tflite")
name = list(m.models)[0]

def peak(f):
    sr, a = wav.read(f); m.reset()
    a = np.concatenate([np.zeros(16000, np.int16), a.astype(np.int16), np.zeros(16000, np.int16)])
    return max(m.predict(a[i:i+1280])[name] for i in range(0, len(a) - 1280, 1280))

for label, d in [("positive", pos), ("negative", neg)]:
    fs = sorted(glob.glob(d + "/*.wav"))[:200]
    s = np.array([peak(f) for f in fs])
    print(f"{label}: n={len(s)} detect@0.5={np.mean(s > .5):.2%} @0.3={np.mean(s > .3):.2%} median peak={np.median(s):.3f}")
