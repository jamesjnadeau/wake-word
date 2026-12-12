"""Streaming-model false-accept check on near-miss phrases (hard-negative TEST split) and
recall on positive TEST split, at several cutoffs, using the quantized streaming .tflite.
Run in microwakeword/.venv from microwakeword/:  python check_hard_negatives.py model.tflite [stride=3] [window=5]
A clip 'fires' if the 5-sample moving average of the probability exceeds the cutoff at any point."""
import sys, numpy as np
from mmap_ninja.ragged import RaggedMmap
from numpy.lib.stride_tricks import sliding_window_view
from microwakeword.inference import Model

path = sys.argv[1]
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 3
win = int(sys.argv[3]) if len(sys.argv) > 3 else 5
m = Model(path, stride=stride)
cuts = [0.97, 0.96, 0.92, 0.88, 0.84, 0.80, 0.72, 0.60, 0.50]

def peaks(mmap_dir, limit=None):
    data = RaggedMmap(mmap_dir)
    out = []
    for i in range(len(data) if limit is None else min(limit, len(data))):
        p = np.asarray(m.predict_spectrogram(np.asarray(data[i])), dtype=float)
        p = p[25:]  # same warm-up skip as the repo's tester
        out.append(sliding_window_view(p, win).mean(axis=-1).max() if len(p) >= win else 0.0)
    return np.array(out)

for label, d in [("hard negatives (near-miss phrases)", "generated_negative_features/testing/wakeword_mmap"),
                 ("hard negatives 2 (permutations/truncations)", "generated_negative_features2/testing/wakeword_mmap"),
                 ("positives (held-out synthetic)", "generated_augmented_features/testing/wakeword_mmap")]:
    pk = peaks(d)
    print(f"\n{label}: n={len(pk)}")
    for c in cuts:
        print(f"  cutoff {c:.2f}: fires on {np.mean(pk > c):6.2%} of clips")
