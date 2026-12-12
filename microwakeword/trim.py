import json, numpy as np, scipy.io.wavfile as w
T = json.load(open("transcripts.json"))
DROP = {4, 5, 32, 48, 51}
k = 0; durs = []
for i, t in enumerate(T, 1):
    if i in DROP: continue
    r, a = w.read(t["file"]); ws = t["words"]
    s = max(0, int((ws[0][1] - 0.25) * r)); e = min(len(a), int((ws[-1][2] + 0.25) * r))
    w.write("positive/positive_%03d.wav" % k, r, a[s:e]); durs.append((e - s) / r); k += 1
print("wrote", k, "dur min/median/max %.2f %.2f %.2f" % (min(durs), np.median(durs), max(durs)))
