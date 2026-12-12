import glob, json, sys
from faster_whisper import WhisperModel
m = WhisperModel("base.en", device="cpu", compute_type="int8")
out = []
for f in sorted(glob.glob("raw_ha/*/Wake word recording/*/01_stt*.wav")):
    segs, _ = m.transcribe(f, language="en", word_timestamps=True, beam_size=5)
    words = [(w.word.strip(), round(w.start, 2), round(w.end, 2)) for s in segs for w in s.words]
    out.append({"file": f, "text": " ".join(w[0] for w in words), "words": words})
    print(len(out), out[-1]["text"], flush=True)
json.dump(out, open("transcripts.json", "w"), indent=1)
