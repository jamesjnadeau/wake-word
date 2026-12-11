"""Guided recorder. Usage: record.py [positive|negative|test] [count]
Saves 16 kHz mono 16-bit wavs to recordings/<kind>/. Press Enter to record each take (2s)."""
import sys, time, os
import subprocess
import numpy as np, scipy.io.wavfile as wav

PHRASE = "Computer, please help me"
NEG = ["Computer", "Please help me", "Computer, what time is it", "Help me", "Hey computer",
       "Compute her please", "Computer, play music", "Please help"]
kind = sys.argv[1] if len(sys.argv) > 1 else "positive"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SR, DUR = 16000, 2.5
out = os.path.join(os.path.dirname(__file__), "..", "recordings", kind)
os.makedirs(out, exist_ok=True)
VARIETY = ["normal voice, close", "normal voice, ~1 m away", "normal voice, across the room", "quiet / soft",
           "louder", "faster", "slower", "from a different spot / standing"]
existing = len(os.listdir(out))
for i in range(n):
    k = existing + i
    text = PHRASE if kind != "negative" else NEG[i % len(NEG)]
    hint = VARIETY[(i // 5) % len(VARIETY)] if kind != "negative" else "normal voice"
    input(f"\n[{i+1}/{n}] Say: \"{text}\"  ({hint})  -- press Enter, then speak ")
    name = f"{kind}_{k:03d}.wav"
    # arecord (ALSA) avoids needing PortAudio; DEVICE can be overridden with env var, e.g. plughw:0,99
    subprocess.run(["arecord", "-q", "-D", os.environ.get("DEVICE", "default"), "-f", "S16_LE", "-r", str(SR), "-c", "1",
                    "-d", str(int(DUR + 0.5)), os.path.join(out, name)], check=True)
    audio = wav.read(os.path.join(out, name))[1]
    peak = int(np.abs(audio).max())
    print(f"  saved {name} peak={peak}" + ("  (very quiet - check mic!)" if peak < 800 else "") + ("  (clipping!)" if peak > 32000 else ""))
