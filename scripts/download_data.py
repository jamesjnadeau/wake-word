"""Download RIRs, background noise and pre-computed feature sets into ./data (mirrors the openWakeWord notebook)."""
import os, subprocess, numpy as np, scipy.io.wavfile, datasets
from pathlib import Path
from tqdm import tqdm
os.makedirs("data", exist_ok=True); os.chdir("data")
HF = "https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/"
for f in ["validation_set_features.npy", "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"]:
    subprocess.run(["wget", "-c", "-nv", HF + f], check=True)
if not os.path.exists("mit_rirs"):
    os.mkdir("mit_rirs")
    ds = datasets.load_dataset("davidscripka/MIT_environmental_impulse_responses", split="train", streaming=True)
    for row in tqdm(ds):
        scipy.io.wavfile.write(os.path.join("mit_rirs", row["audio"]["path"].split("/")[-1]), 16000, (row["audio"]["array"]*32767).astype(np.int16))
if not os.path.exists("audioset_16k"):
    os.makedirs("audioset", exist_ok=True)
    # AudioSet is now distributed as parquet shards (flac bytes); take one shard, convert to 16 kHz wav.
    import pyarrow.parquet as pq
    subprocess.run(["wget", "-c", "-nv", "-O", "audioset/09.parquet", "https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train/09.parquet"], check=True)
    os.mkdir("audioset_16k")
    for r in tqdm(pq.read_table("audioset/09.parquet", columns=["video_id", "audio"]).to_pylist()):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
                        os.path.join("audioset_16k", r["video_id"] + ".wav")], input=r["audio"]["bytes"], check=True)
if not os.path.exists("fma"):
    os.mkdir("fma")
    ds = iter(datasets.load_dataset("rudraml/fma", name="small", split="train", streaming=True).cast_column("audio", datasets.Audio(sampling_rate=16000)))
    for _ in tqdm(range(3600//30)):
        row = next(ds)
        scipy.io.wavfile.write(os.path.join("fma", row["audio"]["path"].split("/")[-1].replace(".mp3", ".wav")), 16000, (row["audio"]["array"]*32767).astype(np.int16))
print("DATA_DONE")
