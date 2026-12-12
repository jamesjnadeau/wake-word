"""Augment generated TTS clips and write microWakeWord spectrogram features (mmap).
Run from microwakeword/ with the microwakeword venv:  python make_features.py
Mirrors vendor/microWakeWord/notebooks/basic_training_notebook.ipynb, parametrised for two sets:
  generated_samples        -> generated_augmented_features       (positives)
  generated_hard_negatives -> generated_negative_features        (near-miss phrases, truth=False)
"""
import os, sys
from mmap_ninja.ragged import RaggedMmap
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips
from microwakeword.audio.spectrograms import SpectrogramGeneration

SETS = {"pos": ("generated_samples", "generated_augmented_features"),
        "neg": ("generated_hard_negatives", "generated_negative_features"),
        "neg2": ("generated_hard_negatives2", "generated_negative_features2"),
        "real": ("real_pos", "real_augmented_features"),
        "slow": ("generated_slow", "generated_slow_features")}
REP = {"real": {"train": 150, "validation": 30, "test": 10}}
which = sys.argv[1:] or list(SETS)

for key in which:
    src, out = SETS[key]
    clips = Clips(input_directory=src, file_pattern="*.wav", max_clip_duration_s=None,
                  remove_silence=False, random_split_seed=10, split_count=0.1)
    augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={"SevenBandParametricEQ": 0.1, "TanhDistortion": 0.1, "PitchShift": 0.1,
                                    "BandStopFilter": 0.1, "AddColorNoise": 0.1, "AddBackgroundNoise": 0.75,
                                    "Gain": 1.0, "RIR": 0.5},
        impulse_paths=["../data/mit_rirs"],
        background_paths=["../data/fma", "../data/audioset_16k"],
        background_min_snr_db=-5, background_max_snr_db=10,
        min_jitter_s=0.195, max_jitter_s=0.205)
    os.makedirs(out, exist_ok=True)
    for split in ["training", "validation", "testing"]:
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "wakeword_mmap")):
            print("skip", d); continue
        name, rep, slide = {"training": ("train", 2, 10), "validation": ("validation", 1, 10), "testing": ("test", 1, 1)}[split]
        spec = SpectrogramGeneration(clips=clips, augmenter=augmenter, slide_frames=slide, step_ms=10)
        RaggedMmap.from_generator(out_dir=os.path.join(d, "wakeword_mmap"),
                                  sample_generator=spec.spectrogram_generator(split=name, repeat=REP.get(key, {}).get(name, rep)),
                                  batch_size=100, verbose=True)
print("FEATURES_DONE")
