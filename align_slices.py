"""
STEP 3

Cut every DEAM spectrogram into 0.5 s slices and pair each slice with its label.

The spectrograms have 42 frames per second (22050 / 525), so 0.5 s = 21 frames.
The label at time t is where the raters' sliders were at that moment, so it describes
the sound they had just heard: the 0.5 s that ENDS at t.
    label at 15.0 s  ->  frames 609 ... 629  (14.5 s to 15.0 s)

The first 15 s of each song have no labels, so they are not used.

Output: one file per song in data/aligned/, e.g. data/aligned/2.npz, containing
    X       (n_steps, 128, 21)  the slices, one per label
    Y       (n_steps, 2)        valence, arousal for each slice (-1 ... +1)
    time_s  (n_steps,)          the label time of each slice
"""

import os

import numpy as np
import pandas as pd

FRAMES_PER_SECOND = 42                   # 22050 samples per second / hop of 525
FRAMES_PER_STEP = 21                     # 0.5 s * 42

SPECTROGRAMS = "data/spectrograms/deam"
LABELS = "data/labels/dynamic_labels.csv"
OUT = "data/aligned"

os.makedirs(OUT, exist_ok=True)

labels = pd.read_csv(LABELS)             # columns: song_id, time_s, valence, arousal

for song_id, song_labels in labels.groupby("song_id"):    # one song at a time
    spectrogram = np.load(os.path.join(SPECTROGRAMS, str(song_id) + ".npy"))   # (128, frames)

    slices = []
    for t in song_labels["time_s"]:
        end = int(round(t * FRAMES_PER_SECOND))           # 15.0 s -> frame 630
        start = end - FRAMES_PER_STEP                     # 630 - 21 = 609
        slices.append(spectrogram[:, start:end])          # all 128 mel bands, 21 frames

    X = np.stack(slices)                                  # list of (128, 21) -> (n_steps, 128, 21)
    Y = song_labels[["valence", "arousal"]].to_numpy(dtype=np.float32)        # (n_steps, 2)
    time_s = song_labels["time_s"].to_numpy(dtype=np.float32)

    np.savez(os.path.join(OUT, str(song_id) + ".npz"), X=X, Y=Y, time_s=time_s)

print("done:", labels["song_id"].nunique(), "songs saved in", OUT)
