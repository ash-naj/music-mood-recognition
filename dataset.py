"""
STEP 5

PyTorch datasets: they hand the model its input (spectrogram slices) and, for DEAM, the answers.

DeamDataset("train" / "val" / "test")
    every item is one sequence of SEQ_LEN slices of 0.5 s:
        X  (SEQ_LEN, 128, 21)  normalised slices
        Y  (SEQ_LEN, 2)        valence, arousal of each slice
        song_id
    a 45 s excerpt is exactly one item (60 slices). The 58 full songs are cut into consecutive
    pieces of 60 slices (the leftover at the end is dropped), so all items have the same length
    and can be stacked into one batch.

    shift (experiment): pair each label with the slice `shift` steps EARLIER, because raters
    move their slider a moment after they hear something. shift = 2 means 1 s of delay.
    The first `shift` labels of each song then have no slice and are dropped (so SEQ_LEN - shift).

load_fma_clip(path)
    one FMA clip as (60, 128, 21) normalised slices: FMA has no labels and no 15 s offset,
    so the clip is simply cut into 60 pieces of 21 frames from the start.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SEQ_LEN = 60                                       # 60 slices = 30 s
FRAMES_PER_STEP = 21                               # 0.5 s

norm = np.load("splits/norm_stats.npz")
MEAN = norm["mean"][:, None]                       # (128, 1): one number per mel band
STD = norm["std"][:, None]


def normalise(X):
    """(..., 128, 21) dB values -> every mel band around 0 with a spread of about 1."""
    return ((X.astype(np.float32) - MEAN) / STD).astype(np.float32)


class DeamDataset(Dataset):
    def __init__(self, split, shift=0):
        split_table = pd.read_csv("splits/deam_split.csv")
        song_ids = split_table.loc[split_table["split"] == split, "song_id"]
        length = SEQ_LEN - shift

        self.items = []                            # list of (X, Y, song_id), all kept in memory
        for song_id in song_ids:
            data = np.load(f"data/aligned/{song_id}.npz")
            X = normalise(data["X"])               # (n_steps, 128, 21)
            Y = data["Y"]                          # (n_steps, 2)

            if shift > 0:
                X = X[:-shift]                     # slice i ...
                Y = Y[shift:]                      # ... now goes with label i + shift

            for start in range(0, len(Y) - length + 1, length):   # 0, 60, 120, ... (one piece for an excerpt)
                self.items.append((X[start:start + length], Y[start:start + length], song_id))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        X, Y, song_id = self.items[i]
        return torch.from_numpy(X), torch.from_numpy(Y), song_id


def load_fma_clip(path):
    spectrogram = np.load(path)                    # (128, about 1260)
    needed = SEQ_LEN * FRAMES_PER_STEP             # 1260 frames = 30 s
    if spectrogram.shape[1] < needed:              # a few clips are 1 frame short: repeat the last frame
        missing = needed - spectrogram.shape[1]
        spectrogram = np.concatenate([spectrogram, np.repeat(spectrogram[:, -1:], missing, axis=1)], axis=1)
    spectrogram = spectrogram[:, :needed]

    slices = [spectrogram[:, k * FRAMES_PER_STEP:(k + 1) * FRAMES_PER_STEP] for k in range(SEQ_LEN)]
    return normalise(np.stack(slices))             # (60, 128, 21)


if __name__ == "__main__":                         # quick check: python dataset.py
    for split in ["train", "val", "test"]:
        data = DeamDataset(split)
        X, Y, song_id = data[0]
        print(f"{split:5s}: {len(data):4d} sequences, X {tuple(X.shape)}, Y {tuple(Y.shape)}, "
              f"X mean {X.mean():+.2f} std {X.std():.2f}")
    clip = load_fma_clip("data/spectrograms/fma/000002.npy")
    print("fma clip:", clip.shape)
