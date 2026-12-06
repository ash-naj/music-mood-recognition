"""
STEP 4

1. give every DEAM song one of the 4 mood categories (happy, calm, sad, tense), from the average
   of its 0.5 s valence and arousal curve: the same thing the model will predict (curve -> average -> mood).
   (Why not the song's overall 1-9 rating? It was given separately and sits on a different scale:
   the curves are on average about 0.12 higher in valence and 0.18 higher in arousal, so the moods
   would not match what the model is trained on. The numbers are printed below.)
2. split the songs into train (70 %), validation (15 %) and test (15 %)
3. compute the normalisation numbers (mean and std of every mel band) from the TRAIN songs only

The split is done by song, never by slice: the slices of one song sound almost the same, so if
some of them were in train and others in test, the test would partly be songs the model already knows.

Output (small files, committed to git so everybody uses the same split):
    splits/deam_split.csv   song_id, valence_curve, arousal_curve (averages), mood, split
    splits/norm_stats.npz   mean (128,), std (128,)
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import mood_category

SEED = 42
os.makedirs("splits", exist_ok=True)

# ---------------------------------------------------------------- 1. mood category per song

curves = pd.read_csv("data/labels/dynamic_labels.csv")
songs = curves.groupby("song_id")[["valence", "arousal"]].mean().reset_index()     # one average per song
songs.columns = ["song_id", "valence_curve", "arousal_curve"]

moods = []
for i in range(len(songs)):
    moods.append(mood_category(songs["valence_curve"][i], songs["arousal_curve"][i]))
songs["mood"] = moods

ratings = pd.read_csv("data/labels/song_labels.csv").set_index("song_id").loc[songs["song_id"]]
print(f"curve average minus overall rating: valence {np.mean(songs['valence_curve'].values - ratings['valence_mean'].values):+.3f}, "
      f"arousal {np.mean(songs['arousal_curve'].values - ratings['arousal_mean'].values):+.3f}")

print("songs per mood:")
print(songs["mood"].value_counts().to_string())

# ---------------------------------------------------------------- 2. train / validation / test

# first 70 % train and 30 % rest, then the rest half and half into validation and test.
# stratify = keep the same share of each group in every part. The groups are mood + song type:
# calm and tense are rare, and the 58 full songs were annotated in a later year and behave differently,
# so both must be spread evenly (e.g. "sad / full song" is split 70 / 15 / 15 like everything else).
songs["group"] = songs["mood"] + " / " + (songs["song_id"] > 2000).map({True: "full song", False: "excerpt"})
train_ids, rest_ids = train_test_split(songs["song_id"], test_size=0.30,
                                       stratify=songs["group"], random_state=SEED)
rest_groups = songs.set_index("song_id").loc[rest_ids, "group"]
val_ids, test_ids = train_test_split(rest_ids, test_size=0.50,
                                     stratify=rest_groups, random_state=SEED)

songs["split"] = "train"
songs.loc[songs["song_id"].isin(val_ids), "split"] = "val"
songs.loc[songs["song_id"].isin(test_ids), "split"] = "test"

songs[["song_id", "valence_curve", "arousal_curve", "mood", "split"]].round(5).to_csv("splits/deam_split.csv", index=False)

print("\nsongs per split and mood:")
print(pd.crosstab(songs["split"], songs["mood"], margins=True).to_string())
print("full songs per split:", songs[songs["song_id"] > 2000]["split"].value_counts().to_dict())

# ---------------------------------------------------------------- 3. normalisation numbers

# the mean and std of each of the 128 mel bands, over every frame of every TRAIN song.
# we add up sum(x) and sum(x^2) song by song, then: mean = sum / n,  std = sqrt(sum_sq / n - mean^2)
band_sum = np.zeros(128)
band_sum_sq = np.zeros(128)
n_values = 0

for song_id in songs.loc[songs["split"] == "train", "song_id"]:
    X = np.load(f"data/aligned/{song_id}.npz")["X"].astype(np.float64)   # (n_steps, 128, 21)
    band_sum += X.sum(axis=(0, 2))                  # add up over steps and frames, keep the bands
    band_sum_sq += (X ** 2).sum(axis=(0, 2))
    n_values += X.shape[0] * X.shape[2]             # how many values each band got

mean = band_sum / n_values
std = np.sqrt(band_sum_sq / n_values - mean ** 2)

np.savez("splits/norm_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))
print(f"\nnormalisation: band means {mean.min():.1f} ... {mean.max():.1f} dB, "
      f"band stds {std.min():.1f} ... {std.max():.1f} dB")
print("saved splits/deam_split.csv and splits/norm_stats.npz")
