"""
STEP 7

Two simple baselines, to see how much the CNN + LSTM actually adds.
(The third baseline, CNN-only, is trained in train.py as the experiment "cnn_only".)

1. mean baseline: always predicts the average valence and arousal of the training songs.
   Any real model must beat this; its CCC is 0 by definition (a flat line has no shape).

2. hand-crafted features + ridge regression: no deep learning. Every 0.5 s slice is described
   by 40 classic audio numbers, computed from the same log-mel slice the CNN sees:
   20 MFCCs, their average and their spread over the 21 frames. MFCCs summarise the shape of the
   spectrum (timbre: bright / dark, noisy / tonal, ...); MFCC 0 is the overall loudness.
   Ridge regression = linear regression with a penalty on large weights (less overfitting).
   The penalty strength (alpha) is chosen on the validation songs.

Why not DEAM's own openSMILE features? Their files cover the whole original song (e.g. 224 s for
song 2), while our audio and labels are a 45 s excerpt from somewhere inside it, so they don't line up.

Output: results/predictions/<baseline>.csv with song_id, time_s, true and predicted valence/arousal
for every test step (evaluate.py turns these into scores).
"""

import os

import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import ccc

os.makedirs("results/predictions", exist_ok=True)
split_table = pd.read_csv("splits/deam_split.csv")


def slice_features(X):
    """(n_steps, 128, 21) log-mel dB -> (n_steps, 40) hand-crafted features."""
    mfcc = librosa.feature.mfcc(S=X.astype(np.float32), n_mfcc=20)      # (n_steps, 20, 21)
    return np.concatenate([mfcc.mean(axis=2), mfcc.std(axis=2)], axis=1)  # average and spread over time


def load_split(split):
    """Features, labels and (song_id, time_s) of every step of every song in one split."""
    features, labels, keys = [], [], []
    for song_id in split_table.loc[split_table["split"] == split, "song_id"]:
        data = np.load(f"data/aligned/{song_id}.npz")
        features.append(slice_features(data["X"]))
        labels.append(data["Y"])
        keys.append(pd.DataFrame({"song_id": song_id, "time_s": data["time_s"]}))
    return np.concatenate(features), np.concatenate(labels), pd.concat(keys, ignore_index=True)


def save_predictions(name, keys, truth, prediction):
    table = keys.copy()
    table["valence_true"], table["arousal_true"] = truth[:, 0], truth[:, 1]
    table["valence_pred"], table["arousal_pred"] = prediction[:, 0], prediction[:, 1]
    table.round(5).to_csv(f"results/predictions/{name}.csv", index=False)


print("computing features ...")
train_X, train_Y, _ = load_split("train")
val_X, val_Y, _ = load_split("val")
test_X, test_Y, test_keys = load_split("test")
print(f"steps: train {len(train_X)}, val {len(val_X)}, test {len(test_X)}; {train_X.shape[1]} features each")

# ---------------------------------------------------------------- 1. mean baseline

mean_prediction = np.tile(train_Y.mean(axis=0), (len(test_Y), 1))   # the same 2 numbers for every step
save_predictions("mean_baseline", test_keys, test_Y, mean_prediction)

# ---------------------------------------------------------------- 2. features + ridge regression

scaler = StandardScaler().fit(train_X)            # every feature to mean 0, std 1 (train numbers only)
train_X, val_X, test_X = scaler.transform(train_X), scaler.transform(val_X), scaler.transform(test_X)

best_alpha, best_score = None, -1
for alpha in [0.1, 1, 10, 100, 1000, 10000]:
    ridge = Ridge(alpha=alpha).fit(train_X, train_Y)
    prediction = ridge.predict(val_X)
    score = (ccc(prediction[:, 0], val_Y[:, 0]) + ccc(prediction[:, 1], val_Y[:, 1])) / 2
    print(f"alpha {alpha:>6}: validation CCC {score:.3f}")
    if score > best_score:
        best_alpha, best_score = alpha, score

ridge = Ridge(alpha=best_alpha).fit(train_X, train_Y)
save_predictions("features_ridge", test_keys, test_Y, np.clip(ridge.predict(test_X), -1, 1))
print(f"best alpha {best_alpha}; saved results/predictions/mean_baseline.csv and features_ridge.csv")
