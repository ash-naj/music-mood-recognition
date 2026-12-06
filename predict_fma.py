"""
STEP 9

Run the final model on all FMA clips (unlabelled real-world music) and compare the genres.

For every clip: the mood curve (60 values of 0.5 s for valence and arousal), its average, and the
mood category of that average (same rule as for DEAM). Then per genre: how many clips, the average
valence and arousal, and the share of each mood.

FMA "medium" = the tracks whose subset in tracks.csv is "small" or "medium" (8,000 + 17,000):
the small subset is part of the medium one.

Output:
    results/fma_predictions.csv   track_id, genre, valence, arousal, mood (one row per clip)
    results/fma_curves.npz        track_ids (n,), curves (n, 60, 2): the full mood curve of every clip
    results/fma_genres.csv        one row per genre: clips, average valence/arousal, % of each mood
"""

import glob
import os

import numpy as np
import pandas as pd
import torch

from common import MOODS, final_model_name, mood_category
from dataset import load_fma_clip
from model import MoodModel

BATCH = 64                                         # clips per forward pass
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- the final model (same choice as in evaluate.py)

experiments = pd.read_csv("results/experiments.csv").set_index("name")
final_name = final_model_name(experiments.reset_index())
model = MoodModel(use_lstm=True, bidirectional=bool(experiments.loc[final_name, "bidirectional"]))
model.load_state_dict(torch.load(f"checkpoints/{final_name}.pt", map_location=device))
model.to(device).eval()
print("model:", final_name)

# ---------------------------------------------------------------- genre of every track

tracks = pd.read_csv("data/fma/fma_metadata/tracks.csv", index_col=0, header=[0, 1], low_memory=False)
medium = tracks[tracks[("set", "subset")].isin(["small", "medium"])]
genre_of = medium[("track", "genre_top")]
print("tracks in FMA medium:", len(medium))

# ---------------------------------------------------------------- predict every clip

paths = sorted(glob.glob("data/spectrograms/fma/*.npy"))
track_ids, curves = [], []
for start in range(0, len(paths), BATCH):
    batch_paths = paths[start:start + BATCH]
    X = np.stack([load_fma_clip(p) for p in batch_paths])            # (batch, 60, 128, 21)
    with torch.no_grad():
        curves.append(model(torch.from_numpy(X).to(device)).cpu().numpy())
    track_ids += [int(os.path.basename(p).replace(".npy", "")) for p in batch_paths]
    if start % (BATCH * 50) == 0:
        print(f"{start} / {len(paths)}")

curves = np.concatenate(curves)                    # (n, 60, 2)
np.savez_compressed("results/fma_curves.npz", track_ids=np.array(track_ids), curves=curves.astype(np.float16))

clips = pd.DataFrame({"track_id": track_ids,
                      "genre": genre_of.loc[track_ids].to_numpy(),
                      "valence": curves[:, :, 0].mean(axis=1),
                      "arousal": curves[:, :, 1].mean(axis=1)})
clips["mood"] = [mood_category(v, a) for v, a in zip(clips["valence"], clips["arousal"])]
clips.round(4).to_csv("results/fma_predictions.csv", index=False)

# ---------------------------------------------------------------- per genre

genres = clips.groupby("genre").agg(clips=("track_id", "count"),
                                    valence=("valence", "mean"), arousal=("arousal", "mean"))
for mood in MOODS:
    genres[f"{mood}_%"] = clips.groupby("genre")["mood"].apply(lambda m: 100 * (m == mood).mean())
genres = genres.sort_values("clips", ascending=False)
genres.round(3).to_csv("results/fma_genres.csv")

print(f"\n{len(clips)} clips predicted. Overall mood shares:")
print((clips["mood"].value_counts(normalize=True) * 100).round(1).to_string())
print("\n" + genres.round(2).to_string())
