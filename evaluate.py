"""
STEP 8

Final evaluation on the TEST songs (271 songs that no model has seen, and that were not used to
choose anything).

1. the final model is chosen from the VALIDATION scores (results/experiments.csv, see
   final_model_name in common.py); it and the CNN-only baseline predict the curve of every test song
   (a whole song at once, also the long full songs)
2. every model (incl. the two baselines from baselines.py) is scored the same way:
     per 0.5 s step : RMSE and CCC of the predicted vs the human valence and arousal curves
     per song       : average of the predicted curve vs average of the human curve (RMSE, CCC)
     mood category  : mood of the predicted average vs mood of the human average
                      (accuracy, and macro F1 = the F1 of each mood averaged, so rare moods count as much)
3. final model only: the mood confusion matrix, and the scores for subgroups of the test songs:
     45 s excerpts vs full songs (annotated in a later year of DEAM)
     raters agreed vs raters disagreed (the half with the smallest / largest valence_std + arousal_std)

Output:
    results/predictions/<model>.csv   every test step: true and predicted valence/arousal
    results/test_metrics.csv          one row per model: all scores
    results/test_songs.csv            one row per test song: human and predicted averages, both moods
    results/confusion_matrix.csv      final model: true mood (rows) vs predicted mood (columns)
    results/subgroups.csv             final model: scores per subgroup
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import MOODS, ccc, final_model_name, mood_category, rmse
from dataset import normalise
from model import MoodModel

device = "cuda" if torch.cuda.is_available() else "cpu"
split_table = pd.read_csv("splits/deam_split.csv").set_index("song_id")
test_ids = split_table[split_table["split"] == "test"].index.tolist()
ratings = pd.read_csv("data/labels/song_labels.csv").set_index("song_id")

# ---------------------------------------------------------------- 1. neural models predict the test songs

experiments = pd.read_csv("results/experiments.csv")
final_name = final_model_name(experiments)
experiments = experiments.set_index("name")
print(f"final model: {final_name} (val CCC {experiments.loc[final_name, 'val_ccc_mean']:.3f})")

for name in [final_name, "cnn_only"]:
    setting = experiments.loc[name]
    model = MoodModel(use_lstm=bool(setting["use_lstm"]), bidirectional=bool(setting["bidirectional"]))
    model.load_state_dict(torch.load(f"checkpoints/{name}.pt", map_location=device))
    model.to(device).eval()
    shift = int(setting["shift"])

    rows = []
    for song_id in test_ids:
        data = np.load(f"data/aligned/{song_id}.npz")
        X, Y, time_s = normalise(data["X"]), data["Y"], data["time_s"]
        if shift > 0:                              # same pairing as in training
            X, Y, time_s = X[:-shift], Y[shift:], time_s[shift:]
        with torch.no_grad():
            prediction = model(torch.from_numpy(X)[None].to(device))[0].cpu().numpy()   # whole song at once
        rows.append(pd.DataFrame({"song_id": song_id, "time_s": time_s,
                                  "valence_true": Y[:, 0], "arousal_true": Y[:, 1],
                                  "valence_pred": prediction[:, 0], "arousal_pred": prediction[:, 1]}))
    pd.concat(rows).round(5).to_csv(f"results/predictions/{name}.csv", index=False)

# ---------------------------------------------------------------- 2. score every model the same way


def song_level(steps):
    """Per song: average of the predicted curve, average of the human curve, and the mood of both."""
    table = steps.groupby("song_id")[["valence_pred", "arousal_pred"]].mean()
    table["valence_true"] = split_table.loc[table.index, "valence_curve"]
    table["arousal_true"] = split_table.loc[table.index, "arousal_curve"]
    table["mood_true"] = split_table.loc[table.index, "mood"]
    table["mood_pred"] = [mood_category(v, a) for v, a in zip(table["valence_pred"], table["arousal_pred"])]
    return table


def scores(steps, songs):
    row = {}
    for dim in ["valence", "arousal"]:
        row[f"step_rmse_{dim}"] = rmse(steps[f"{dim}_pred"].to_numpy(), steps[f"{dim}_true"].to_numpy())
        row[f"step_ccc_{dim}"] = ccc(steps[f"{dim}_pred"].to_numpy(), steps[f"{dim}_true"].to_numpy())
    for dim in ["valence", "arousal"]:
        row[f"song_rmse_{dim}"] = rmse(songs[f"{dim}_pred"].to_numpy(), songs[f"{dim}_true"].to_numpy())
        row[f"song_ccc_{dim}"] = ccc(songs[f"{dim}_pred"].to_numpy(), songs[f"{dim}_true"].to_numpy())
    row["mood_accuracy"] = accuracy_score(songs["mood_true"], songs["mood_pred"])
    row["mood_macro_f1"] = f1_score(songs["mood_true"], songs["mood_pred"], average="macro", labels=MOODS)
    return row


models = [(final_name, "CNN + LSTM"),
          ("cnn_only", "CNN only"),
          ("features_ridge", "MFCC features + ridge"),
          ("mean_baseline", "always the average")]

rows = []
for file_name, label in models:
    steps = pd.read_csv(f"results/predictions/{file_name}.csv")
    rows.append({"model": label, "file": file_name, **scores(steps, song_level(steps))})
metrics = pd.DataFrame(rows)
metrics.round(4).to_csv("results/test_metrics.csv", index=False)

# ---------------------------------------------------------------- 3. final model: moods and subgroups

final_steps = pd.read_csv(f"results/predictions/{final_name}.csv")
final_songs = song_level(final_steps)
final_songs.round(4).to_csv("results/test_songs.csv")

matrix = confusion_matrix(final_songs["mood_true"], final_songs["mood_pred"], labels=MOODS)
pd.DataFrame(matrix, index=[f"true_{m}" for m in MOODS], columns=[f"pred_{m}" for m in MOODS]).to_csv(
    "results/confusion_matrix.csv")

disagreement = ratings.loc[test_ids, "valence_std"] + ratings.loc[test_ids, "arousal_std"]
agreed = disagreement[disagreement <= disagreement.median()].index
groups = [("45 s excerpts", [s for s in test_ids if s <= 2000]),
          ("full songs", [s for s in test_ids if s > 2000]),
          ("raters agreed", list(agreed)),
          ("raters disagreed", [s for s in test_ids if s not in agreed])]
subgroup_rows = []
for group, ids in groups:
    part = final_steps[final_steps["song_id"].isin(ids)]
    subgroup_rows.append({"group": group, "songs": len(ids), "steps": len(part),
                          **scores(part, final_songs.loc[ids])})
subgroups = pd.DataFrame(subgroup_rows)
subgroups.round(4).to_csv("results/subgroups.csv", index=False)

pd.set_option("display.width", 200)
print("\n" + metrics.drop(columns="file").round(3).set_index("model").T.to_string())
print("\nmood confusion matrix (rows = true, columns = predicted):")
print(pd.DataFrame(matrix, index=MOODS, columns=MOODS).to_string())
print("\n" + subgroups[["group", "songs", "steps", "step_ccc_valence", "step_ccc_arousal", "mood_accuracy"]]
      .round(3).to_string(index=False))
