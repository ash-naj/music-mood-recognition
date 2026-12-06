"""
STEP 6b

Train the models. Every experiment is trained the same way:
    loss       = MSE + (1 - CCC)      (MSE: be close to the labels, CCC: follow the shape of the curve)
    optimizer  = Adam, learning rate 0.001, halved whenever 3 epochs in a row brought no improvement
    after every epoch the model is scored on the VALIDATION songs (mean CCC of valence and arousal);
    the best epoch is saved, and training stops when 10 epochs in a row brought no improvement.

The test songs are not used here at all: they are only for the final evaluation (step 8).

Run all experiments:   python train.py
Run one experiment:    python train.py cnn_lstm_bi

Output:
    checkpoints/<name>.pt              the best weights of each experiment (about 0.5 MB each)
    results/train_logs/<name>.csv      loss and validation scores of every epoch
    results/experiments.csv            the best validation score of every experiment
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import ccc, rmse
from dataset import DeamDataset
from model import MoodModel, ccc_loss

SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 0.001
MAX_EPOCHS = 80
PATIENCE = 10                                      # stop after this many epochs without improvement

# name: (use_lstm, bidirectional, shift, weighted)
EXPERIMENTS = {
    "cnn_lstm_bi":          (True,  True,  0, False),   # main model
    "cnn_lstm_uni":         (True,  False, 0, False),   # LSTM reads only forwards
    "cnn_lstm_bi_shift2":   (True,  True,  2, False),   # labels 1 s later (rater reaction delay)
    "cnn_lstm_bi_weighted": (True,  True,  0, True),    # songs where raters agreed count more
    "cnn_only":             (False, False, 0, False),   # baseline: no LSTM
}

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True          # the GPU gives the same result every run
torch.backends.cudnn.benchmark = False
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results/train_logs", exist_ok=True)

# rater agreement per song, for the weighted experiment: small std = the raters agreed.
# weight = 1 / disagreement, scaled so that the average training song has weight 1
songs = pd.read_csv("data/labels/song_labels.csv").set_index("song_id")
split_table = pd.read_csv("splits/deam_split.csv")
weight_of_song = 1 / (songs["valence_std"] + songs["arousal_std"])
weight_of_song = weight_of_song / weight_of_song.loc[split_table.loc[split_table["split"] == "train", "song_id"]].mean()


def predict(model, loader):
    """Run the model on every sequence of a loader; return all predictions and labels as (n, 2) arrays."""
    model.eval()                                   # evaluation mode: dropout off
    predictions, labels = [], []
    with torch.no_grad():                          # no learning here, so no gradients needed
        for X, Y, song_id in loader:
            predictions.append(model(X.to(device)).cpu().numpy().reshape(-1, 2))
            labels.append(Y.numpy().reshape(-1, 2))
    return np.concatenate(predictions), np.concatenate(labels)


def train(name):
    use_lstm, bidirectional, shift, weighted = EXPERIMENTS[name]
    print(f"\n=== {name}: lstm={use_lstm} bidirectional={bidirectional} shift={shift} weighted={weighted}")

    torch.manual_seed(SEED)                        # same starting weights and same shuffling every run
    np.random.seed(SEED)

    train_data = DeamDataset("train", shift=shift)
    val_data = DeamDataset("val", shift=shift)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    model = MoodModel(use_lstm=use_lstm, bidirectional=bidirectional).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # smaller steps once progress stalls: learning rate x 0.5 after 3 epochs without a better val score
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_score, best_epoch, log = -1.0, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()

        # ---- one pass over all training sequences
        model.train()                              # training mode: dropout on
        losses = []
        for X, Y, song_id in train_loader:
            X, Y = X.to(device), Y.to(device)
            prediction = model(X)                  # (batch, T, 2)

            squared_error = ((prediction - Y) ** 2).mean(dim=(1, 2))   # one number per sequence
            if weighted:                           # songs with agreeing raters count more
                weights = weight_of_song.loc[song_id.numpy()].to_numpy()
                squared_error = squared_error * torch.tensor(weights, dtype=torch.float32, device=device)
            loss = squared_error.mean() + ccc_loss(prediction, Y)

            optimizer.zero_grad()                  # forget the gradients of the previous batch
            loss.backward()                        # how should every weight change to lower the loss?
            optimizer.step()                       # change the weights a little in that direction
            losses.append(loss.item())

        # ---- score on the validation songs
        prediction, truth = predict(model, val_loader)
        val_ccc_v, val_ccc_a = ccc(prediction[:, 0], truth[:, 0]), ccc(prediction[:, 1], truth[:, 1])
        val_rmse_v, val_rmse_a = rmse(prediction[:, 0], truth[:, 0]), rmse(prediction[:, 1], truth[:, 1])
        score = (val_ccc_v + val_ccc_a) / 2
        scheduler.step(score)

        log.append({"epoch": epoch, "train_loss": np.mean(losses), "val_rmse_valence": val_rmse_v,
                    "val_rmse_arousal": val_rmse_a, "val_ccc_valence": val_ccc_v,
                    "val_ccc_arousal": val_ccc_a, "val_ccc_mean": score})
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.3f}  val CCC valence {val_ccc_v:.3f} "
              f"arousal {val_ccc_a:.3f}  lr {optimizer.param_groups[0]['lr']:.5f}  ({time.time() - start:.1f} s)")

        if score > best_score:                     # new best: keep these weights
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), f"checkpoints/{name}.pt")
        elif epoch - best_epoch >= PATIENCE:       # no improvement for PATIENCE epochs: stop
            print(f"early stop, best epoch {best_epoch}")
            break

    log = pd.DataFrame(log)
    log.to_csv(f"results/train_logs/{name}.csv", index=False)
    best = log[log["epoch"] == best_epoch].iloc[0]
    return {"name": name, "use_lstm": use_lstm, "bidirectional": bidirectional, "shift": shift,
            "weighted": weighted, "best_epoch": best_epoch,
            "val_rmse_valence": best["val_rmse_valence"], "val_rmse_arousal": best["val_rmse_arousal"],
            "val_ccc_valence": best["val_ccc_valence"], "val_ccc_arousal": best["val_ccc_arousal"],
            "val_ccc_mean": best["val_ccc_mean"]}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(EXPERIMENTS)

    # keep the results of experiments that are not re-run now
    summary_path = "results/experiments.csv"
    rows = {}
    if os.path.exists(summary_path):
        for row in pd.read_csv(summary_path).to_dict("records"):
            rows[row["name"]] = row

    for name in names:
        rows[name] = train(name)
        pd.DataFrame(rows.values()).round(4).to_csv(summary_path, index=False)

    print("\n" + pd.DataFrame(rows.values()).round(3).to_string(index=False))
