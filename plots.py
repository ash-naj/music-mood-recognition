"""
STEP 10

All figures for the presentation, saved in results/figures/:

    1_deam_moods.png          every DEAM song (average of its human curve) with the 4 mood quadrants
    2_training.png            validation score per epoch, for every experiment
    3_example_curves.png      predicted vs human mood curves for 4 test songs, one per mood
    4_model_comparison.png    test CCC of the final model and the baselines
    5_confusion_matrix.png    true vs predicted mood (test songs)
    6_fma_genre_map.png       average valence and arousal of every FMA genre
    7_fma_mood_shares.png     share of each mood per FMA genre
    8_fma_example_curves.png  mood curves of FMA clips from 4 different genres
    9_spectrogram.png         what the model sees: the log-mel slices of one song and its human labels
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import MOODS, final_model_name

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)

VALENCE_COLOR = "#257de0"                          # blue
AROUSAL_COLOR = "#f47230"                          # orange
HUMAN_COLOR = "#555555"                            # gray: the human labels
MOOD_COLORS = {"happy": "#f2a600", "calm": "#00b894", "sad": "#257de0", "tense": "#ec4647"}
GRID = "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}")
    plt.close(fig)
    print("saved", f"{OUT}/{name}")


def draw_quadrants(ax):
    """The cross at (0, 0) and the 4 mood names in the corners."""
    ax.axhline(0, color="#999999", linewidth=1)
    ax.axvline(0, color="#999999", linewidth=1)
    for name, x, y in [("happy", 0.95, 0.95), ("tense", -0.95, 0.95), ("sad", -0.95, -0.95), ("calm", 0.95, -0.95)]:
        ax.text(x, y, name, ha="right" if x > 0 else "left", va="top" if y > 0 else "bottom",
                fontsize=12, fontweight="bold", color="#333333")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("valence  (negative → positive)")
    ax.set_ylabel("arousal  (calm → energetic)")
    ax.set_aspect("equal")


split_table = pd.read_csv("splits/deam_split.csv")
experiments = pd.read_csv("results/experiments.csv")
final_name = final_model_name(experiments)

# ---------------------------------------------------------------- 1. DEAM songs and mood quadrants

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(split_table["valence_curve"], split_table["arousal_curve"], s=10, color=VALENCE_COLOR, alpha=0.5,
           linewidths=0)
draw_quadrants(ax)
counts = split_table["mood"].value_counts()
ax.set_title("DEAM: average of each song's human mood curve (n = 1,802)\n"
             + ",  ".join(f"{m} {counts[m]}" for m in MOODS), fontsize=11)
save(fig, "1_deam_moods.png")

# ---------------------------------------------------------------- 2. training curves

fig, ax = plt.subplots(figsize=(8, 4.5))
colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
for color, name in zip(colors, experiments["name"]):
    log = pd.read_csv(f"results/train_logs/{name}.csv")
    ax.plot(log["epoch"], log["val_ccc_mean"], color=color, linewidth=2, label=name)
    best = log.loc[log["val_ccc_mean"].idxmax()]
    ax.plot(best["epoch"], best["val_ccc_mean"], "o", color=color, markersize=7, markeredgecolor="white")
ax.set_xlabel("epoch")
ax.set_ylabel("validation CCC (mean of valence and arousal)")
ax.set_title("Training: validation score per epoch (dot = best epoch, the one that is kept)")
ax.legend(frameon=False, loc="lower right")
save(fig, "2_training.png")

# ---------------------------------------------------------------- 3. example mood curves (test songs)

predictions = pd.read_csv(f"results/predictions/{final_name}.csv")
test_songs = pd.read_csv("results/test_songs.csv").set_index("song_id")
# one test excerpt per mood: the song deepest inside its quadrant according to the HUMAN curve
# (chosen without looking at the model's prediction, so this is not cherry-picking good results)
excerpts = test_songs[test_songs.index < 2001]
direction = {"happy": (1, 1), "calm": (1, -1), "sad": (-1, -1), "tense": (-1, 1)}
examples = []
for mood in MOODS:
    candidates = excerpts[excerpts["mood_true"] == mood]
    dv, da = direction[mood]
    examples.append((dv * candidates["valence_true"] + da * candidates["arousal_true"]).idxmax())

fig, axes = plt.subplots(len(examples), 2, figsize=(11, 10), sharex=True, sharey=True)
for row, song_id in enumerate(examples):
    song = predictions[predictions["song_id"] == song_id]
    for col, (dim, color) in enumerate([("valence", VALENCE_COLOR), ("arousal", AROUSAL_COLOR)]):
        ax = axes[row, col]
        ax.plot(song["time_s"], song[f"{dim}_true"], color=HUMAN_COLOR, linewidth=2, label="human raters")
        ax.plot(song["time_s"], song[f"{dim}_pred"], color=color, linewidth=2, label="model")
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_ylim(-1, 1)
        ax.set_title(f"song {song_id}: {dim}  (true mood: {test_songs.loc[song_id, 'mood_true']}, "
                     f"predicted: {test_songs.loc[song_id, 'mood_pred']})", fontsize=9.5)
        if row == 0:
            ax.legend(frameon=False, loc="upper left", fontsize=8.5)
for ax in axes[-1]:
    ax.set_xlabel("time in the song (s)")
fig.suptitle("Mood curves of 4 test songs (one per mood): model (colour) vs human raters (gray)", fontsize=12)
fig.tight_layout()
save(fig, "3_example_curves.png")

# ---------------------------------------------------------------- 4. model comparison

metrics = pd.read_csv("results/test_metrics.csv")
names = metrics["model"].tolist()
y = np.arange(len(metrics))
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(y - 0.2, metrics["step_ccc_valence"], height=0.38, color=VALENCE_COLOR, label="valence")
ax.barh(y + 0.2, metrics["step_ccc_arousal"], height=0.38, color=AROUSAL_COLOR, label="arousal")
for i, (v, a) in enumerate(zip(metrics["step_ccc_valence"], metrics["step_ccc_arousal"])):
    ax.text(max(v, 0) + 0.01, i - 0.2, f"{v:.2f}", va="center", fontsize=9)
    ax.text(max(a, 0) + 0.01, i + 0.2, f"{a:.2f}", va="center", fontsize=9)
ax.set_yticks(y, names)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("CCC on the test songs, per 0.5 s  (1 = perfect, 0 = no agreement)")
ax.set_title("CNN + LSTM vs the baselines")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower right")
save(fig, "4_model_comparison.png")

# ---------------------------------------------------------------- 5. confusion matrix

matrix = pd.read_csv("results/confusion_matrix.csv", index_col=0).to_numpy()
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.imshow(matrix, cmap="Blues")
for i in range(4):
    for j in range(4):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=12,
                color="white" if matrix[i, j] > matrix.max() / 2 else "#191919")
ax.set_xticks(range(4), MOODS)
ax.set_yticks(range(4), MOODS)
ax.set_xlabel("predicted mood")
ax.set_ylabel("true mood (human curve)")
ax.grid(False)
final_row = metrics.iloc[0]
ax.set_title(f"Test songs: accuracy {final_row['mood_accuracy']:.0%}, macro F1 {final_row['mood_macro_f1']:.2f}")
save(fig, "5_confusion_matrix.png")

# ---------------------------------------------------------------- 6. FMA genre map

genres = pd.read_csv("results/fma_genres.csv")
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(genres["valence"], genres["arousal"], s=np.sqrt(genres["clips"]) * 6, color=VALENCE_COLOR,
           alpha=0.7, edgecolor="white", linewidth=1.5)
# labels next to their dot; a few genres sit close together, so their labels are moved by hand
label_offset = {"Spoken": (-8, 6, "right"), "Old-Time / Historic": (-8, -14, "right"), "Folk": (8, 4, "left"),
                "Pop": (-8, 4, "right"), "Blues": (8, -10, "left"), "Electronic": (10, 8, "left")}
for _, g in genres.iterrows():
    dx, dy, align = label_offset.get(g["genre"], (8, 4, "left"))
    ax.annotate(f"{g['genre']} ({g['clips']})", (g["valence"], g["arousal"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.5, ha=align)
ax.axhline(0, color="#999999", linewidth=1)
ax.axvline(0, color="#999999", linewidth=1)
pad = 0.08
ax.set_xlim(genres["valence"].min() - 0.2, genres["valence"].max() + 0.2)
ax.set_ylim(genres["arousal"].min() - pad, genres["arousal"].max() + pad)
ax.set_xlabel("average valence  (negative → positive)")
ax.set_ylabel("average arousal  (calm → energetic)")
ax.set_title("FMA: average predicted mood per genre (dot size = number of clips)")
save(fig, "6_fma_genre_map.png")

# ---------------------------------------------------------------- 7. FMA mood shares per genre

genres = genres.sort_values("happy_%")
fig, ax = plt.subplots(figsize=(9, 6.5))
left = np.zeros(len(genres))
for mood in MOODS:
    ax.barh(genres["genre"], genres[f"{mood}_%"], left=left, color=MOOD_COLORS[mood], label=mood,
            edgecolor="white", linewidth=1)
    left += genres[f"{mood}_%"].to_numpy()
for i, (_, g) in enumerate(genres.iterrows()):
    ax.text(101, i, f"n = {g['clips']}", va="center", fontsize=8.5, color="#666666")
ax.set_xlim(0, 112)
ax.set_xlabel("% of clips")
ax.set_title("FMA: predicted mood of the clips, per genre")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.04))
save(fig, "7_fma_mood_shares.png")

# ---------------------------------------------------------------- 8. FMA example curves

clips = pd.read_csv("results/fma_predictions.csv")
saved = np.load("results/fma_curves.npz")
all_curves = saved["curves"].astype(np.float32)   # read once: every saved["..."] would unpack the file again
row_of = {track_id: i for i, track_id in enumerate(saved["track_ids"])}
time_s = np.arange(60) * 0.5 + 0.5                 # slice k ends at (k + 1) * 0.5 s

fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
for ax, genre in zip(axes.flat, ["Classical", "Electronic", "Folk", "Rock"]):
    # the clip whose curve moves the most within this genre: shows that the mood changes over time
    in_genre = clips[clips["genre"] == genre]["track_id"]
    movement = [all_curves[row_of[t]].std(axis=0).sum() for t in in_genre]
    track_id = in_genre.iloc[int(np.argmax(movement))]
    curve = all_curves[row_of[track_id]]
    ax.plot(time_s, curve[:, 0], color=VALENCE_COLOR, linewidth=2, label="valence")
    ax.plot(time_s, curve[:, 1], color=AROUSAL_COLOR, linewidth=2, label="arousal")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_title(f"{genre}: track {track_id}", fontsize=10)
axes[0, 0].legend(frameon=False, loc="upper left")
for ax in axes[-1]:
    ax.set_xlabel("time in the clip (s)")
fig.suptitle("Predicted mood curves of FMA clips (no human labels exist for these)", fontsize=12)
fig.tight_layout()
save(fig, "8_fma_example_curves.png")

# ---------------------------------------------------------------- 9. what the model sees

SONG = 387                                         # a 45 s excerpt whose mood changes a lot
data = np.load(f"data/aligned/{SONG}.npz")          # 60 slices of (128 mel bands, 21 frames)
X, Y, label_time = data["X"].astype(np.float32), data["Y"], data["time_s"]
picture = np.concatenate(list(X), axis=1)          # the slices side by side again: (128, 60 * 21)
start, end = label_time[0] - 0.5, label_time[-1]   # the first slice starts 0.5 s before the first label

fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
top.imshow(picture, origin="lower", aspect="auto", cmap="magma", extent=[start, end, 0, 128])
top.grid(False)
k = 20                                              # mark one slice and its label
top.add_patch(plt.Rectangle((label_time[k] - 0.5, 0), 0.5, 128, fill=False, edgecolor="white", linewidth=2))
top.set_ylabel("mel band (low → high pitch)")
top.set_title(f"Song {SONG} as log-mel spectrogram: 42 frames per second, cut into 0.5 s slices of 128 × 21 "
              f"(white box = the slice for the label at {label_time[k]:.1f} s)", fontsize=10)
bottom.plot(label_time, Y[:, 0], color=VALENCE_COLOR, linewidth=2, label="valence (human)")
bottom.plot(label_time, Y[:, 1], color=AROUSAL_COLOR, linewidth=2, label="arousal (human)")
bottom.axvline(label_time[k], color="#999999", linewidth=1, linestyle="--")
bottom.axhline(0, color="#999999", linewidth=0.8)
bottom.set_ylim(-1, 1)
bottom.set_xlabel("time in the song (s)")
bottom.legend(frameon=False, loc="lower left", ncol=2)
fig.tight_layout()
save(fig, "9_spectrogram.png")
