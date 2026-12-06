<div align="center">

# 🎵 Music Mood Recognition from Audio

**A CNN + LSTM that listens to a song and draws its mood curve, every half second.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![R](https://img.shields.io/badge/R-base-276DC3?logo=r&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-1.0-8A2BE2)
![Status](https://img.shields.io/badge/status-data%20prep%20done%20(steps%200–3)-yellow)

Intro to AI Lab · Group project · Arshia Najmaei, Gleb Matyushev, Aliyev Huseyn, Mykyta Kulakov

</div>

---

A CNN + LSTM model listens to a song and predicts **valence** (negative ↔ positive) and **arousal** (calm ↔ energetic)
every 0.5 s. This gives a mood curve. Averaging the curve gives one mood category per song: *happy/upbeat*,
*calm/chill*, *sad* or *tense/angry*. We train and test on **DEAM**, then run the model on **FMA** to compare mood
across genres. The full proposal is in [`Proposal.pdf`](Proposal.pdf).

```
            arousal ↑  (energetic)
   tense/angry   │   happy/upbeat
  ───────────────┼───────────────→ valence (positive)
       sad       │   calm/chill
            (calm)
```

---

## 📍 Where we are (read this first)

> **If you are an AI assistant picking up this repository:** this section and the **Handoff** section below are the
> complete current state. Steps 0–3 (all data preparation up to paired slices/labels) are **done and verified**;
> steps 4–10 are **not started**. Do not regenerate the finished data unless it is missing. The checklist under
> **Progress** is the source of truth: tick items (`[x]`) and update the pipeline table as you finish them.
>
> **Two kinds of label, don't mix them up:** *valence/arousal labels* are the raters' numbers (done, in
> `data/labels/` and `data/aligned/`); *mood categories* are the 4 words we derive from them (not done yet, step 4).

*Last updated: 6 December 2026.*

### The pipeline at a glance

| Step | File | Input | Output | Status |
|---|---|---|---|---|
| 0 | `download_data.sh` | internet | `data/deam/`, `data/fma/` (~28 GB) | ✅ done |
| 1 | `make_spectrograms.py` | MP3s | `data/spectrograms/{deam,fma}/*.npy` | ✅ done |
| 2 | `prepare_labels.R` | DEAM annotation CSVs | `data/labels/*.csv` (valence/arousal) | ✅ done |
| 3 | `align_slices.py` | spectrograms + labels | `data/aligned/*.npz` (slice, label) pairs | ✅ done |
| 4 | `make_split.py` *(to write)* | `data/labels/song_labels.csv`, `data/aligned/` | `splits/deam_split.csv`, `splits/norm_stats.npz` | ⏳ **next** |
| 5 | `dataset.py` *(to write)* | `data/aligned/`, `splits/` | PyTorch `Dataset`s for DEAM and FMA | ⏳ |
| 6 | `model.py`, `train.py` *(to write)* | step 5 | `checkpoints/*.pt`, `results/train_log.csv` | ⏳ |
| 7 | `baselines.py` *(to write)* | step 5, `data/deam/features/` | baseline scores | ⏳ |
| 8 | `evaluate.py` *(to write)* | best checkpoint, test split | `results/test_metrics.csv`, confusion matrix | ⏳ |
| 9 | `predict_fma.py` *(to write)* | best checkpoint, `data/spectrograms/fma/` | `results/fma_predictions.csv` | ⏳ |
| 10 | `plots.py` + slides *(to write)* | `results/` | figures, presentation | ⏳ |

### What has been done so far

1. **Data downloaded and verified.** DEAM: 1,802 songs (1,744 excerpts of 45 s, IDs 2–2000; 58 full songs,
   IDs 2001–2058) with crowd-sourced valence/arousal. FMA medium: 25,000 clips of 30 s, 16 top-level genres.
   `data/` is **not in git** (37 GB). The part needed for steps 4–10 (~8 GB) is in the
   [`data-v1` release](https://github.com/ash-naj/music-mood-recognition/releases/tag/data-v1): see **Getting the data**.
2. **Audio → log-mel spectrograms** (`make_spectrograms.py`). Settings are fixed and must stay the same for
   DEAM and FMA:
   - 22,050 Hz mono, `n_fft` 2048, `hop` 525, 128 mel bands, `power_to_db(ref=1.0)` (absolute dB, so loudness
     survives, which matters for arousal), saved as float16, shape `(128, frames)`.
   - **hop 525 at 22,050 Hz = 42 frames per second = exactly 21 frames per 0.5 s label.** This is why the
     odd-looking hop was chosen: every label lines up with a whole number of frames.
   - Results: 1,802 / 1,802 DEAM files; 24,980 / 25,000 FMA files (the 20 broken MP3s ship broken with FMA,
     listed in `data/spectrograms/fma_failed.txt`). FMA spectrograms are 1,259–1,261 frames (≈ 30 s).
3. **Valence/arousal labels cleaned** (`prepare_labels.R`, base R, no packages, written to be read line by line):
   - `data/labels/dynamic_labels.csv` — 129,995 rows: `song_id, time_s, valence, arousal`, one row per song per
     0.5 s, values −1…+1. DEAM's curves **start at 15.0 s** (the first 15 s were not annotated).
   - `data/labels/song_labels.csv` — 1,802 rows: `song_id, valence_mean, valence_std, arousal_mean, arousal_std,
     n_steps, full_song`. The original 1–9 song ratings were rescaled with (x − 5) / 4 to match the curves;
     `*_std` is the disagreement between raters (same scale).
   - Sanity check: song rating vs. average of its curve correlates r = 0.73 (valence) and r = 0.68 (arousal).
4. **Spectrogram slices paired with labels** (`align_slices.py`) → `data/aligned/<song_id>.npz`, one file per song:
   - `X` `(n_steps, 128, 21)` float16 — one 0.5 s slice per label; `Y` `(n_steps, 2)` float32 — valence, arousal;
     `time_s` `(n_steps,)` float32 — the label time of each slice. 1,802 songs, 129,995 slices, 676 MB.
   - Excerpts have exactly 60 steps; the 58 full songs have 68–1,223 steps (kept whole).
   - **Window rule (design decision):** the label at time *t* is paired with the 0.5 s that **ends** at *t*:
     frames `[t·42 − 21, t·42)`, e.g. 15.0 s → frames 609–629. Reason: a rater's slider at *t* reacts to sound
     already heard, not to sound still to come. Shifting by a further 1–2 s for reaction delay is a planned experiment.
   - Checked: every curve starts at 15.0 s with no gaps, all values within −1…+1, every window inside its spectrogram.

---

## ⬇️ Getting the data (do this first on a new laptop)

The raw datasets (37 GB of MP3s) are **not needed** for steps 4–10. Everything the remaining steps use, the
spectrograms, the aligned slices and the labels, is in the
[**`data-v1` release**](https://github.com/ash-naj/music-mood-recognition/releases/tag/data-v1): 7 zips,
7.9 GB to download, 9.4 GB once unpacked.

### What you need first (Windows)

- **Git**: <https://git-scm.com/download/win>
- **Python 3.12 or newer**: <https://www.python.org/downloads/> (tick *"Add python.exe to PATH"* in the installer)
- **Windows 10 or 11**: the script uses `curl.exe` and `tar.exe`, which come with Windows
- **About 12 GB of free disk space**: 9.4 GB for the data, plus room for one zip while it is being unpacked
- Put the repository in a **short path** such as `C:\projects\`. Some DEAM annotation paths are long, and
  Windows can refuse paths over 260 characters

### 1 — Get the code and the data

Open **PowerShell** (Start menu → "PowerShell") and run:

```powershell
cd C:\projects                                         # any folder with a short path
git clone https://github.com/ash-naj/music-mood-recognition.git
cd music-mood-recognition
powershell -ExecutionPolicy Bypass -File .\get_data.ps1
```

`-ExecutionPolicy Bypass` lets this one script run without changing any Windows settings. To skip the openSMILE
features (only needed for the step-7 baseline, 0.6 GB less), add `-NoBaseline` at the end.
Linux / macOS: `./get_data.sh`, or `./get_data.sh --no-baseline`.

**What the script does, for each zip:**
1. Downloads it from the release into `data\_downloads\`. If the connection drops, run the script again: it
   continues the download where it stopped.
2. Compares its **SHA-256 checksum** with `SHA256SUMS.txt` from the release. A damaged download is deleted and
   the script stops: run it again to download that zip again.
3. Unpacks it into the repository folder. The zips already contain the `data\...` paths, so every file lands in
   the right place.
4. Deletes the zip to save space and writes `data\_downloads\<zip>.done`, so a second run skips it.

At the end it counts the files in every folder. **A complete download ends like this:**

```
OK       data\aligned  (1802 files)
OK       data\labels  (2 files)
OK       data\spectrograms\fma  (24980 files)
OK       data\deam\annotations  (3610 files)
OK       data\deam\features  (1802 files)
OK       data\fma\fma_metadata\tracks.csv
OK       data\fma\fma_metadata\genres.csv
OK       data\spectrograms\fma_failed.txt

All data is in place. Continue with step 4 in README.md.
```

If any line says `MISSING`, download **only that part** again: delete its `.done` marker and rerun the script.
Every zip that still has its marker is skipped.

| `MISSING` line | Delete this, then run `get_data.ps1` again |
|---|---|
| `data\spectrograms\fma` | `data\_downloads\fma_spectrograms_*.done` |
| `data\deam\features` | `data\_downloads\deam_features.zip.done` |
| anything else | `data\_downloads\core.zip.done` |

A zip whose checksum does not match is deleted automatically and fetched again on the next run.

### 2 — How the folder must look afterwards

```
music-mood-recognition\
├── README.md, get_data.ps1, align_slices.py, …     (from git)
└── data\                                            (from the release, not in git)
    ├── aligned\             1,802 files  2.npz … 2058.npz     DEAM training data: X (n,128,21), Y (n,2), time_s
    ├── labels\              dynamic_labels.csv, song_labels.csv
    ├── spectrograms\
    │   ├── fma\             24,980 files  000002.npy … 155314.npy   (128, ~1260) each
    │   └── fma_failed.txt   the 20 FMA clips that do not exist
    ├── fma\fma_metadata\    tracks.csv, genres.csv
    ├── deam\annotations\    raw DEAM ratings (averaged and per rater)
    ├── deam\features\       1,802 openSMILE .csv files (unless -NoBaseline)
    └── _downloads\          the script's bookkeeping (*.done files), can be deleted when finished
```

The `data\` folder must sit **directly inside the repository folder**, because all scripts use paths like
`data/aligned/2.npz` relative to the repository root.

### Downloading by hand instead (if the script does not work)

Download every `.zip` from the [release page](https://github.com/ash-naj/music-mood-recognition/releases/tag/data-v1)
and unpack each one **into the repository folder itself**: right-click → *Extract All…* → set the target to the
`music-mood-recognition` folder. ⚠️ Windows suggests a new folder named after the zip, like
`...\core\data\aligned`, which is wrong: remove the zip name from the path, so the result is
`music-mood-recognition\data\aligned`. Then compare with the tree above.

### 3 — Python environment

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

With an **NVIDIA GPU**, first install the CUDA build of PyTorch: get the exact command from
<https://pytorch.org/get-started/locally/> (Windows · Pip · CUDA), then run the line above. Without a GPU, the
default `torch` runs on the CPU: training works, but slowly.

### 4 — Quick check that everything loads

```powershell
.venv\Scripts\python -c "import numpy as np; d = np.load('data/aligned/2.npz'); print(d['X'].shape, d['Y'].shape, d['time_s'][0])"
# expected: (60, 128, 21) (60, 2) 15.0
.venv\Scripts\python -c "import numpy as np; print(np.load('data/spectrograms/fma/000002.npy').shape)"
# expected: (128, 1260)
.venv\Scripts\python -c "import torch; print(torch.__version__, 'GPU:', torch.cuda.is_available())"
```

If these print the expected values, the laptop is ready.

### 5 — Working on the repository (send your work back)

1. **Accept the collaborator invitation** (once): <https://github.com/ash-naj/music-mood-recognition/invitations>.
   Without it you can read and clone the repository, but not push.
2. **Before you start working**, get the latest version: `git pull`
3. **After finishing a step** (or part of one):
   ```powershell
   git status                               # check what changed; data\ and .venv\ must NOT appear
   git add make_split.py splits README.md   # the files you made or changed
   git commit -m "Step 4: mood categories, split, normalisation"
   git push
   ```
   The first `git push` on Windows opens a browser window to sign in to GitHub (Git Credential Manager, part of
   Git for Windows).
4. Each finished step also updates this README: tick it in **Progress**, set it to ✅ in the pipeline table, and add
   a short entry under **What has been done so far**, with the numbers and any design decisions.

Then continue with **step 4** in the Handoff below.

### What is in each zip

| Zip | Size | Unpacks to | Needed for |
|---|---|---|---|
| `core.zip` | 0.6 GB | `data/aligned/`, `data/labels/`, `data/fma/fma_metadata/{tracks,genres}.csv`, `data/spectrograms/fma_failed.txt`, `data/deam/annotations/` | steps 4–10 |
| `fma_spectrograms_1…5.zip` | 6.7 GB | `data/spectrograms/fma/` (24,980 clips, split into 5 zips because GitHub allows at most 2 GB per file) | step 9 |
| `deam_features.zip` | 0.6 GB | `data/deam/features/` (openSMILE) | step 7 baseline only |
| `SHA256SUMS.txt` | — | the checksums the script compares against | |

Not included, because no remaining step needs them: the MP3s, `data/spectrograms/deam/` (already inside
`data/aligned/`, minus the unlabelled first 15 s) and the rest of the FMA metadata. Re-create them only if the
spectrogram settings must change (see **Rebuilding the data from scratch**).

---

## 🧭 Handoff: how to finish the project (steps 4–10)

Each step is one script in the repository root, with a `STEP N` header comment, run from the root:
`.venv\Scripts\python make_split.py` on Windows, `.venv/bin/python make_split.py` on Linux/macOS.

Where outputs go:
- `splits/`: the split and normalisation statistics every teammate must share → **committed**
- `results/`: metrics CSVs, FMA predictions, figures (small, needed for the report) → **committed**
- `checkpoints/`: trained models (`*.pt`, large) → **not committed** (in `.gitignore`)
- `data/`: datasets → **not committed** (shared through the release instead)

### Step 4 — mood categories, train/val/test split, normalisation → `make_split.py`

- **Mood category per song** from `data/labels/song_labels.csv` (`valence_mean`, `arousal_mean`):
  valence ≥ c<sub>v</sub> and arousal ≥ c<sub>a</sub> → happy; valence < c<sub>v</sub>, arousal ≥ c<sub>a</sub> → tense;
  valence < c<sub>v</sub>, arousal < c<sub>a</sub> → sad; valence ≥ c<sub>v</sub>, arousal < c<sub>a</sub> → calm.
  Already measured, so you know what to expect:

  | Centre | happy | sad | calm | tense |
  |---|---|---|---|---|
  | (0, 0) | 647 | 686 | 240 | 229 |
  | dataset median (−0.025, −0.025) | 679 | 638 | 251 | 234 |

  The centre hardly matters (the medians are almost 0). The imbalance comes from valence and arousal being
  correlated in DEAM, so **calm and tense are minority classes**: report macro F1, not only accuracy.
  Recommended: centre (0, 0), the natural middle of the rating scale; state it in the report.
- **Split by song, never by slice** (slices of one song are near-identical; mixing them leaks the test set):
  70 / 15 / 15 train / val / test, `random_state=42`, stratified by mood category (e.g. two calls of
  `sklearn.model_selection.train_test_split(..., stratify=...)`). Save `splits/deam_split.csv` with columns
  `song_id, split, mood`.
- **Normalisation statistics from the train split only:** load `X` of every train song from `data/aligned/`,
  compute the mean and std of each of the 128 mel bands over all slices and frames (use float64 to sum).
  Save `splits/norm_stats.npz` with `mean` `(128,)` and `std` `(128,)`. Apply later as
  `(X - mean[:, None]) / std[:, None]` to DEAM **and** FMA.

### Step 5 — PyTorch datasets → `dataset.py`

- **`DeamDataset(split)`**: reads `splits/deam_split.csv`, loads `data/aligned/<id>.npz`, normalises, returns
  `X` float32 `(T, 128, 21)` and `Y` float32 `(T, 2)` with **T = 60**. Excerpts are exactly 60 steps; cut each full
  song into consecutive 60-step chunks (drop or pad the remainder), so every item has the same length and
  batches stack without padding. Also return the `song_id`, so per-song metrics can be computed later.
- **`FmaDataset()`**: lists `data/spectrograms/fma/*.npy` (file name = 6-digit track id, e.g. `000002.npy`),
  skips the ids in `data/spectrograms/fma_failed.txt`. Take frames `0 … 1259` (60 × 21 = 1,260; pad the few
  1,259-frame files by repeating the last frame), reshape to `(60, 128, 21)` with slice *k* = frames
  `[21k, 21k + 21)`, normalise with the same `norm_stats.npz`. FMA has no 15 s offset: the whole clip is used.
- `DataLoader` batch size ~16 songs fits the 6 GB GPU; `num_workers=4`; `shuffle=True` for train only.

### Step 6 — model and training → `model.py`, `train.py`

- **Shapes:** input `(B, T, 128, 21)` → reshape to `(B·T, 1, 128, 21)` → **CNN encoder** (3–4 blocks of
  Conv2d 3×3 → BatchNorm → ReLU → MaxPool, then global average pooling and dropout) → `(B·T, F)` → reshape to
  `(B, T, F)` → **LSTM** (hidden ~128, try one-directional and bidirectional) → **Linear(…, 2)** → `(B, T, 2)`.
  A `tanh` on the output keeps predictions inside −1…+1.
- **Loss:** MSE, or 1 − CCC (concordance correlation coefficient), or their sum, averaged over valence and arousal.
  CCC = 2·cov(x, y) / (var(x) + var(y) + (mean(x) − mean(y))²); it is the standard metric for emotion curves.
- **Training:** Adam (lr 1e-3), fixed seed (`torch.manual_seed(42)` etc.), mixed precision (`torch.autocast`),
  early stopping on **validation** mean CCC (patience ~10 epochs). Save the best model to `checkpoints/` (gitignored)
  and one row per epoch (train loss, val RMSE, val CCC) to `results/train_log.csv`.
- **Experiments** (one at a time, compare on validation only): bidirectional vs one-directional LSTM; labels
  shifted 1–2 s later (rater reaction delay: use the slice from 2–4 steps earlier for each label); loss weighted
  by rater agreement (`valence_std`, `arousal_std` in `song_labels.csv`). Choose the final model by validation
  score. **Do not look at the test split until step 8.**

### Step 7 — baselines → `baselines.py`

- **CNN-only:** the same encoder + Linear, each slice predicted on its own (no LSTM). Shows what the LSTM adds.
- **Hand-crafted features:** `data/deam/features/<song_id>.csv` (openSMILE; `;`-separated, a `frameTime` column in
  seconds every 0.5 s and 260 feature columns). Join to the labels on time (`frameTime` ↔ `time_s`; check the
  alignment and that files are not shorter than the labels), then ridge regression or a random forest from
  `scikit-learn`, trained on the same train split.

### Step 8 — evaluation on the test split → `evaluate.py`

- RMSE and CCC for valence and arousal, **per 0.5 s step** and **per song** (mean of the predicted curve vs
  `valence_mean` / `arousal_mean`).
- Mood categories: apply the step-4 rule to the predicted song mean → accuracy, **macro F1**, 4 × 4 confusion matrix.
- One comparison table: CNN + LSTM vs CNN-only vs hand-crafted features.
- Split the test songs by rater agreement (median of `valence_std` + `arousal_std`) and report both halves.
- Optional human baseline: the team rates ~20 test songs; per-rater DEAM annotations for comparison are in
  `data/deam/annotations/annotations per each rater/`.

### Step 9 — FMA by genre → `predict_fma.py`

- Run the final model on every `FmaDataset` clip; save `results/fma_predictions.csv` with
  `track_id, genre, valence, arousal, mood` (song means of the curve, mood by the step-4 rule).
- Genres: `data/fma/fma_metadata/tracks.csv` has a **two-row header**:
  `pd.read_csv(path, index_col=0, header=[0, 1])`; genre = column `("track", "genre_top")`.
  ⚠️ "FMA medium" = rows whose `("set", "subset")` is **`small` or `medium`** (8,000 + 17,000 = 25,000);
  filtering on `== "medium"` alone loses 8,000 tracks.
- Genre sizes are very uneven (Rock 7,103, Electronic 6,314 … Blues 74, Easy Listening 21): report counts
  next to percentages and treat the smallest genres with caution. Look at *International* and
  *Old-Time / Historic* for signs that the model (trained on Western music with Western raters) struggles.

### Step 10 — plots, report, slides → `plots.py`

- Predicted vs human mood curves for a few DEAM test songs; training curves from `results/train_log.csv`.
- Valence–arousal scatter of FMA clips coloured by genre; stacked bar chart of mood shares per genre.
- Slides: problem, data, model, results table, FMA findings, limitations (Western-centric data and raters, lyrics
  not modelled, raters disagree more on valence than arousal, the quadrant centre is our own choice, class imbalance).

### Conventions for anyone (human or AI) working in this repo

- **Keep the code basic and readable.** Every teammate must understand every line; prefer a plain loop with
  comments over clever one-liners. Comments in the existing scripts were written by hand: don't rewrite them.
- One script per step, `STEP N` in its header comment, run from the repository root (paths are relative).
- Python lives in `.venv/` (`requirements.txt`); `prepare_labels.R` uses R 4.x with **base R only** (no tidyverse).
- Never commit `data/`, `.venv/`, `checkpoints/` or `*.pt` (see `.gitignore`). Do commit `splits/` and `results/`.
- GPU: RTX 4050 Laptop, **6 GB VRAM** — keep batch size × sequence length small and use mixed precision.
- When a step is finished: tick it in **Progress**, set it to ✅ in the pipeline table, add a short entry under
  **What has been done so far** (numbers and any design decision), and push.

---

## Progress

Legend: `[x]` done · `[ ]` to do.

### 0. Setup
- [x] Download DEAM (1,802 songs, annotations, openSMILE features, metadata) → `data/deam/`
- [x] Download FMA medium (25,000 × 30 s clips) and metadata → `data/fma/`
- [x] Check that the archives downloaded intact (FMA SHA-1 checksums, DEAM byte size) and that the file counts are right
- [x] Python environment: `.venv/` + `requirements.txt` (numpy, pandas, librosa, soundfile, tqdm, torch, scikit-learn, matplotlib)
- [x] PyTorch 2.15 + CUDA verified on the RTX 4050
- [x] `.gitignore` (excludes `data/`, `.venv/`, model checkpoints)
- [x] Git repository for the group (GitHub)
- [x] Prepared data published as the `data-v1` release + `get_data.ps1` / `get_data.sh` download scripts

### 1. Data preparation
- [x] Convert DEAM audio to log-mel spectrograms (22,050 Hz mono, 128 mel bands, hop 525 → exactly 21 frames per 0.5 s, absolute dB, float16) → `data/spectrograms/deam/` (1,802 files, 0 failures, 951 MB)
- [x] Convert FMA clips with the same settings → `data/spectrograms/fma/`: 24,980 of 25,000 (7.6 GB, 1,259–1,261 frames each). The 20 failures are corrupt or empty MP3s that come with FMA itself, listed in `data/spectrograms/fma_failed.txt`; exclude them from the analysis
- [x] Clean the DEAM valence/arousal labels → `data/labels/` with `Rscript prepare_labels.R`
  - `dynamic_labels.csv`: 129,995 rows of song_id, time_s, valence, arousal (1,744 excerpts × 60 steps from 15.0 s, plus 58 full songs with 68–1,223 steps)
  - `song_labels.csv`: song-level valence/arousal mean and std, n_steps, full_song
  - Everything is on the −1…+1 scale (song-level 1…9 mapped with (x − 5) / 4). Curves are trimmed where valence and arousal differ by one step
- [x] Pair spectrogram slices with the labels → `data/aligned/` with `python align_slices.py` (label at *t* ↔ the 0.5 s ending at *t*; first 15 s dropped; full songs kept whole)
- [ ] Mood category per song (quadrant rule, centre (0, 0) recommended) and count songs per mood → step 4
- [ ] Train / validation / test split **by song**, stratified by mood, seed 42 → `splits/deam_split.csv` → step 4
- [ ] Normalisation statistics (per-mel-band mean/std) from the **training split only** → `splits/norm_stats.npz` → step 4
- [ ] PyTorch `Dataset` / `DataLoader` for DEAM (60-step sequences) and FMA (60 slices per clip) → step 5

### 2. Model and training (step 6)
- [ ] CNN slice encoder (3–4 blocks of Conv → BatchNorm → ReLU → MaxPool, dropout)
- [ ] LSTM on top (try one-directional and bidirectional) + linear layer → (valence, arousal) for each 0.5 s
- [ ] Loss: MSE and/or 1 − CCC; Adam optimizer; early stopping on validation CCC
- [ ] Training script with saved checkpoints, a fixed seed and logged training curves
- [ ] Experiments: shift labels by about 1–2 s to account for rater reaction delay; weight the loss by rater agreement (std)
- [ ] Choose the final model by validation score, without looking at the test set

### 3. Baselines (step 7)
- [ ] CNN-only baseline (same encoder, no LSTM, each slice predicted on its own)
- [ ] Hand-crafted features baseline (DEAM's openSMILE features in `data/deam/features/`) → ridge regression / random forest

### 4. Evaluation (step 8)
- [ ] Test-set metrics: RMSE and CCC for valence and arousal (per 0.5 s and per song)
- [ ] Mood-category metrics: accuracy, macro F1, confusion matrix
- [ ] Comparison table: CNN + LSTM vs CNN-only vs hand-crafted features
- [ ] Results split by rater agreement (songs where raters agreed vs disagreed)
- [ ] Optional: human baseline (the team rates about 20 test songs and we measure agreement with the crowd labels)

### 5. Application on FMA (step 9)
- [ ] Run the final model on all 24,980 FMA clips → mood curve + mood category per clip → `results/fma_predictions.csv`
- [ ] Join with `fma_metadata/tracks.csv` → mood distribution per genre (16 top-level genres)
- [ ] Check non-Western / International genres for unusual predictions (a test of how well the model handles other cultures)

### 6. Visualization (step 10)
- [ ] Example mood curves: predicted vs human, for a few DEAM test songs
- [ ] Valence–arousal scatter plot of FMA clips coloured by genre; mood-share bar chart per genre
- [ ] Training curves and baseline comparison charts

### 7. Presentation and report
- [ ] Slides: problem, data, model, results, FMA findings, limitations
- [ ] Limitations: Western-centric data and raters, lyrics not modelled, raters disagree on valence, the quadrant centre is our own choice, calm/tense are minority classes

---

## Project structure

```
Group Project/
├── README.md               this file
├── Proposal.pdf            project proposal
├── requirements.txt        Python packages (install into .venv/)
├── get_data.ps1 / .sh      downloads the prepared data (steps 0–3 output) from the release: start here
├── download_data.sh        step 0: downloads and unpacks the raw datasets (only to rebuild from scratch)
├── make_spectrograms.py    step 1: MP3 → log-mel spectrogram .npy files
├── prepare_labels.R        step 2 (R): DEAM annotations → clean valence/arousal label tables
├── align_slices.py         step 3: spectrogram slices paired with labels
├── splits/                 step 4 output, committed (to be created)
├── results/                steps 6–10 output: metrics, predictions, figures, committed (to be created)
├── .gitignore
├── .venv/                  Python environment (not in git)
└── data/                   not in git, about 37 GB
    ├── deam/
    │   ├── MEMD_audio/     1,802 MP3s (45 s excerpts + 58 full songs)
    │   ├── annotations/    valence/arousal: averaged per song and per rater, static and every 0.5 s
    │   ├── features/       openSMILE features per song, every 0.5 s (for the hand-crafted baseline)
    │   └── metadata/       artist, title, genre per song (metadata_2013/2014/2015.csv)
    ├── fma/
    │   ├── fma_medium/     25,000 MP3 clips (30 s) in 156 subfolders
    │   └── fma_metadata/   tracks.csv (genres, subsets), genres.csv, features.csv, …
    ├── spectrograms/
    │   ├── deam/           1,802 × (128, frames) float16 .npy, named <song_id>.npy
    │   ├── fma/            24,980 × (128, ~1260) float16 .npy, named <6-digit track_id>.npy
    │   └── fma_failed.txt  the 20 broken FMA clips
    ├── labels/
    │   ├── dynamic_labels.csv  one row per song per 0.5 s: valence, arousal (−1…+1)
    │   └── song_labels.csv     one row per song: mean/std valence and arousal, n_steps, full_song
    └── aligned/            1,802 × <song_id>.npz: X (n_steps, 128, 21), Y (n_steps, 2), time_s
```

## Rebuilding the data from scratch

Not needed normally (use **Getting the data**). Only if the spectrogram settings change or the release is gone;
run in this order from the repository root.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python environment
./download_data.sh                    # step 0: ~26 GB download, ~28 GB unpacked; resumable, checks sizes/checksums
.venv/bin/python make_spectrograms.py # step 1: the slow one (hours for FMA); Ctrl+C = pause, run again = resume
Rscript prepare_labels.R              # step 2: ~2 s, needs R 4.x (base R only)
.venv/bin/python align_slices.py      # step 3: ~3 s
```

`make_spectrograms.py` skips files that already exist, so it can be stopped and restarted at any time;
broken MP3s are printed and skipped.
