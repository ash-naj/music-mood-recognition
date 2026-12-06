<div align="center">

# 🎵 Music Mood Recognition from Audio

**A CNN + LSTM that listens to a song and draws its mood curve, every half second.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![R](https://img.shields.io/badge/R-base-276DC3?logo=r&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-audio-8A2BE2)
![Status](https://img.shields.io/badge/status-data%20prep%20(steps%200–3%20done)-yellow)

Intro to AI Lab · Group project · Arshia Najmaei, Gleb Matyushev, Aliyev Huseyn, Mykyta Kulakov

</div>

---

A CNN + LSTM model listens to a song and predicts **valence** (negative ↔ positive) and **arousal** (calm ↔ energetic)
every 0.5 s. This gives a mood curve. Averaging the curve gives one mood label per song: *happy/upbeat*, *calm/chill*,
*sad* or *tense/angry*. We train and test on **DEAM**, then run the model on **FMA** to compare mood across genres.
The full proposal is in [`Proposal.pdf`](Proposal.pdf).

```
            arousal ↑  (energetic)
   tense/angry   │   happy/upbeat
  ───────────────┼───────────────→ valence (positive)
       sad       │   calm/chill
            (calm)
```

---

## 📍 Where we are (read this first — also the briefing for AI assistants)

> **If you are an AI assistant reading this repository:** this section is the complete current state
> of the project. The checklist under **Progress** below is the source of truth for what is done (`[x]`) and what
> is not (`[ ]`). Keep it updated: mark items done as they are finished.
>
> **Two kinds of label, don't mix them up:** *valence/arousal labels* are the raters' numbers (done, in
> `data/labels/`); *mood categories* are the 4 words we derive from them (not done yet).

*Last updated: 6 December 2026 — data preparation steps 0–3 done.*

### The pipeline at a glance

| Step | File | Input | Output | Status |
|---|---|---|---|---|
| 0 | `download_data.sh` | internet | `data/deam/`, `data/fma/` (~28 GB) | ✅ done |
| 1 | `make_spectrograms.py` | MP3s | `data/spectrograms/{deam,fma}/*.npy` | ✅ done |
| 2 | `prepare_labels.R` | DEAM annotation CSVs | `data/labels/*.csv` | ✅ done |
| 3 | `align_slices.py` | spectrograms + labels | `data/aligned/*.npz` (slice, label) pairs | ✅ done |
| 4 | *(not written yet)* | `data/labels/` (valence/arousal, done) | 4 mood categories, train/val/test split, normalisation | ⏳ next |
| 5 | *(not written yet)* | aligned data | PyTorch `Dataset` / `DataLoader` | ⏳ |
| 6 | *(not written yet)* | aligned data | trained CNN + LSTM | ⏳ |
| 7 | *(not written yet)* | model + FMA spectrograms | mood per FMA clip, per genre | ⏳ |

### What has been done so far

1. **Data downloaded and verified.** DEAM: 1,802 songs (1,744 excerpts of 45 s, IDs below 2000; 58 full songs,
   IDs 2001–2058) with crowd-sourced valence/arousal. FMA medium: 25,000 clips of 30 s, 16 top-level genres.
   `data/` is **not in git** (36 GB); anyone can rebuild it with `./download_data.sh`.
2. **Audio → log-mel spectrograms** (`make_spectrograms.py`). Settings are fixed and must stay the same for
   DEAM and FMA:
   - 22,050 Hz mono, `n_fft` 2048, `hop` 525, 128 mel bands, `power_to_db(ref=1.0)` (absolute dB, so loudness
     survives — it matters for arousal), saved as float16, shape `(128, frames)`.
   - **hop 525 at 22,050 Hz = 42 frames per second = exactly 21 frames per 0.5 s label.** This is why the
     odd-looking hop was chosen: every label lines up with a whole number of frames.
   - Results: 1,802 / 1,802 DEAM files; 24,980 / 25,000 FMA files (the 20 broken MP3s ship broken with FMA,
     listed in `data/spectrograms/fma_failed.txt`).
3. **Labels cleaned** (`prepare_labels.R`, base R, no packages, written to be read line by line):
   - `data/labels/dynamic_labels.csv` — 129,995 rows: `song_id, time_s, valence, arousal`, one row per song per
     0.5 s, values −1…+1. DEAM's curves **start at 15.0 s** (the first 15 s were not annotated).
   - `data/labels/song_labels.csv` — 1,802 rows: `song_id, valence_mean, valence_std, arousal_mean, arousal_std,
     n_steps, full_song`. The original 1–9 song ratings were rescaled with (x − 5) / 4 to match the curves.
   - Sanity check: song rating vs. average of its curve correlates r = 0.73 (valence) and r = 0.68 (arousal).
4. **Spectrogram slices paired with labels** (`align_slices.py`) → `data/aligned/<song_id>.npz`, one file per song:
   - `X` `(n_steps, 128, 21)` float16 — one 0.5 s slice per label; `Y` `(n_steps, 2)` float32 — valence, arousal;
     `time_s` `(n_steps,)` — the label time of each slice. 1,802 songs, 129,995 slices, 676 MB.
   - **Window rule (design decision):** the label at time *t* is paired with the 0.5 s that **ends** at *t*:
     frames `[t·42 − 21, t·42)`, e.g. 15.0 s → frames 609–629. Reason: a rater's slider at *t* reacts to sound
     already heard, not to sound still to come. Shifting by a further 1–2 s for reaction delay is a planned experiment.
   - The unlabelled first 15 s are not used. The 58 full songs keep their whole length (up to 1,223 slices);
     cutting them into equal-length chunks for batching is left to the `Dataset` (step 5).
   - Checked: every curve starts at 15.0 s with no gaps, all values within −1…+1, every window inside its spectrogram.

### What has to be done next (in order)

1. **Mood categories:** the valence/arousal labels are done (step 2); what is missing is turning them into the
   4 mood words (happy / calm / sad / tense) by quadrant. The centre point is a design choice to decide and
   document. Count songs per mood.
2. **Split by song** (never by slice — slices of one song must not be in both train and test), fixed seed,
   saved to a file so every teammate uses the same split.
3. **Normalisation** (per-mel-band mean/std) from the **training set only**.
4. **PyTorch `Dataset` / `DataLoader`** for DEAM (reads `data/aligned/`; cuts the 58 full songs into 60-step chunks so
   batches have equal length) and FMA (sequences only).
5. **Model:** CNN encoder per 0.5 s slice → LSTM over the sequence → linear → (valence, arousal) per step.
   Loss MSE and/or 1 − CCC, Adam, early stopping on validation CCC.
6. **Baselines, evaluation, FMA genre analysis, plots, slides** — see the checklist below.

### Conventions for anyone (human or AI) working in this repo

- **Keep the code basic and readable.** Every teammate must understand every line; prefer a plain loop with
  comments over clever one-liners. Comments in the scripts were written by hand — don't rewrite them.
- One script per pipeline step, numbered in its header comment (`STEP 1`, `STEP 2`, …). Run everything from the
  repository root (paths are relative).
- Python lives in `.venv/` (`requirements.txt`); the label step uses R 4.x with **base R only** (no tidyverse).
- Never commit `data/`, `.venv/` or model checkpoints (see `.gitignore`).
- Update the checklist below when a task is finished.

---

## Progress

Legend: `[x]` done · `[ ]` to do.

### 0. Setup
- [x] Download DEAM (1,802 songs, annotations, openSMILE features, metadata) → `data/deam/`
- [x] Download FMA medium (25,000 × 30 s clips) and metadata → `data/fma/`
- [x] Check that the archives downloaded intact (FMA SHA-1 checksums, DEAM byte size) and that the file counts are right
- [x] Python environment for data prep: `.venv/` + `requirements.txt` (numpy, pandas, librosa, soundfile, tqdm)
- [x] Install the model packages into `.venv/` (PyTorch 2.15 + CUDA, verified on the RTX 4050; scikit-learn, matplotlib)
- [x] `.gitignore` (excludes `data/`, `.venv/`, model checkpoints)
- [x] Git repository for the group (GitHub)

### 1. Data preparation
- [x] Load DEAM annotations → `data/labels/` with `Rscript prepare_labels.R` (base R, no packages)
  - `dynamic_labels.csv`: 129,995 rows of song_id, time_s, valence, arousal (1,744 excerpts × 60 steps from 15.0 s, plus 58 full songs with 68–1,223 steps)
  - `song_labels.csv`: song-level valence/arousal mean and std, n_steps, full_song
  - Everything is on the −1…+1 scale (song-level 1…9 mapped with (x − 5) / 4). Curves are trimmed where valence and arousal differ by one step
  - Check: the song-level rating correlates with the average of its 0.5 s curve (valence r = 0.73, arousal r = 0.68)
- [ ] Define the quadrant → mood-category mapping (happy / calm / sad / tense; centre point is our design choice) and count songs per mood
- [x] Convert DEAM audio to log-mel spectrograms (22,050 Hz mono, 128 mel bands, hop 525 → exactly 21 frames per 0.5 s, absolute dB, float16) → `data/spectrograms/deam/` (1,802 files, 0 failures, 951 MB)
- [x] Line up the spectrogram slices with the annotation timestamps → `data/aligned/` with `python align_slices.py` (label at *t* ↔ the 0.5 s ending at *t*; first 15 s dropped; full songs kept whole)
- [ ] Train / validation / test split **by song**, with a fixed random seed, saved to a file so everyone uses the same split
- [ ] Normalization statistics (per-mel-band mean/std) computed on the **training set only**
- [x] Convert FMA clips to spectrograms with the same settings → `data/spectrograms/fma/`: 24,980 of 25,000 converted (7.6 GB, all 27–30 s long). The 20 failures are corrupt or empty MP3s that come with FMA itself, listed in `data/spectrograms/fma_failed.txt`; exclude them from the analysis
- [ ] PyTorch `Dataset` / `DataLoader` classes for DEAM (sequences of slices + label curves) and FMA (sequences only)

### 2. Model and training
- [ ] CNN slice encoder (3–4 blocks of Conv → BatchNorm → ReLU → MaxPool, dropout)
- [ ] LSTM on top (try one-directional and bidirectional) + linear layer → (valence, arousal) for each 0.5 s
- [ ] Loss: MSE and/or 1 − CCC; Adam optimizer; early stopping on validation CCC
- [ ] Training script with saved checkpoints, a fixed seed and logged training curves
- [ ] Experiments: shift labels by about 1–2 s to account for annotator reaction delay; weight the loss by rater agreement (std)
- [ ] Choose the final model by validation score, without looking at the test set

### 3. Baselines
- [ ] CNN-only baseline (same encoder, no LSTM, each slice predicted on its own)
- [ ] Hand-crafted features baseline (DEAM's openSMILE features in `data/deam/features/`, or tempo + MFCCs) → ridge regression / random forest

### 4. Evaluation
- [ ] Test-set metrics: RMSE and CCC for valence and arousal (per 0.5 s and per song)
- [ ] Mood-label metrics: accuracy, macro F1, confusion matrix
- [ ] Comparison table: CNN + LSTM vs CNN-only vs hand-crafted features
- [ ] Results split by rater agreement (songs where raters agreed vs disagreed)
- [ ] Optional: human baseline (the team rates about 20 test songs and we measure agreement with the crowd labels)

### 5. Application on FMA
- [ ] Run the final model on all 25,000 FMA clips → mood curve + label per clip, saved to a CSV
- [ ] Join with `fma_metadata/tracks.csv` → mood distribution per genre (16 top-level genres)
- [ ] Check non-Western / International genres for unusual predictions (a test of how well the model handles other cultures)

### 6. Visualization
- [ ] Example mood curves: predicted vs human, for a few DEAM test songs
- [ ] Valence–arousal scatter plot of FMA clips coloured by genre; mood-share bar chart per genre
- [ ] Training curves and baseline comparison charts

### 7. Presentation and report
- [ ] Slides: problem, data, model, results, FMA findings, limitations
- [ ] Limitations: Western-centric data and raters, lyrics not modelled, raters disagree on valence, the quadrant labels are our own assumption

---

## Project structure

```
Group Project/
├── README.md               this file
├── Proposal.pdf            project proposal
├── requirements.txt        Python packages (install into .venv/)
├── download_data.sh        step 0: downloads and unpacks both datasets (resumable)
├── make_spectrograms.py    step 1: MP3 → log-mel spectrogram .npy files (simple loop)
├── prepare_labels.R        step 2 (R): DEAM annotations → clean label tables
├── align_slices.py         step 3: spectrogram slices paired with labels
├── .gitignore
├── .venv/                  Python environment (not for git)
└── data/                   not for git, about 37 GB
    ├── deam/
    │   ├── MEMD_audio/     1,802 MP3s (45 s excerpts + 58 full songs)
    │   ├── annotations/    valence/arousal: averaged per song and per rater, static and every 0.5 s
    │   ├── features/       openSMILE features per song (for the hand-crafted baseline)
    │   └── metadata/
    ├── fma/
    │   ├── fma_medium/     25,000 MP3 clips (30 s) in 156 subfolders
    │   └── fma_metadata/   tracks.csv, genres.csv, features.csv, …
    ├── spectrograms/
    │   ├── deam/           1,802 × (128, frames) float16 .npy
    │   ├── fma/            24,980 × (128, frames) float16 .npy
    │   └── fma_failed.txt  the 20 broken FMA clips
    ├── labels/
    │   ├── dynamic_labels.csv  one row per song per 0.5 s: valence, arousal (−1…+1)
    │   └── song_labels.csv     one row per song: mean/std valence and arousal, n_steps, full_song
    └── aligned/            1,802 × .npz: X (n_steps, 128, 21), Y (n_steps, 2), time_s
```

## Getting the data

```bash
./download_data.sh      # about 26 GB download, about 28 GB unpacked
```

It resumes interrupted downloads, checks each file's size and checksum, and skips anything already unpacked.

## Making the labels

```bash
Rscript prepare_labels.R      # about 2 s, writes data/labels/
```

## Pairing slices with labels

Needs the spectrograms and the labels first.

```bash
.venv/bin/python align_slices.py   # about 3 s, writes data/aligned/
```

## Making the spectrograms

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python make_spectrograms.py          # Ctrl+C = pause, run again = resume
```

A plain loop over all MP3s: read → mel spectrogram → decibels → save. Files that already exist are skipped,
so you can stop it with Ctrl+C and run it again to continue. Broken MP3s are printed and skipped.
Running everything from scratch takes roughly 45 minutes on one CPU core.

## Hardware notes

Developed on an RTX 4050 Laptop GPU (6 GB VRAM). Keep the batch size × sequence length small enough to fit in memory,
and use mixed precision (`torch.autocast`) if needed.
