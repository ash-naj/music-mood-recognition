# Music Mood Recognition from Audio

Intro to AI Lab, group project: Arshia Najmaei, Gleb Matyushev, Aliyev Huseyn, Mykyta Kulakov

A CNN + LSTM model listens to a song and predicts its **valence** (negative ↔ positive) and **arousal**
(calm ↔ energetic) every 0.5 s. Together they form a mood curve. The average of the curve gives one of four
mood categories: *happy/upbeat*, *calm/chill*, *sad* or *tense/angry*. The model is trained and tested on
**DEAM** (1,802 songs rated by listeners every 0.5 s), then applied to 24,980 clips of **FMA medium** to compare
the mood of 16 genres. The proposal is in [`Proposal.pdf`](Proposal.pdf), the slides in
[`presentation.pdf`](presentation.pdf) (speaker notes: [`presentation_notes.md`](presentation_notes.md)).
[`STUDY_GUIDE.md`](STUDY_GUIDE.md) (also as [`STUDY_GUIDE.pdf`](STUDY_GUIDE.pdf)) explains every step of the
project from the beginning.

```
            arousal (energetic)
   tense/angry   |   happy/upbeat
  ---------------+---------------> valence (positive)
       sad       |   calm/chill
            (calm)
```

## Results

Test set: 271 DEAM songs that were not used for training or for any choice. CCC is the concordance correlation
between the predicted and the human curve (1 = perfect, 0 = no agreement).

| | CNN + LSTM | CNN only | MFCC + ridge | always the average |
|---|---|---|---|---|
| CCC valence (every 0.5 s) | **0.664** | 0.535 | 0.210 | 0 |
| CCC arousal (every 0.5 s) | **0.766** | 0.683 | 0.538 | 0 |
| RMSE valence / arousal | **0.208 / 0.183** | 0.234 / 0.211 | 0.244 / 0.221 | 0.257 / 0.274 |
| mood accuracy | 0.635 | 0.657 | 0.605 | 0.542 |
| mood macro F1 | **0.543** | 0.513 | 0.387 | 0.176 |

- The final model is the CNN + one-directional LSTM (`cnn_lstm_uni`, validation CCC 0.731). The four LSTM
  variants were within 0.02 of each other on validation; the CNN without LSTM was clearly worse (0.627).
- Arousal is predicted better than valence by every model. Most mood mistakes go to a neighbouring quadrant
  (calm ↔ sad, happy ↔ tense).
- FMA medium (24,980 clips): happy 43.9 %, tense 25.8 %, sad 23.0 %, calm 7.4 %. Country (82 % happy), Soul-RnB
  and International are the most positive genres; Rock and Hip-Hop the most energetic; Classical the calmest
  (79 % predicted sad).

<p align="center">
  <img src="results/figures/4_model_comparison.png" width="49%">
  <img src="results/figures/6_fma_genre_map.png" width="40%">
</p>

All figures are in [`results/figures/`](results/figures/), all numbers in [`results/`](results/).

## Pipeline

Every step is one script, run from the repository folder in this order. Steps 0–3 prepare the data. Their
output is in the [`data-v1` release](https://github.com/ash-naj/music-mood-recognition/releases/tag/data-v1),
so a new computer can start at step 4 (see **Getting the data**).

| Step | Script | What it does | Output |
|---|---|---|---|
| 0 | `download_data.sh` | downloads and unpacks DEAM and FMA medium (26 GB) | `data/deam/`, `data/fma/` |
| 1 | `make_spectrograms.py` | MP3 → log-mel spectrogram (22,050 Hz, hop 525 = 42 frames/s, 128 mel bands, dB) | `data/spectrograms/` |
| 2 | `prepare_labels.R` | DEAM annotations → one clean row per song and 0.5 s step; song ratings 1–9 → −1…+1 | `data/labels/` |
| 3 | `align_slices.py` | pairs every label at time *t* with the 0.5 s slice (21 frames) that ends at *t* | `data/aligned/` |
| 4 | `make_split.py` | mood category per song; train/validation/test split by song (70/15/15); normalisation numbers | `splits/` |
| 5 | `dataset.py` | loads the songs for PyTorch: normalised sequences of 60 slices (30 s) | – |
| 6 | `model.py`, `train.py` | the CNN + LSTM model; trains the main model, three variants and the CNN-only baseline | `checkpoints/`, `results/experiments.csv` |
| 7 | `baselines.py` | baselines without deep learning: always the average; MFCC features + ridge regression | `results/predictions/` |
| 8 | `evaluate.py` | scores every model on the test songs: RMSE, CCC, mood accuracy, macro F1, subgroups | `results/test_*.csv` |
| 9 | `predict_fma.py` | mood curve of every FMA clip; average mood per genre | `results/fma_*` |
| 10 | `plots.py` | all figures | `results/figures/` |

`common.py` holds what several steps share: the mood rule, the metrics (RMSE, CCC) and the rule that picks the
final model.

**Design decisions**

- **Mood categories** come from the average of the human 0.5 s curve, the same quantity the model predicts.
  DEAM's separate overall song ratings sit on a different scale (the curves are on average 0.12 higher in
  valence and 0.18 higher in arousal), so moods taken from them would not match what the model learns.
- **The split is by song**, never by slice, and stratified by mood and song type (45 s excerpt or full song).
  Slices of one song sound alike, so a song in both train and test would make the test too easy.
- **Normalisation** (mean and std of each mel band) uses the training songs only.
- **Loss** = MSE + (1 − CCC): close values per step, and the right shape of the curve.
- **The final model** is chosen on validation. A variant replaces the main model (bidirectional LSTM) only if it
  is better by more than 0.01 CCC. Smaller differences are within the randomness of training.
- Training is reproducible: fixed seed 42 and deterministic GPU settings.

## Getting the data

The raw datasets (37 GB of MP3s) are not needed to run steps 4–10. Their prepared versions (spectrograms,
aligned slices, labels) are in the [`data-v1` release](https://github.com/ash-naj/music-mood-recognition/releases/tag/data-v1):
6 zips, 7.3 GB to download, about 9 GB unpacked.

**You need:** Git, Python 3.12 or newer, about 11 GB of free disk space. On Windows 10/11 the script uses the
built-in `curl.exe` and `tar.exe`. Put the repository in a short path such as `C:\projects\`: some DEAM
annotation paths are long, and Windows can refuse paths over 260 characters.

**Windows (PowerShell):**

```powershell
cd C:\projects
git clone https://github.com/ash-naj/music-mood-recognition.git
cd music-mood-recognition
powershell -ExecutionPolicy Bypass -File .\get_data.ps1
```

**Linux / macOS:**

```bash
git clone https://github.com/ash-naj/music-mood-recognition.git
cd music-mood-recognition
./get_data.sh
```

For every zip the script downloads it into `data/_downloads/` (an interrupted download continues on the next
run), checks its SHA-256 checksum, unpacks it, deletes it, and writes `data/_downloads/<zip>.done` so that a
second run skips it. At the end it counts the files. A complete download ends like this:

```
OK       data/aligned  (1802 files)
OK       data/labels  (2 files)
OK       data/spectrograms/fma  (24980 files)
OK       data/deam/annotations  (3610 files)
OK       data/fma/fma_metadata/tracks.csv
OK       data/fma/fma_metadata/genres.csv
OK       data/spectrograms/fma_failed.txt
```

If a line says `MISSING`, delete the matching `.done` file and run the script again: only that part is
downloaded again. For `data/spectrograms/fma` these are `data/_downloads/fma_spectrograms_*.done`, for anything
else `data/_downloads/core.zip.done`.

**By hand instead:** download every zip from the release page and unpack each one *into the repository folder
itself*. The zips already contain the `data/...` paths. On Windows, *Extract All…* suggests a new folder named
after the zip: remove that part, so that the result is `music-mood-recognition\data\aligned`.

**Afterwards the folder looks like this:**

```
music-mood-recognition/
├── *.py, prepare_labels.R, …   (from git)
└── data/                        (from the release, not in git)
    ├── aligned/              1,802 files 2.npz … 2058.npz: X (n,128,21), Y (n,2), time_s
    ├── labels/               dynamic_labels.csv, song_labels.csv
    ├── spectrograms/fma/     24,980 files 000002.npy … 155314.npy, (128, ~1260) each
    ├── spectrograms/fma_failed.txt
    ├── fma/fma_metadata/     tracks.csv, genres.csv
    └── deam/annotations/     the original DEAM ratings
```

## Running the project

**Python environment** (with an NVIDIA GPU, first install the CUDA build of PyTorch with the command from
<https://pytorch.org/get-started/locally/>; without one everything runs on the CPU, training then takes hours):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip install -r requirements.txt
```

**Steps 4–10** (Linux/macOS: `.venv/bin/python` instead of `.venv\Scripts\python`):

```powershell
.venv\Scripts\python make_split.py     # step 4:  a few seconds
.venv\Scripts\python dataset.py        # step 5:  self-check, prints the shapes
.venv\Scripts\python model.py          # step 6a: self-check, prints the number of weights
.venv\Scripts\python train.py          # step 6b: all 5 experiments, ~30 min on an RTX 4050
.venv\Scripts\python baselines.py      # step 7:  ~1 min
.venv\Scripts\python evaluate.py       # step 8:  ~10 s
.venv\Scripts\python predict_fma.py    # step 9:  ~2 min
.venv\Scripts\python plots.py          # step 10: ~5 s
```

`train.py cnn_lstm_uni cnn_only` trains only the experiments named. The trained models (`checkpoints/`) and
all results (`results/`) are in git, so steps 8–10 also work without training first.

**Rebuilding the data from scratch** (only if the spectrogram settings change or the release is gone):

```bash
./download_data.sh                      # step 0: ~26 GB, resumable, checks sizes and checksums
.venv/bin/python make_spectrograms.py   # step 1: hours for FMA; can be stopped and restarted
Rscript prepare_labels.R                # step 2: needs R 4.x, base R only
.venv/bin/python align_slices.py        # step 3
```

## Project structure

```
├── README.md, Proposal.pdf
├── STUDY_GUIDE.md / .pdf   how to study the project, step by step
├── presentation.pdf, presentation_notes.md   slides and what to say on each
├── requirements.txt        Python packages
├── get_data.ps1 / .sh      download the prepared data from the release
├── download_data.sh        step 0
├── make_spectrograms.py    step 1
├── prepare_labels.R        step 2
├── align_slices.py         step 3
├── common.py               mood rule, metrics, choice of the final model
├── make_split.py           step 4
├── dataset.py              step 5
├── model.py, train.py      step 6
├── baselines.py            step 7
├── evaluate.py             step 8
├── predict_fma.py          step 9
├── plots.py                step 10
├── splits/                 deam_split.csv (song → mood, split), norm_stats.npz
├── checkpoints/            the 5 trained models (<experiment>.pt)
├── results/
│   ├── experiments.csv     validation scores of every experiment
│   ├── train_logs/         loss and validation CCC per epoch
│   ├── predictions/        test-song curves of every model
│   ├── test_metrics.csv, test_songs.csv, confusion_matrix.csv, subgroups.csv
│   ├── fma_predictions.csv, fma_curves.npz, fma_genres.csv
│   └── figures/            9 figures
└── data/                   not in git (see Getting the data)
```

## Datasets

- **DEAM**: A. Aljanaki, Y.-H. Yang, M. Soleymani. *Developing a benchmark for emotional analysis of music.*
  PLOS ONE, 2017. <https://cvml.unige.ch/databases/DEAM/>
- **FMA**: M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson. *FMA: A Dataset for Music Analysis.*
  ISMIR, 2017. <https://github.com/mdeff/fma>
