# Study guide: Music Mood Recognition from Audio

This guide takes you through the whole project, from the first idea to the last figure, in the order
the work was done. Read it from top to bottom. Each part builds on the one before.

**How to study with it**

1. Read **Part 1** (the project in one minute) until you can tell it without looking.
2. Read **Part 2** (background). These are the ideas everything else uses. Don't skip it.
3. Work through **Part 3** (the pipeline) with the code open next to it: one script per step, top to bottom.
   For each step, be able to answer: *what goes in, what comes out, and why is it done this way?*
4. Study **Part 4** (results) together with the figures in `results/figures/`.
5. Read **Part 5** (what we found along the way): these are the best talking points of the presentation.
6. Test yourself with **Part 7** (questions you may get). Cover the answer and say it out loud.

---

## Part 1 — The project in one minute

> We built a model that **listens to a song and describes its mood every half second**: how positive or
> negative it feels (**valence**) and how calm or energetic it is (**arousal**). Together these two numbers
> form a **mood curve**. Averaging the curve gives one of four **mood categories**: happy, calm, sad or tense.
>
> The model is a **CNN + LSTM**. The CNN looks at each half second of a **log-mel spectrogram** (a picture of
> the sound). The LSTM reads these moments in order and keeps track of how the song develops.
>
> We trained and tested it on **DEAM**: 1,802 songs whose mood was rated every 0.5 s by human listeners.
> We compared it with simpler **baselines**. Then we applied it to **24,980 unlabelled songs from the Free
> Music Archive (FMA)** to compare the mood of 16 genres.

---

## Part 2 — Background: the ideas everything uses

### 2.1 Valence and arousal

Psychologists describe emotions with two axes (Russell's *circumplex model*):

- **Valence**: negative ↔ positive (sad, angry ↔ happy, content)
- **Arousal**: calm ↔ energetic (sleepy, relaxed ↔ excited, tense)

Both are numbers from −1 to +1 in our project. The two axes split the plane into four quadrants. These
are our four **mood categories**:

```
                 arousal +1 (energetic)
      tense / angry    |    happy / upbeat
   --------------------+--------------------  valence
      sad              |    calm / chill        -1 ... +1
                 arousal -1 (calm)
```

The centre of the cross is (0, 0), the middle of the scale. Moving it is possible; it's a design choice.

### 2.2 The two datasets

**DEAM** (Database for Emotional Analysis in Music, University of Geneva, 2013–2015):

- 1,802 songs: **1,744 excerpts of 45 s** (IDs 2–2000) and **58 full songs** (IDs 2001–2058, from 2015).
- Listeners moved a **slider** while listening. Their positions were averaged and recorded **every 0.5 s**,
  starting **at 15 s**: the first 15 s were for getting used to the song. An excerpt therefore has
  60 labels (15.0 s … 44.5 s), and a full song has up to 1,223.
- Separately, after listening, each listener gave **one overall rating** of the whole song on a 1–9 scale.
  We call these the *dynamic* labels (the curve) and the *static* labels (the overall rating).

**FMA medium** (Free Music Archive, Defferrard et al., 2017):

- 25,000 clips of 30 s, Creative Commons music, with a **top genre** for every track (16 genres).
- **No mood labels**: this is the real-world music we apply the finished model to.
- Trap: in the metadata file, "medium" means subsets `small` **and** `medium` (8,000 + 17,000).
- 20 clips are broken (empty or corrupt MP3s that come with FMA), so 24,980 are usable.

### 2.3 From sound to a picture: the log-mel spectrogram

- **Sound** is air pressure changing over time. A computer stores it as numbers: the **sample rate** is how
  many per second. We use **22,050 Hz**. The highest pitch you can capture is half the sample rate
  (the *Nyquist frequency*), so we keep sounds up to about 11 kHz. That's plenty for mood: the important
  sounds (voice, instruments, beat) are well below that.
- A **spectrogram** shows *which pitches are how loud at which moment*. The audio is cut into short
  overlapping windows of **2,048 samples** (`n_fft`, about 93 ms). For each window, the **Fourier transform**
  measures how strong every frequency is. The window moves forward by **525 samples** (the `hop`) each time.
- **Mel scale**: human hearing is not linear. 100 → 200 Hz is a huge step (an octave), while
  10,000 → 10,100 Hz is barely noticeable. The mel scale squeezes high frequencies together, like our ears do.
  We use **128 mel bands** (the rows of the picture).
- **Log / decibels (dB)**: hearing is also logarithmic in loudness: every ×10 in energy is +10 dB. Taking the
  log turns the huge range of energies into numbers our ears (and the network) can work with. We use
  absolute dB (`ref=1.0`), so loud songs stay louder than quiet ones. That matters for arousal.
- **Why hop = 525?** 22,050 / 525 = **42 frames per second**, so **0.5 s = exactly 21 frames**. Every label
  matches a whole number of frames, with no rounding.

**Result:** every song becomes a picture of **128 rows (pitch) × 42 columns per second (time)**.
One label = one slice of **128 × 21**.

### 2.4 Neural networks in five ideas

1. A **neuron** computes a weighted sum of its inputs and passes it through a simple function.
   A **layer** is many neurons; a **network** is layers stacked. The weights are what is learned.
2. The **loss** is one number that says how wrong the predictions are. Training = changing the weights so
   that the loss goes down.
3. **Gradient descent**: for every weight, compute in which direction the loss decreases (the *gradient*,
   via `loss.backward()`) and take a small step that way (`optimizer.step()`). The step size is the
   **learning rate**. **Adam** is a popular version that adapts the step size per weight.
4. One **epoch** = one pass over all training data. Data goes through in small groups (**batches**) of 16.
5. **Overfitting** = memorising the training songs instead of learning general rules: the model gets
   better on training data and worse on new data. Defences used here: a small model, **dropout**
   (randomly switching off 30 % of the CNN's outputs during training), **early stopping**, and
   judging everything on songs the model never trained on.

**Train / validation / test:** the model learns from the **train** songs. After each epoch we check it on the
**validation** songs to pick the best version and the best experiment. The **test** songs are used once, at
the very end. Because nothing was chosen based on them, the test score is an honest estimate for new music.

### 2.5 CNN: convolutional neural network

- A **convolution** slides a small filter (3 × 3 here) over the picture. At each position it computes how
  strongly that patch matches the filter. A filter can detect, say, "a sharp onset" or "a steady tone at
  this pitch". The network learns its filters by itself.
- **ReLU** sets negative values to 0. This lets stacked layers learn things that aren't just straight lines.
- **Batch normalisation** keeps the values in each layer in a stable range, so training is faster and steadier.
- **Max pooling** (2 × 2) keeps the strongest value of each small square. The picture gets smaller, and the
  next layer sees a larger area: early layers see small details, later layers see bigger patterns.
- **Global average pooling** at the end averages everything into one vector of 64 numbers: the CNN's
  summary of "what this half second sounds like".

### 2.6 LSTM: long short-term memory

- A **recurrent** network reads a sequence one step at a time and carries a **memory** (the hidden state)
  from step to step. Mood depends on context: a quiet bar after an explosion feels different from the same
  quiet bar in a lullaby.
- An **LSTM** is a recurrent network with **gates**: small learned switches that decide what to forget,
  what to store and what to output. This lets it keep information over many steps.
- **One-directional** reads the song forwards only, like a listener. **Bidirectional** has a second LSTM
  reading backwards, so each step also knows what comes later. We tried both.

### 2.7 How we measure quality

- **RMSE** (root mean squared error): the typical size of a mistake, in label units. Lower is better.
- **CCC** (concordance correlation coefficient), between −1 and 1 (1 = perfect):

  `CCC = 2·cov(prediction, truth) / (var(prediction) + var(truth) + (mean(prediction) − mean(truth))²)`

  It is like the normal correlation, but it is *also* lowered when the prediction has the wrong average
  (shifted) or the wrong spread (squeezed). A curve must match in shape **and** level. A model that always
  predicts the same number gets CCC = 0. CCC is the standard metric for emotion curves.
- **Accuracy**: the share of songs whose mood category is right.
- **Precision / recall / F1 per mood**: precision = "when the model says *calm*, how often is it right?";
  recall = "of all calm songs, how many did it find?"; F1 = a combination of both.
  **Macro F1** averages the F1 of the four moods equally, so the rare moods (calm, tense) count as much as
  happy. With imbalanced classes, accuracy alone flatters a model that mostly says "happy".
- **Confusion matrix**: a 4 × 4 table of true mood (rows) vs predicted mood (columns). The diagonal holds the hits.

---

## Part 3 — The pipeline, step by step

Every step is one script, run from the repository folder. Each script starts with a `STEP N` comment that
says what it does.

```
MP3s ──1──> spectrograms ──3──> (slice, label) pairs ──4──> split ──6──> trained model ──8──> test scores
DEAM CSVs ──2──> clean labels ──┘                                  └──9──> FMA moods by genre ──10──> figures
```

### Step 0 — Getting the data (`download_data.sh`, `get_data.ps1`)

- `download_data.sh` downloads the raw datasets (about 26 GB), checks every archive (FMA comes with
  SHA-1 checksums; for DEAM we check the byte size), unpacks them, and resumes if interrupted.
- Because the raw data is huge, the *processed* data (output of steps 1–3) is shared as zips in the GitHub
  release `data-v1`. `get_data.ps1` (Windows) / `get_data.sh` download them, check their SHA-256 checksums,
  unpack them into `data/`, and finally count the files in every folder.
- **Know:** why checksums? A multi-GB download can be truncated or corrupted. A checksum is a fingerprint:
  if one bit differs, the fingerprint is completely different.

### Step 1 — MP3 → log-mel spectrogram (`make_spectrograms.py`)

- For every MP3: `librosa.load` (convert to 22,050 Hz, mono) → `melspectrogram` (n_fft 2048, hop 525,
  128 mels) → `power_to_db` (decibels) → save as a `.npy` file in **float16** (half the size of float32,
  more than precise enough for dB values).
- Files that already exist are skipped, so the script can be stopped and restarted.
- Results: 1,802 / 1,802 DEAM songs; 24,980 / 25,000 FMA clips (the 20 failures are broken files in FMA itself).
- **Know:** the four settings and why: sample rate (Nyquist), n_fft (frequency detail), hop (42 frames/s,
  21 per label), 128 mels; and why log and mel (human hearing).

### Step 2 — Clean the labels (`prepare_labels.R`)

- Input: DEAM's `valence.csv` and `arousal.csv` (one row per song, one column per 0.5 s step, empty cells
  after the song ends) and the two song-level files.
- For every song: take its row, drop the empty cells (`NA`), keep only the steps that have **both**
  valence and arousal (for a few songs one curve is one step longer), and read the time from the column
  name (`sample_15500ms` → 15.5 s).
- This turns the **wide** table (one row per song) into a **long** table (one row per song and moment):
  `data/labels/dynamic_labels.csv` with 129,995 rows.
- The song-level ratings (1–9 scale) are moved to −1…+1 with **(x − 5) / 4**; spreads (std) are only divided
  by 4. Result: `data/labels/song_labels.csv` with 1,802 rows.
- **Know:** wide vs long; why `check.names = FALSE` + `trimws` (the headers had a leading space);
  why `(x − 5) / 4`; why the std is only divided.

### Step 3 — Pair each label with its slice (`align_slices.py`)

- For a label at time *t*, take the spectrogram frames from `t·42 − 21` to `t·42`: **the half second that
  ends at t**. Example: label at 15.0 s → frames 609–629.
- **Why the half second *before* t?** The slider position at *t* is the listener's reaction to what they
  have *just heard*, not to what is still to come.
- Output: one file per song, `data/aligned/<song_id>.npz`, with `X` (n_steps, 128, 21), `Y` (n_steps, 2)
  and `time_s`. 1,802 songs, 129,995 slices.

### Step 4 — Mood categories, split, normalisation (`make_split.py`)

- **Mood per song** = mood of the **average of its human curve** (the same thing the model will predict).
  Counts: happy 976, sad 385, tense 236, calm 205 (figure 1 shows every song on the mood map). Calm and
  tense are rare: valence and arousal are correlated in DEAM (energetic songs tend to be rated positive).
- **Split by song**, 70 / 15 / 15 → **1,261 train, 270 validation, 271 test songs**. Never by slice: slices of
  one song sound almost the same, so a song in both train and test would make the test too easy (*data leakage*).
- **Stratified** by mood + song type, so every split has the same share of each mood and of full songs
  (40 / 9 / 9 full songs). Fixed random seed (42), so the split is the same every time. It is saved in
  `splits/deam_split.csv` and committed, so everybody uses the same one.
- **Normalisation**: for each of the 128 mel bands, the mean and standard deviation over all frames of the
  **training songs only**. Later every value is turned into `(x − mean) / std`, so each band is centred
  around 0 with a spread of about 1. Networks learn much better like that. Using only training songs keeps
  the validation and test songs truly unseen.

### Step 5 — Feed the network (`dataset.py`)

- `DeamDataset(split)` loads every song of a split, normalises it, and cuts it into **sequences of 60 slices**
  (30 s). An excerpt is exactly one sequence; a full song becomes several. All sequences have the same
  length, so 16 of them can be stacked into one batch. Train: 1,511 sequences from 1,261 songs.
- `load_fma_clip` cuts a 30 s FMA clip into the same 60 slices of 128 × 21 (FMA has no 15 s offset).
- **Know:** what one item looks like: `X` (60, 128, 21), `Y` (60, 2).

### Step 6 — The model and its training (`model.py`, `train.py`)

**The model** (127,394 weights):

```
input (batch, 60, 128, 21)
  → every slice separately through the CNN:
      4 blocks: Conv 3×3 → BatchNorm → ReLU (→ MaxPool 2×2 in the first three)
      channels 1 → 16 → 32 → 64 → 64, then global average + dropout 0.3  →  64 numbers per slice
  → LSTM over the 60 vectors (64 hidden units; one- or bidirectional)
  → Linear layer → 2 numbers per step → tanh (keeps them between −1 and +1)
output (batch, 60, 2) = valence and arousal every 0.5 s
```

**The training** (same for every experiment):

- Loss = **MSE + (1 − CCC)**: MSE pulls every prediction close to its label; the CCC part rewards
  getting the *shape* of the curve right.
- Adam, learning rate 0.001, **halved** when the validation score hasn't improved for 3 epochs.
- After every epoch: score on the validation songs; keep the best version (**checkpoint**); stop after
  10 epochs without improvement (**early stopping**).
- Fixed seed and deterministic GPU settings, so a rerun gives the same numbers.

**The experiments** (all scored on validation):

| name | what changes | question it answers |
|---|---|---|
| `cnn_lstm_bi` | main model, bidirectional LSTM | — |
| `cnn_lstm_uni` | LSTM reads forwards only | does knowing the future help? |
| `cnn_lstm_bi_shift2` | each label paired with the slice 1 s earlier | do raters react with a delay? |
| `cnn_lstm_bi_weighted` | songs where raters agreed count more in the loss | do noisy labels hurt? |
| `cnn_only` | no LSTM (baseline) | what does the LSTM add? |

**Choosing the final model:** a variant only replaces the main model if it is better on validation by more
than 0.01 CCC. Smaller differences are within the randomness of training, and then the planned main model stays
(`final_model_name` in `common.py`).

### Step 7 — Baselines (`baselines.py`)

A baseline answers: *is the deep model worth it?*

- **Always the average**: predicts the training-set average for every step. CCC is 0 by definition.
  Any real model must beat it.
- **MFCC features + ridge regression**: no deep learning. Each slice is described by 40 classic numbers:
  20 **MFCCs** (a compact summary of the shape of the spectrum, i.e. timbre; MFCC 0 is the loudness),
  their average and their spread over the 21 frames. A **ridge regression** (linear regression with a
  penalty on large weights) predicts valence and arousal. The penalty strength is chosen on validation.
- The third baseline, **CNN only**, is trained in step 6.
- **Know:** why not DEAM's own openSMILE features? Their files cover the **whole original song**
  (e.g. 224 s for song 2), while our audio and labels are a 45 s excerpt from somewhere inside it. They
  don't line up, so we computed MFCCs from our own slices instead.

### Step 8 — Final evaluation (`evaluate.py`)

- The final model and the CNN-only model predict every test song **whole** (also the long full songs).
- Every model is scored the same way:
  - **per 0.5 s step**: RMSE and CCC of predicted vs human curve
  - **per song**: average of the predicted curve vs average of the human curve
  - **mood**: mood of the predicted average vs mood of the human average → accuracy, macro F1, confusion matrix
- **Subgroups** of the test songs: excerpts vs full songs; raters agreed vs disagreed.

### Step 9 — Apply to FMA (`predict_fma.py`)

- Every FMA clip → 60 slices → final model → a 30 s mood curve → its average → a mood category.
- The genre of each clip comes from `tracks.csv`. Per genre: number of clips, average valence and arousal,
  and the share of each mood.

### Step 10 — Figures (`plots.py`)

Nine figures in `results/figures/`, explained in Part 4. Figure 9 shows what the model sees: one song as
log-mel spectrogram, its 0.5 s slices and the human curves below.

---

## Part 4 — Results

All numbers come from `results/` and are reproduced exactly by running the pipeline again.

### 4.1 Choosing the final model (validation songs, `results/experiments.csv`, figure 2)

| experiment | best epoch | CCC valence | CCC arousal | CCC mean |
|---|---|---|---|---|
| `cnn_lstm_bi` (planned main model) | 23 | 0.615 | 0.809 | 0.712 |
| **`cnn_lstm_uni`** | 59 | **0.653** | 0.808 | **0.731** |
| `cnn_lstm_bi_shift2` | 44 | 0.633 | 0.803 | 0.718 |
| `cnn_lstm_bi_weighted` | 44 | 0.635 | 0.809 | 0.722 |
| `cnn_only` | 52 | 0.520 | 0.734 | 0.627 |

`cnn_lstm_uni` is 0.019 better than the planned bidirectional model, more than the 0.01 margin, so it is the
**final model**. Figure 2 shows the validation score per epoch: noisy at first, then levelling off; the dot is
the epoch that was kept.

### 4.2 Test results (271 test songs, `results/test_metrics.csv`, figure 4)

| | CNN + LSTM | CNN only | MFCC + ridge | always the average |
|---|---|---|---|---|
| CCC valence, per 0.5 s | **0.664** | 0.535 | 0.210 | 0 |
| CCC arousal, per 0.5 s | **0.766** | 0.683 | 0.538 | 0 |
| RMSE valence, per 0.5 s | **0.208** | 0.234 | 0.244 | 0.257 |
| RMSE arousal, per 0.5 s | **0.183** | 0.211 | 0.221 | 0.274 |
| CCC valence, song average | 0.680 | 0.686 | 0.324 | 0 |
| CCC arousal, song average | **0.795** | 0.778 | 0.584 | 0 |
| mood accuracy | 0.635 | **0.657** | 0.605 | 0.542 |
| mood macro F1 | **0.543** | 0.513 | 0.387 | 0.176 |

**How to read it:**

- The CNN + LSTM is the best at the main task, the curve every 0.5 s: CCC 0.66 for valence and 0.77 for
  arousal, far above the classic-feature baseline (0.21 / 0.54). The test scores are close to the validation
  scores (0.653 / 0.808), so the model didn't overfit to the validation songs either.
- **The LSTM's contribution is the curve over time.** Per step it adds +0.13 (valence) and +0.08 (arousal)
  over the CNN alone. For the *average* of a song the two are about equal: averaging smooths away the
  moment-to-moment errors that the LSTM fixes.
- **Arousal is easier than valence** for every model. Energy is in the sound; positivity needs more context.
- **Accuracy vs macro F1:** "always the average" lands in the happy quadrant for every song and still gets
  54 % accuracy, because 54 % of the test songs are happy. Its macro F1 (0.18) shows it is useless. The CNN only
  model has slightly higher accuracy than the CNN + LSTM, but a lower macro F1: it finds the rare moods less often.

### 4.3 Moods (figure 5, `results/confusion_matrix.csv`)

| true ↓ / predicted → | happy | calm | sad | tense | found (recall) |
|---|---|---|---|---|---|
| happy (147) | **104** | 10 | 13 | 20 | 71 % |
| calm (31) | 7 | **12** | 12 | 0 | 39 % |
| sad (57) | 6 | 7 | **41** | 3 | 72 % |
| tense (36) | 10 | 3 | 8 | **15** | 42 % |

- The mistakes are almost always to a **neighbouring** quadrant: calm ↔ sad (same low arousal, valence close to
  0), happy ↔ tense (same high arousal). Opposite corners are rarely confused (calm → tense: 0).
  The model gets the arousal half right much more often than the valence half, as the CCC already showed.
- Calm and tense, the rare moods, are found least often.

### 4.4 Subgroups of the test songs (`results/subgroups.csv`)

| group | songs | CCC valence | CCC arousal | mood accuracy |
|---|---|---|---|---|
| 45 s excerpts | 262 | 0.667 | 0.781 | 64 % |
| full songs | 9 | 0.624 | 0.680 | 44 % |
| raters agreed | 136 | 0.690 | 0.783 | 64 % |
| raters disagreed | 135 | 0.618 | 0.746 | 63 % |

### 4.5 FMA genres (figures 6, 7, 8, `results/fma_genres.csv`)

All 24,980 clips: **happy 43.9 %, tense 25.8 %, sad 23.0 %, calm 7.4 %.**

| genre | clips | valence | arousal | most common mood |
|---|---|---|---|---|
| Rock | 7,098 | −0.02 | **0.36** | happy 50 %, tense 41 % |
| Electronic | 6,311 | 0.10 | 0.18 | happy 54 % |
| Experimental | 2,250 | −0.13 | 0.06 | sad 41 %, tense 32 % |
| Hip-Hop | 2,192 | −0.03 | 0.22 | tense 44 %, happy 44 % |
| Folk | 1,518 | −0.02 | −0.06 | sad 48 % |
| Instrumental | 1,349 | −0.10 | −0.11 | sad 61 % |
| Pop | 1,186 | 0.06 | 0.15 | happy 55 % |
| International | 1,018 | 0.15 | 0.17 | happy 67 % |
| Classical | 619 | −0.14 | **−0.22** | sad 79 % |
| Old-Time / Historic | 510 | −0.11 | −0.07 | sad 68 % |
| Jazz | 384 | 0.05 | 0.04 | happy 47 %, sad 34 % |
| Country | 178 | **0.19** | 0.28 | happy 82 % |
| Soul-RnB | 154 | 0.18 | 0.25 | happy 71 % |
| Spoken | 118 | −0.14 | −0.06 | sad 69 % |
| Blues | 74 | 0.05 | 0.13 | happy 51 % |
| Easy Listening | 21 | 0.10 | 0.03 | happy 62 % (only 21 clips) |

- **Plausible pattern:** Rock and Hip-Hop have the highest energy, split between happy and tense (the model
  separates them by valence). Country, Soul-RnB and International are the most positive. Classical has the
  lowest energy.
- **"Sad" here mostly means "quiet and not clearly positive".** Calm is rare in DEAM (205 songs) and the model
  predicts it rarely (7 %). Low-energy music with valence just below 0 lands in the sad quadrant. That's why
  Classical comes out 79 % sad, and Spoken (speech, no music) and old recordings (Old-Time / Historic) as well.
- Figure 8 shows single FMA clips: the mood really does change within 30 s.

---

## Part 5 — What we found along the way

These are the observations that explain the results. They make the best talking points, because they show
that we understood the data and the model, not just ran them.

**1. The labels come on two different scales.**
DEAM has two kinds of labels: the curve (every 0.5 s) and one overall rating per song, given separately.
They don't agree in level: the curves are on average **0.12 higher in valence and 0.18 higher in arousal** than
the overall ratings (`make_split.py` prints this). In our first version the mood categories came from the
overall ratings while the model learned the curves, so the model seemed too "happy". Together with a test split
that by chance held many of the harder full songs (see 2), the test valence was much worse than validation
(0.48 vs 0.66). **Fix:** the mood of a song is now taken from the average of its own curve, exactly what the
model predicts, and the split is stratified by mood and song type. The lesson: check that the thing you
predict and the thing you score against are measured the same way.

**2. The full songs are harder.**
The 58 full songs were annotated in a later year of DEAM, under different conditions, and are much longer than
anything the model trains on in one piece (several minutes vs 30 s sequences). On them the arousal CCC drops
from 0.78 to 0.68. That's why the split is stratified by song type: otherwise one split could get many full
songs by chance and look worse for no real reason. (With only 9 full test songs, the 44 % mood accuracy
there is not very reliable.)

**3. The model is better where people agree.**
On the songs where the raters disagreed most, valence CCC is 0.62; where they agreed, 0.69. Part of the
"error" is noise in the labels themselves: when people can't agree, there is no single right answer to learn.

**4. Predictions are pulled towards the middle.**
In figure 3 the model's curves are flatter and closer to 0 than the human ones (e.g. songs 872 and 660).
When the model is unsure, a value near the average is the safest guess for a squared-error loss
(*regression towards the mean*). The CCC part of the loss works against this, but doesn't remove it.
This is also why songs near the centre of the cross often end up in the wrong quadrant.

**5. The LSTM needs a few seconds to warm up.**
The first 2–5 s of a predicted curve often start near 0 and then move to the right level (figure 3, song 1369
valence and song 253). The LSTM starts with an empty memory, while the human raters had already heard 15 s
of the song when their curve begins.

**6. The LSTM matters; its variants hardly do.**
Adding the LSTM to the CNN raises the validation CCC from 0.63 to 0.71–0.73. But the four LSTM variants are all
within 0.02 of each other, and in an earlier run the order of one- and bidirectional was the other way round.
Differences that small come from the random start of training, not from the idea being tested. So:

- *Bidirectional* (seeing the future) does not clearly help.
- *Shift by 1 s* (rater reaction delay) does not clearly help, although figure 9 shows that raters do react
  with some delay. A 0.5 s slice plus an LSTM memory may already absorb the delay.
- *Weighting* songs by rater agreement does not clearly help.
That is why the final-model rule demands a margin of 0.01 before switching.

**7. Classic features catch energy, not positivity.**
MFCCs + ridge regression get a reasonable arousal (0.54) but poor valence (0.21). Timbre and loudness show how
energetic the sound is, but whether it feels positive needs patterns over time (harmony, melody, rhythm), which
the CNN + LSTM can learn and a linear model on 40 numbers can't.

**8. Calm is the hardest mood.**
It is the rarest (205 songs, 11 %) and lies between sad and happy, with valence close to 0. The model finds
39 % of calm test songs, and on FMA only 7 % of clips are predicted calm.

---

## Part 6 — Limitations (say them before someone else does)

- **Small and particular dataset.** 1,802 songs, mostly Western pop, rock, electronic and classical from free
  music sites. A model trained on it knows that kind of music best.
- **Labels are subjective and noisy.** Listeners disagree, and the slider curves are averages of only a few
  raters per song. No model can be more accurate than the raters agree with each other.
- **Valence is harder than arousal.** Arousal (energy) is in the sound itself: loudness, tempo, density.
  Valence (positive vs negative) depends more on harmony, lyrics and culture, which a 0.5 s spectrogram slice
  only partly shows. This is the case in every published work on DEAM, not just ours.
- **The mood categories are a simplification.** Four boxes with a fixed centre at (0, 0). A song just above or
  below the line flips category with a tiny change in its average, so mood accuracy punishes small errors near
  the centre. The curve scores (CCC, RMSE) are the fairer measure.
- **Calm and tense are rare** (about 11–13 % of songs each), so the model sees few examples of them.
- **FMA has no mood labels.** The genre results can't be checked against people. They are a *prediction*:
  they show what the model learned, applied to new music. Also, FMA clips are not mixed and mastered like
  DEAM's, so loudness levels can differ, and loudness feeds into arousal.
- **The LSTM needs a few seconds to warm up.** Raters had already heard 15 s when their curve begins; the model
  starts from zero memory. The first seconds of a predicted curve are therefore less reliable.
- **No human baseline.** We did not measure how well one rater predicts the others, which would show the best
  score that is realistically possible.

---

## Part 7 — Questions you may get (with answers)

**Why valence and arousal instead of mood words directly?**
They are continuous and change over time, so they can describe how a song develops. Words are easy to get from
them (quadrants), but not the other way round. They are also what DEAM annotated.

**Why a spectrogram and not the raw audio?**
Raw audio is 22,050 numbers per second, and the network would first have to learn what frequencies are.
The log-mel spectrogram already shows pitch and loudness the way ears hear them, so a small network can learn
from relatively few songs.

**Why hop 525?**
It gives exactly 42 frames per second, so every 0.5 s label covers exactly 21 frames, with no rounding.

**Why a CNN and an LSTM, and not just one of them?**
The CNN recognises what a half second *sounds like* (timbre, rhythm, texture). It does that for every slice
separately. The LSTM connects the slices over time, like a listener's memory. The CNN-only baseline shows
what the LSTM adds.

**Your final model is one-directional, but you planned a bidirectional one. Why?**
We use a fixed rule (`final_model_name` in `common.py`): the planned bidirectional model is replaced only if a variant is
better on validation by more than 0.01 CCC. The one-directional LSTM was 0.019 better (0.731 vs 0.712), so it
won. Honestly, the difference is small, and in an earlier run the order was reversed, so the real conclusion
is "seeing the future does not clearly help". A nice side effect: the one-directional model works like a
listener, so it could also run live, while the music plays.

**Why split by song?**
The slices of one song are very similar. If some were in training and others in the test, the model would
partly recognise songs it has already heard, and the test score would be too optimistic.

**Why is the normalisation computed on the training songs only?**
Using validation or test songs would leak information about them into training. Everything the model or the
preprocessing learns has to come from the training songs alone.

**What is CCC and why use it rather than correlation?**
Correlation only measures whether the curves go up and down together. CCC also requires the right level and
the right spread. A prediction that is always 0.3 too high has a perfect correlation but a lower CCC.

**Why MSE + (1 − CCC) as the loss?**
MSE alone lets the model play safe and predict values close to the average (a flat curve), which gives a low
CCC. The CCC part rewards following the ups and downs.

**Why macro F1 and not just accuracy?**
Half of the songs are happy. A model that always says "happy" already gets about 54 % accuracy but a macro F1
of only about 0.18. Macro F1 counts the four moods equally.

**How do you know the model didn't overfit?**
Early stopping on the validation songs, dropout, a small model (127k weights), and the final test on 271 songs
that influenced no decision at all. The test scores are close to the validation scores.

**Why is the test set not used to pick the best experiment?**
Then the test score would be optimistic: we would have chosen the experiment that happens to fit these
particular songs best. Choosing on validation keeps the test an honest estimate.

**Why didn't you use DEAM's ready-made openSMILE features for the baseline?**
They describe the whole original song, while our audio and labels are a 45 s excerpt from inside it; the time
axes don't match (e.g. 224 s of features for a 45 s clip). We computed MFCCs from our own slices instead.

**Can the results be reproduced?**
Yes. The split, the normalisation and the trained models are in the repository. All scripts use seed 42, and
training uses deterministic GPU settings, so running the pipeline again gives the same numbers. We checked this
by deleting all outputs and running everything from the start.

**What would you do with more time?**
Use more data (e.g. PMEmo, or more full songs); a pretrained audio network as the CNN; lyrics as a second input
for valence; measure the agreement between raters as an upper bound; give the LSTM the first 15 s so it
starts warmed up.

---

## Part 8 — A 10-minute presentation outline

1. **The question** (1 min): can a computer hear the mood of music, and how it changes over a song?
2. **Valence and arousal** (1 min): the two axes, the four quadrants.
3. **Data** (1 min): DEAM (rated every 0.5 s), FMA (unlabelled, 16 genres).
4. **From sound to picture** (1 min): log-mel spectrogram, 0.5 s slices, the alignment rule.
5. **The model** (1.5 min): CNN per slice → LSTM over time → valence/arousal every 0.5 s.
6. **Training and fair testing** (1 min): split by song, validation for every choice, test used once.
7. **Results** (1.5 min): figure 4 (vs baselines), figure 3 (example curves), figure 5 (confusion matrix).
8. **Genres** (1 min): figure 6 and 7.
9. **What we learned + limitations** (1 min): Part 5 and Part 6.
