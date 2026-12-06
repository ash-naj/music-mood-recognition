"""
STEP 1

Converting each mp3 from the dataset into a log-mel spectrogram
human perception of pitch and loudness differ to the original mathematical numbers.
the log part turns energy ratio to dB that basically means if the energy gets 10 times bigger, decibel levels get +10.
┌──────────────┬────────┐
│ Energy ratio │   dB   │
├──────────────┼────────┤
│ ×1           │ 0 dB   │
├──────────────┼────────┤
│ ×10          │ +10 dB │
├──────────────┼────────┤
│ ×100         │ +20 dB │
├──────────────┼────────┤
│ ×1,000,000   │ +60 dB │
└──────────────┴────────┘
the mel part is basically warping the frequency axis so it better represents human hearing of pitch.
- 100 Hz → 200 Hz: a huge jump (one full octave)
- 10,000 Hz → 10,100 Hz: we can barely hear any difference
"""


import glob      # finds files that match a pattern like "folder/... .mp3"
import os        # checks if the file exists, creates folders

import librosa   # audio library: reads MP3s and computes spectrograms
import numpy as np

"""
audio samples per second; every song is converted to this rate. the reason
that this number is chosen : The highest frequency you can capture is half the sample rate, so 
22,050 Hz captures sound up to about 11,000 Hz.
"""
SAMPLE_RATE = 22050
N_FFT = 2048         # how many samples are analysed at once to measure the frequencies
HOP = 525
N_MELS = 128

DATASETS = [
    ("data/deam/MEMD_audio/*.mp3", "data/spectrograms/deam"),
    ("data/fma/fma_medium/*/*.mp3", "data/spectrograms/fma"),
]

for mp3_pattern, out_folder in DATASETS:
    os.makedirs(out_folder, exist_ok=True)
    mp3_files = sorted(glob.glob(mp3_pattern))

    for i, mp3_path in enumerate(mp3_files):
        name = os.path.basename(mp3_path).replace(".mp3", "")
        out_path = os.path.join(out_folder, name + ".npy")

        if os.path.exists(out_path):   # if the mp3 is already converted then skip it
            continue

        try:
            # resample to our chosen sample rate and make the file mono
            y, sr = librosa.load(mp3_path, sr=SAMPLE_RATE, mono=True)

            # creating the mel spectrogram
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)

            # converting energy levels to dB
            log_mel = librosa.power_to_db(mel, ref=1.0)

            np.save(out_path, log_mel.astype(np.float16))

        except Exception as error:
            print("could not convert", mp3_path, "->", error)

        if i % 500 == 0:
            print(out_folder, i, "/", len(mp3_files))

print("done")
