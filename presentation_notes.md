# Presentation: speaker notes

What to say on each slide of [`presentation.pdf`](presentation.pdf). The numbers match the page numbers of the PDF.

## 1. Music Mood Recognition from Audio

Introduce the team and the one-sentence idea: the model listens to a song and describes its mood every 0.5 seconds as two numbers, valence and arousal. The blue and orange lines are the two curves we will see on many slides: blue is always valence, orange is always arousal.

## 2. Can a computer hear the mood of a song, and how it changes from moment to moment?

Motivation. Playlists, recommendation and film music all use mood, usually as one tag per song. Our goal is a curve instead of a tag: the model says how positive and how energetic the music feels at every half second. One label per song is still possible: the average of the curve.

## 3. Valence and arousal

This is Russell’s circumplex model of emotion. Horizontal axis valence (left negative, right positive), vertical axis arousal (bottom calm, top energetic). The four quadrants give the four moods. The centre of the cross is (0, 0), the middle of the rating scale. Note: blue text is valence, orange text is arousal throughout the deck.

## 4. One dataset to learn from, one to explore

DEAM: Database for Emotional Analysis in Music (Aljanaki, Yang and Soleymani, 2017). Listeners moved a slider while listening; their positions were averaged every 0.5 s. The first 15 s were for getting used to the song, so the curves start at 15 s. Each listener also gave one overall rating per song on a 1–9 scale. FMA: Defferrard et al., 2017. 25,000 clips; 20 are broken files, so 24,980 are usable.

## 5. Every half second becomes a 128 × 21 image

A log-mel spectrogram shows which pitches are how loud at each moment: time to the right, pitch upwards, brightness is loudness. Mel and decibels squeeze frequencies and loudness the way our ears do. The hop of 525 samples gives 42 frames per second, so each 0.5 s label covers exactly 21 frames. A label at time t describes what the listener has just heard, so it is paired with the slice that ends at t. In this example the beat starts at 21 s and the human curves rise slowly afterwards: raters react with some delay.

## 6. A CNN hears each moment, an LSTM follows the song

Each 0.5 s slice goes through the same CNN: four convolution blocks with 16, 32, 64 and 64 filters, then a global average gives 64 numbers per slice, with dropout 0.3. The LSTM with 64 hidden units reads these 60 vectors in order and keeps a memory. A linear layer and tanh give valence and arousal for every step. The model is small (127k weights) because DEAM has only 1,802 songs: a big model would memorise them.

## 7. Split by song; the test songs are used once

70 / 15 / 15 split by song with a fixed seed, stratified by mood and by song type (45 s excerpt or full song). Normalisation numbers come from the training songs only. Training: Adam with learning rate 0.001, halved when validation stops improving; after every epoch the model is scored on the validation songs and the best version is kept; training stops after 10 epochs without improvement. CCC is the concordance correlation: 1 means the curves agree in shape, level and spread.

## 8. The LSTM matters; its variants hardly do

Five experiments, all trained the same way and scored on the 270 validation songs. Adding the LSTM to the CNN gives +0.08 to +0.10 CCC. The variants test three ideas: does seeing the future help (bidirectional), do raters react with a delay (shift by 1 s), do noisy labels hurt (weighting). None of them clearly helps: differences under 0.02, and in an earlier run uni and bi swapped places. The final model is the one-directional LSTM, which also works like a real listener and could run live.

## 9. Clearly better than every baseline

The test songs were used once, at the very end. The CNN + LSTM beats the CNN alone by 0.13 for valence and 0.08 for arousal per step, and beats the classic MFCC + ridge baseline by far. Always predicting the average gives CCC 0 by definition. Arousal is easier than valence for every model: energy is in the sound itself, positivity needs harmony, melody and context. The test scores are close to validation (0.653 and 0.808), so there is no sign of overfitting.

## 10. Right level and direction, but too careful

Gray is the human curve, colour is the model: left valence, right arousal. Song 872 is calm (positive valence, low arousal) but the model predicts valence slightly below 0, so it becomes sad: a small error near the centre flips the category. This is regression towards the mean: with a squared-error loss, being unsure means predicting close to the average.

## 11. Mistakes go to the neighbouring quadrant

Rows are the true mood, columns the predicted one. Most errors are between quadrants that share the same arousal, because arousal is predicted better than valence. Macro F1 averages the F1 of the four moods equally, so the rare moods count as much as happy. A model that always says happy would already get 54 % accuracy, because 54 % of the test songs are happy, but its macro F1 is only 0.18.

## 12. Each genre has its own place on the mood map

Every FMA clip went through the final model, which gives a 30 s mood curve; its average gives the clip’s valence and arousal. The dot of a genre is the average over its clips, the dot size is the number of clips. The genre averages are all fairly close to the centre, because each genre mixes very different songs. The order is plausible: rock and hip-hop loud and energetic, country and soul positive, classical calm.

## 13. Country is happy, classical is quiet

Share of each predicted mood per genre. Rock: 50 % happy, 41 % tense. Hip-Hop: 44 % each. Country 82 % happy. Classical 79 % sad: careful with the word, it means low energy with valence just below zero. Calm has only 205 songs in DEAM, so the model rarely predicts it and quiet music falls into the sad quadrant instead. Spoken is speech, not music, and old recordings sound dull and quiet, which also reads as sad.

## 14. Four findings behind the numbers

Finding 1 was a real bug: at first the moods came from the overall ratings while the model learned the curves, so the model looked too happy. Together with too many full songs in the first test split, test valence was only 0.48. Mood from the curve and a split stratified by mood and song type fixed both. Lesson: score against exactly the quantity you predict. Finding 2: the model does best where humans agree. Finding 3: the 58 full songs were annotated in 2015 under other conditions; the split is stratified so each part gets its share. Finding 4: only trust differences larger than the run-to-run noise.

## 15. What the model can’t know yet

Say the limitations before someone asks. Valence is harder than arousal in every published DEAM study: arousal is in the sound (loudness, tempo, density), valence needs harmony and meaning. The four mood boxes are a simplification: a song near the centre flips category with a tiny change. FMA clips are mixed differently from DEAM, so loudness, and therefore arousal, can be shifted.

## 16. Questions?

Open for questions. The study guide in the repository has a list of likely questions with answers.
