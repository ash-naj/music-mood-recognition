"""
Small helpers used by several steps: the mood rule and the two evaluation metrics.
"""

import numpy as np

MOODS = ["happy", "calm", "sad", "tense"]


def mood_category(valence, arousal):
    """
    Turn one (valence, arousal) pair into one of the 4 mood words.
    The centre of the cross is (0, 0), the middle of the rating scale.

              arousal >= 0
        tense      |      happy
        -----------+-----------  valence >= 0
         sad       |      calm
    """
    if valence >= 0 and arousal >= 0:
        return "happy"
    if valence >= 0 and arousal < 0:
        return "calm"
    if valence < 0 and arousal < 0:
        return "sad"
    return "tense"                                 # valence < 0 and arousal >= 0


def rmse(prediction, truth):
    """Root mean squared error: the typical size of a mistake, in label units (-1 ... +1)."""
    return float(np.sqrt(np.mean((prediction - truth) ** 2)))


def ccc(prediction, truth):
    """
    Concordance correlation coefficient, between -1 and +1 (1 = perfect).
    Like the normal correlation, but it is also lowered when the prediction is shifted
    (wrong average) or squeezed (wrong spread), so a curve has to match in shape AND in level.
    """
    mean_p, mean_t = np.mean(prediction), np.mean(truth)
    var_p, var_t = np.var(prediction), np.var(truth)
    covariance = np.mean((prediction - mean_p) * (truth - mean_t))
    return float(2 * covariance / (var_p + var_t + (mean_p - mean_t) ** 2))


MAIN_MODEL = "cnn_lstm_bi"
MIN_IMPROVEMENT = 0.01


def final_model_name(experiments):
    """
    Choose the final model from results/experiments.csv (validation scores only, never test).
    A variant of the main model only replaces it if it is better by more than MIN_IMPROVEMENT:
    smaller differences are within the random noise of training, and then the simpler model wins.
    """
    with_lstm = experiments[experiments["use_lstm"]].set_index("name")["val_ccc_mean"]
    best = with_lstm.idxmax()
    if with_lstm[best] - with_lstm[MAIN_MODEL] > MIN_IMPROVEMENT:
        return best
    return MAIN_MODEL
