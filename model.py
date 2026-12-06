"""
STEP 6a

The CNN + LSTM model (and the CNN-only baseline, which is the same model without the LSTM).

    input   (batch, T, 128, 21)     T slices of 0.5 s, each 128 mel bands x 21 frames
    CNN     looks at ONE slice at a time and turns it into 64 numbers ("what does this moment sound like")
    LSTM    reads the T vectors in order and remembers what came before ("how is the song developing")
    Linear  turns each step into 2 numbers: valence, arousal; tanh keeps them between -1 and +1
    output  (batch, T, 2)
"""

import torch
import torch.nn as nn


def conv_block(channels_in, channels_out, pool):
    """Conv 3x3 -> BatchNorm -> ReLU (-> MaxPool 2x2, which halves height and width)."""
    layers = [
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),   # padding=1 keeps the size
        nn.BatchNorm2d(channels_out),              # keeps the numbers in a stable range, trains faster
        nn.ReLU(),                                 # negative -> 0: lets the network learn non-linear things
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))            # keep the strongest value of every 2x2 square
    return nn.Sequential(*layers)


class SliceEncoder(nn.Module):
    """CNN for one 0.5 s slice: (1, 128, 21) -> 64 numbers."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(1, 16, pool=True),          # (16, 64, 10)
            conv_block(16, 32, pool=True),         # (32, 32, 5)
            conv_block(32, 64, pool=True),         # (64, 16, 2)
            conv_block(64, 64, pool=False),        # (64, 16, 2)
        )
        self.average = nn.AdaptiveAvgPool2d(1)     # average over frequency and time -> (64, 1, 1)
        self.dropout = nn.Dropout(0.3)             # in training, randomly switch off 30 %: against memorising

    def forward(self, x):
        x = self.blocks(x)
        x = self.average(x).flatten(1)             # (n, 64)
        return self.dropout(x)


class MoodModel(nn.Module):
    def __init__(self, use_lstm=True, bidirectional=True, hidden=64):
        super().__init__()
        self.encoder = SliceEncoder()
        self.use_lstm = use_lstm
        if use_lstm:
            # bidirectional: one LSTM reads the song forwards, a second one backwards, and both are joined
            self.lstm = nn.LSTM(input_size=64, hidden_size=hidden, batch_first=True, bidirectional=bidirectional)
            out_size = hidden * 2 if bidirectional else hidden
        else:
            out_size = 64                          # CNN-only: every slice is predicted on its own
        self.output = nn.Linear(out_size, 2)

    def forward(self, x):
        batch, T = x.shape[0], x.shape[1]
        x = x.reshape(batch * T, 1, 128, 21)       # all slices of all songs side by side for the CNN
        x = self.encoder(x)                        # (batch * T, 64)
        x = x.reshape(batch, T, 64)                # back into sequences
        if self.use_lstm:
            x, _ = self.lstm(x)                    # (batch, T, hidden or 2 * hidden)
        return torch.tanh(self.output(x))          # (batch, T, 2), between -1 and +1


def ccc_loss(prediction, truth):
    """1 - CCC, averaged over valence and arousal (0 would be a perfect match)."""
    total = 0
    for k in range(2):                             # 0 = valence, 1 = arousal
        p, t = prediction[..., k].flatten(), truth[..., k].flatten()
        covariance = ((p - p.mean()) * (t - t.mean())).mean()
        ccc = 2 * covariance / (p.var(unbiased=False) + t.var(unbiased=False) + (p.mean() - t.mean()) ** 2)
        total = total + (1 - ccc)
    return total / 2


if __name__ == "__main__":                         # quick check: python model.py
    model = MoodModel()
    x = torch.randn(4, 60, 128, 21)
    print("output:", tuple(model(x).shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
