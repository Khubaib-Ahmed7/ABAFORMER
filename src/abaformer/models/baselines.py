"""Sequence baselines re-implemented under the identical pipeline (same windows, normalisation,
splits, loss and selection rule as ABAFormer). All take x: (B, T, C) and return logits (B, 3)."""
from __future__ import annotations

import torch
import torch.nn as nn


class RNNClassifier(nn.Module):
    """LSTM / GRU / BiLSTM, classifier on the top layer's final hidden state (as in ALATT [27] and
    the v1 notebook's LSTMClassifier)."""

    def __init__(self, input_dim=36, cell="lstm", hidden=128, num_layers=1, bidirectional=False,
                 dropout=0.1, num_classes=3):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.rnn = rnn(input_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                       dropout=dropout if num_layers > 1 else 0.0)
        self.bi = bidirectional
        out = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, num_classes))

    def forward(self, x):
        _, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h        # LSTM returns (h_n, c_n)
        h = torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]
        return self.head(h)


class _TCNBlock(nn.Module):
    def __init__(self, ch, k, d, dropout):
        super().__init__()
        pad = (k - 1) * d
        self.net = nn.Sequential(
            nn.ConstantPad1d((pad, 0), 0.0), nn.Conv1d(ch, ch, k, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Dropout(dropout),
            nn.ConstantPad1d((pad, 0), 0.0), nn.Conv1d(ch, ch, k, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return torch.relu(x + self.net(x))


class TCN(nn.Module):
    """Temporal convolutional network (Bai et al. 2018): causal dilated residual blocks, global average pool."""

    def __init__(self, input_dim=36, channels=96, kernel=5, dilations=(1, 2, 4, 8), dropout=0.1, num_classes=3):
        super().__init__()
        self.inp = nn.Conv1d(input_dim, channels, 1)
        self.blocks = nn.Sequential(*[_TCNBlock(channels, kernel, d, dropout) for d in dilations])
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(h.mean(-1))


class CNN1D(nn.Module):
    """Plain 3-layer 1D-CNN with global average pooling."""

    def __init__(self, input_dim=36, channels=(64, 128, 128), kernel=5, dropout=0.1, num_classes=3):
        super().__init__()
        layers, c_in = [], input_dim
        for c in channels:
            layers += [nn.Conv1d(c_in, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(dropout)]
            c_in = c
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, num_classes)

    def forward(self, x):
        return self.head(self.net(x.transpose(1, 2)).mean(-1))
