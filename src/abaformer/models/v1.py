"""ABAFormer v1 as described in the submitted manuscript (Sec. 4, Algorithm 1):
early concatenation of all channels -> Linear(d_in,128) -> sinusoidal PE ->
3 x post-norm TransformerEncoderLayer (8 heads, FFN 256, dropout 0.1, ReLU) ->
temporal mean pool -> MLP 128 -> 64 -> ReLU -> Dropout -> 3 logits."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ABAFormerV1(nn.Module):
    def __init__(self, input_dim=36, d_model=128, nhead=8, num_layers=3, dim_feedforward=256,
                 dropout=0.1, num_classes=3, pool="mean", head="mlp"):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        self.pos = SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool = pool
        if head == "mlp":
            self.classifier = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout),
                                            nn.Linear(d_model // 2, num_classes))
        else:
            self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):  # x: (B, T, input_dim)
        h = self.encoder(self.pos(self.input_fc(x)))
        h = h.mean(1) if self.pool == "mean" else h[:, 0]
        return self.classifier(h)
