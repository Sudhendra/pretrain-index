"""Heads on fixed per-residue embeddings. No structure metadata enters the forward pass."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dataset import AA

WIDTH = 32
LOCAL = 20 + 6
VARIANTS = ("linear", "pointwise", "cnn", "adam", "hybrid")


def features(seq):
    aa = torch.tensor([AA.index(s) for s in seq])
    left = torch.arange(len(seq), dtype=torch.float)
    right = left.flip(0)
    ends = torch.stack(
        [torch.exp(-d / k) for d in (left, right) for k in (3, 12, 40)], dim=1
    )
    return torch.cat([F.one_hot(aa, 20).float(), ends], dim=1)


class Residual(nn.Module):
    """Pre-normalized local convolution with a SwiGLU output gate."""

    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        kernel = 5 if dilation else 1
        self.conv = nn.Conv1d(
            width, 2 * width, kernel, padding=2 * dilation, dilation=max(1, dilation)
        )
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(0.15))

    def forward(self, x, valid):
        # Mask between blocks too. Padded hidden states must never feed real positions.
        y = self.norm(x) * valid.unsqueeze(-1)
        gate, value = self.conv(y.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        return x + self.out(F.silu(gate) * value)


class Head(nn.Module):
    def __init__(self, variant, embed_dim):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant == "linear":
            self.output = nn.Linear(embed_dim, 1)
            return
        if variant != "cnn":
            self.context = nn.Linear(embed_dim, WIDTH)
        self.local = nn.Linear(6 if variant == "pointwise" else LOCAL, WIDTH)
        dilations = (0, 0) if variant == "pointwise" else (1, 3)
        self.blocks = nn.ModuleList(Residual(WIDTH, d) for d in dilations)
        self.output = nn.Sequential(nn.RMSNorm(WIDTH), nn.Linear(WIDTH, 1))

    def forward(self, embedding, local, valid):
        if self.variant == "linear":
            return self.output(embedding).squeeze(-1)
        h = self.local(local[..., 20:] if self.variant == "pointwise" else local)
        if self.variant != "cnn":
            h = h + self.context(embedding)
        for block in self.blocks:
            h = block(h, valid)
        return self.output(h).squeeze(-1)


def optimizer(model, peak):
    if model.variant == "adam":
        return torch.optim.Adam(model.parameters(), lr=peak)
    groups = [
        {
            "params": [p for p in model.parameters() if (p.ndim > 1) == decay],
            "weight_decay": 0.02 if decay else 0.0,
        }
        for decay in (True, False)
    ]
    return torch.optim.AdamW(groups, lr=peak)


def schedule(step, total):
    warm = max(1, round(total * 0.08))
    if step <= warm:
        return step / warm
    return 0.1 + 0.9 * (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2
