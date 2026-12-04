"""
attention.py

SAGAN-style 2D self-attention and Conditional Batch Normalization (CBN)
building blocks for long-range climate teleconnections and month conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class SelfAttention2d(nn.Module):
    """Non-local self-attention allowing distant grid cells to interact directly."""

    def __init__(self, in_channels: int):
        super().__init__()
        reduced = max(in_channels // 8, 1)
        self.query = spectral_norm(nn.Conv2d(in_channels, reduced, kernel_size=1))
        self.key = spectral_norm(nn.Conv2d(in_channels, reduced, kernel_size=1))
        self.value = spectral_norm(nn.Conv2d(in_channels, in_channels, kernel_size=1))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, c, h, w = x.shape
        n = h * w

        q = self.query(x).view(batch, -1, n).permute(0, 2, 1)  # (B, N, C')
        k = self.key(x).view(batch, -1, n)                     # (B, C', N)
        energy = torch.bmm(q, k) * (q.size(-1) ** -0.5)
        attention = F.softmax(energy, dim=-1)

        v = self.value(x).view(batch, -1, n)                   # (B, C, N)
        out = torch.bmm(v, attention.permute(0, 2, 1)).view(batch, c, h, w)
        return self.gamma * out + x


class ConditionalBatchNorm2d(nn.Module):
    """
    Class-conditional BatchNorm2d (Dumoulin et al. / BigGAN style):
    predicts per-channel scale (gamma) and shift (beta) from the month
    embedding so seasonality modulates features at every spatial resolution.
    """

    def __init__(self, num_features: int, cond_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gain = nn.Linear(cond_dim, num_features)
        self.bias = nn.Linear(cond_dim, num_features)
        nn.init.normal_(self.gain.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gain.bias)
        nn.init.normal_(self.bias.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.bias.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.bn(x)
        gamma = (1.0 + self.gain(cond)).unsqueeze(-1).unsqueeze(-1)
        beta = self.bias(cond).unsqueeze(-1).unsqueeze(-1)
        return out * gamma + beta
