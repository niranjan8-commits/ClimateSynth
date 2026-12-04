"""
critic.py

Conditional WGAN-GP Critic with residual downsampling blocks, spectral
normalization, SAGAN self-attention at 16x16, and projection conditioning
(Miyato & Koyama, 2018).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from src.models.attention import SelfAttention2d


class AdversaryResBlock(nn.Module):
    """Residual downsampling block (shared pattern for Critic & Discriminator)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: bool = True,
        first_block: bool = False,
        use_residual: bool = True,
    ):
        super().__init__()
        self.downsample = downsample
        self.first_block = first_block
        self.use_residual = use_residual

        self.conv1 = spectral_norm(nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = (
            spectral_norm(nn.Conv2d(in_channels, out_channels, 1))
            if (in_channels != out_channels or downsample)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x if self.first_block else F.leaky_relu(x, 0.2, inplace=False)
        h = self.conv1(h)
        h = F.leaky_relu(h, 0.2, inplace=False)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, 2)

        if not self.use_residual:
            return h

        s = x
        if self.first_block:
            if self.downsample:
                s = F.avg_pool2d(s, 2)
            s = self.skip(s)
        else:
            s = self.skip(s)
            if self.downsample:
                s = F.avg_pool2d(s, 2)
        return h + s


class Critic(nn.Module):
    """WGAN-GP Critic returning unbounded Wasserstein score + optional features."""

    def __init__(
        self,
        base_channels: int = 64,
        num_channels: int = 2,
        num_classes: int = 12,
        spatial_size: int = 64,
        use_attention: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.spatial_size = spatial_size
        feat_dim = base_channels * 8

        # 64x64 -> 32x32 -> 16x16 -> [Attn] -> 8x8 -> 4x4
        self.block1 = AdversaryResBlock(num_channels, base_channels, downsample=True, first_block=True, use_residual=use_residual)
        self.block2 = AdversaryResBlock(base_channels, base_channels * 2, downsample=True, use_residual=use_residual)
        self.attn = SelfAttention2d(base_channels * 2) if use_attention else nn.Identity()
        self.block3 = AdversaryResBlock(base_channels * 2, base_channels * 4, downsample=True, use_residual=use_residual)
        self.block4 = AdversaryResBlock(base_channels * 4, feat_dim, downsample=True, use_residual=use_residual)

        self.linear = spectral_norm(nn.Linear(feat_dim, 1))
        self.label_embed = nn.Embedding(num_classes, feat_dim)

    def forward(self, x: torch.Tensor, labels: torch.Tensor, return_features: bool = False):
        h = self.block1(x)
        h = self.block2(h)
        h = self.attn(h)
        h = self.block3(h)
        features = F.leaky_relu(self.block4(h), 0.2, inplace=False)

        pooled = features.mean(dim=[2, 3])
        out = self.linear(pooled).squeeze(-1)
        emb = F.normalize(self.label_embed(labels), dim=1)
        proj = torch.sum(emb * pooled, dim=1)
        score = out + proj

        if return_features:
            return score, features
        return score
