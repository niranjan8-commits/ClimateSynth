"""
discriminator.py

Conditional Standard GAN Discriminator (supporting Hinge-GAN and BCE DCGAN)
with spectral normalization, residual downsampling, SAGAN self-attention, and
projection conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from src.models.attention import SelfAttention2d
from src.models.critic import AdversaryResBlock


class Discriminator(nn.Module):
    """Conditional GAN Discriminator outputting logits + optional penultimate features."""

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
        emb = F.normalize(self.label_embed(labels), dim=1)
        logit = self.linear(pooled).squeeze(-1) + torch.sum(emb * pooled, dim=1)

        if return_features:
            return logit, features
        return logit
