"""
generator.py

Conditional Residual Self-Attention Generator shared by both WGAN-GP and
standard GAN architectures. Uses Upsample + Conv2d residual blocks with
ConditionalBatchNorm2d at every scale to eliminate checkerboard artifacts and
inject month seasonality throughout the spatial hierarchy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.attention import ConditionalBatchNorm2d, SelfAttention2d


class GenResBlock(nn.Module):
    """Residual upsampling block with Conditional BatchNorm."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, use_residual: bool = True):
        super().__init__()
        self.use_residual = use_residual
        self.cbn1 = ConditionalBatchNorm2d(in_channels, cond_dim)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.cbn2 = ConditionalBatchNorm2d(out_channels, cond_dim)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cbn1(x, cond), inplace=True)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.conv1(h)
        h = F.relu(self.cbn2(h, cond), inplace=True)
        h = self.conv2(h)

        if not self.use_residual:
            return h
        x_up = F.interpolate(x, scale_factor=2, mode="nearest")
        return h + self.skip(x_up)


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        base_channels: int = 64,
        num_channels: int = 2,
        num_classes: int = 12,
        embed_dim: int = 32,
        use_attention: bool = True,
        use_residual: bool = True,
        spatial_size: int = 64,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.use_attention = use_attention
        self.spatial_size = spatial_size

        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        cond_dim = latent_dim + embed_dim

        self.init_linear = nn.Linear(cond_dim, base_channels * 8 * 4 * 4)
        self.init_channels = base_channels * 8

        # 4x4 -> 8x8 -> 16x16 -> [SelfAttention] -> 32x32 -> 64x64
        self.up1 = GenResBlock(base_channels * 8, base_channels * 4, cond_dim, use_residual=use_residual)
        self.up2 = GenResBlock(base_channels * 4, base_channels * 2, cond_dim, use_residual=use_residual)
        self.attn = SelfAttention2d(base_channels * 2) if use_attention else nn.Identity()
        self.up3 = GenResBlock(base_channels * 2, base_channels, cond_dim, use_residual=use_residual)
        self.up4 = GenResBlock(base_channels, base_channels, cond_dim, use_residual=use_residual)

        self.final_bn = nn.BatchNorm2d(base_channels)
        self.final_conv = nn.Conv2d(base_channels, num_channels, 3, padding=1)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        label_emb = self.label_embedding(labels)
        cond = torch.cat([z, label_emb], dim=1)

        h = self.init_linear(cond).view(z.size(0), self.init_channels, 4, 4)
        h = self.up1(h, cond)
        h = self.up2(h, cond)
        h = self.attn(h)
        h = self.up3(h, cond)
        h = self.up4(h, cond)

        h = F.relu(self.final_bn(h), inplace=True)
        out = torch.tanh(self.final_conv(h))
        if out.shape[-1] != self.spatial_size or out.shape[-2] != self.spatial_size:
            out = F.interpolate(out, size=(self.spatial_size, self.spatial_size), mode="bilinear", align_corners=False)
        return out
