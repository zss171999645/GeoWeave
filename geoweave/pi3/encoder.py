# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0 (see LICENSE-DINOv2).
# Adapted from DINOv2 for GeoWeave-Pi3 inference.
# https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 1024, kernel_size=14, stride=14)

    def forward(self, images: Tensor) -> Tensor:
        return self.proj(images).flatten(2).transpose(1, 2)


class DinoVisionTransformer(nn.Module):
    """DINOv2 ViT-L/14 with four registers and a 37 × 37 reference grid."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, 1024))
        self.register_tokens = nn.Parameter(torch.zeros(1, 4, 1024))
        self.blocks = nn.ModuleList(Block(scale=1.0) for _ in range(24))
        self.norm = nn.LayerNorm(1024, eps=1e-6)

    def _position_embedding(self, height: int, width: int, dtype: torch.dtype) -> Tensor:
        if (height, width) == (37, 37):
            return self.pos_embed
        positions = self.pos_embed.float()
        grid = positions[:, 1:].reshape(1, 37, 37, 1024).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(height, width), mode="bicubic", antialias=True)
        patches = grid.permute(0, 2, 3, 1).reshape(1, -1, 1024)
        return torch.cat((positions[:, :1], patches), dim=1).to(dtype)

    def forward(self, images: Tensor) -> Tensor:
        batch, _, height, width = images.shape
        x = self.patch_embed(images)
        x = torch.cat((self.cls_token.expand(batch, -1, -1), x), dim=1)
        x = x + self._position_embedding(height // 14, width // 14, x.dtype)
        registers = self.register_tokens.expand(batch, -1, -1)
        x = torch.cat((x[:, :1], registers, x[:, 1:]), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 5:]
