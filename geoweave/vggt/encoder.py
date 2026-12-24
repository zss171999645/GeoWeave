# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE-DINOv2).
#
# Adapted from DINOv2 ViT-L/14 with registers.
# https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
# https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/patch_embed.py

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import Block


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 1024, kernel_size=14, stride=14)

    def forward(self, images: Tensor) -> Tensor:
        return self.proj(images).flatten(2).transpose(1, 2)


class VisionTransformerTokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, 1024))
        self.register_tokens = nn.Parameter(torch.zeros(1, 4, 1024))
        # The full DINOv2 checkpoint includes this token even for unmasked inputs.
        self.mask_token = nn.Parameter(torch.zeros(1, 1024))


class DinoVisionTransformer(nn.Module):
    """Extract normalized patch tokens at the input image resolution."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.special_tokens = VisionTransformerTokens()
        self.blocks = nn.ModuleList(Block(norm_eps=1e-6, init_values=1.0) for _ in range(24))
        self.norm = nn.LayerNorm(1024, eps=1e-6)

    def _position_encoding(self, height: int, width: int, dtype: torch.dtype) -> Tensor:
        positions = self.special_tokens.pos_embed
        if (height, width) == (518, 518):
            return positions
        positions = positions.float()
        grid = positions[:, 1:].reshape(1, 37, 37, 1024).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(height // 14, width // 14), mode="bicubic", antialias=True)
        return torch.cat((positions[:, :1], grid.flatten(2).transpose(1, 2)), dim=1).to(dtype)

    def forward(self, images: Tensor) -> Tensor:
        batch, _, height, width = images.shape
        cls = self.special_tokens.cls_token.expand(batch, -1, -1)
        registers = self.special_tokens.register_tokens.expand(batch, -1, -1)
        x = torch.cat((cls, self.patch_embed(images)), dim=1)
        x = x + self._position_encoding(height, width, x.dtype)
        x = torch.cat((x[:, :1], registers, x[:, 1:]), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 5:]
