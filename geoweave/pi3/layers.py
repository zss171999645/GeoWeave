# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0 (see LICENSE-DINOv2).
# Adapted from DINOv2 and Pi3 for GeoWeave inference.
# https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
# https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py

"""Transformer layers shared by the image encoder and reconstruction decoders."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from geoweave.attention import DSAAttention


class LayerScale(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1024,), value))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 4096)
        self.fc2 = nn.Linear(4096, 1024)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _normalize(x: Tensor, layer: nn.LayerNorm) -> Tensor:
    """Bound the size of the float32 layer norm intermediate for global attention."""
    if x.size(-2) <= 2048:
        return layer(x).to(x.dtype)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    for start in range(0, x.size(-2), 2048):
        out[..., start : start + 2048, :] = layer(x[..., start : start + 2048, :])
    return out


class Attention(nn.Module):
    def __init__(self, rope: nn.Module | None, qk_norm: bool):
        super().__init__()
        self.qkv = nn.Linear(1024, 3072)
        self.proj = nn.Linear(1024, 1024)
        self.q_norm = nn.LayerNorm(64) if qk_norm else None
        self.k_norm = nn.LayerNorm(64) if qk_norm else None
        self.rope = rope

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, 16, 64).transpose(1, 3)
        q, k, v = qkv.unbind(dim=2)
        if self.q_norm is not None:
            q = _normalize(q, self.q_norm)
            k = _normalize(k, self.k_norm)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        # Match Pi3's SDPA dispatch for the reference and mixed-precision paths.
        backends = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]
        if q.dtype == torch.bfloat16 and q.is_cuda:
            backends = [SDPBackend.FLASH_ATTENTION]
        with sdpa_kernel(backends):
            y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(batch, length, dim))


class Block(nn.Module):
    def __init__(
        self,
        *,
        rope: nn.Module | None = None,
        qk_norm: bool = False,
        scale: float | None = None,
        indexer_cfg: dict | None = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(1024, eps=1e-6)
        if indexer_cfg is None:
            self.attn = Attention(rope, qk_norm)
        else:
            self.attn = DSAAttention(
                1024, num_heads=16, qk_norm=qk_norm, rope=rope, indexer_cfg=indexer_cfg
            )
        self.ls1 = nn.Identity() if scale is None else LayerScale(scale)
        self.norm2 = nn.LayerNorm(1024, eps=1e-6)
        self.mlp = Mlp()
        self.ls2 = nn.Identity() if scale is None else LayerScale(scale)

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos=pos))
        return x + self.ls2(self.mlp(self.norm2(x)))
