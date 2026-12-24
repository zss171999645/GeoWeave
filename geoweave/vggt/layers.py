# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (see LICENSE-DINOv2).
#
# Adapted from DINOv2, timm, and VGGT.
# https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
# https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
# https://github.com/naver-ai/rope-vit

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geoweave.attention import DSAAttention


class RotaryPositionEmbedding2D(nn.Module):
    """Rotate the two halves of each head by patch row and column."""

    def __init__(self):
        super().__init__()
        self.frequency_cache = {}

    def _frequencies(self, dim, length, device, dtype):
        key = (dim, length, device, dtype)
        if key not in self.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inverse_freq = 1.0 / (100.0**exponents)
            steps = torch.arange(length, device=device, dtype=inverse_freq.dtype)
            angles = torch.einsum("i,j->ij", steps, inverse_freq).to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            self.frequency_cache[key] = (angles.cos().to(dtype), angles.sin().to(dtype))
        return self.frequency_cache[key]

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        dim = tokens.shape[-1] // 2
        length = int(positions.max()) + 1
        cos, sin = self._frequencies(dim, length, tokens.device, tokens.dtype)
        parts = []
        for axis, features in enumerate(tokens.chunk(2, dim=-1)):
            indices = positions[..., axis]
            left, right = features.chunk(2, dim=-1)
            rotated = torch.cat((-right, left), dim=-1)
            parts.append(
                features * F.embedding(indices, cos)[:, None]
                + rotated * F.embedding(indices, sin)[:, None]
            )
        return torch.cat(parts, dim=-1)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim: int, value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), value))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qk_norm: bool, rope):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.rope = rope

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, length, dim))


class Block(nn.Module):
    """Transformer block shared by the image encoder, aggregator, and camera head."""

    def __init__(
        self,
        dim: int = 1024,
        *,
        rope: RotaryPositionEmbedding2D | None = None,
        indexer_cfg: dict | None = None,
        norm_eps: float = 1e-5,
        init_values: float = 0.01,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        if indexer_cfg is None:
            self.attn = Attention(dim, num_heads=16, qk_norm=rope is not None, rope=rope)
        else:
            self.attn = DSAAttention(
                dim, num_heads=16, qk_norm=True, rope=rope, indexer_cfg=indexer_cfg
            )
        self.ls1 = LayerScale(dim, init_values)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = Mlp(dim, 4 * dim, dim)
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos=pos))
        return x + self.ls2(self.mlp(self.norm2(x)))
