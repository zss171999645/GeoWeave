# Copyright (C) 2022-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for the fixed 2D rotary embedding used by GeoWeave-Pi3.

import torch
from torch import Tensor, nn


class RoPE2D(nn.Module):
    """Rotate the two halves of each attention head along the patch grid axes."""

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        # Use the input coordinates directly to avoid synchronizing the GPU
        # to read the maximum position at each layer.
        dim = tokens.size(-1) // 2
        exponent = torch.arange(0, dim, 2, device=tokens.device).float() / dim
        inv_freq = 1.0 / (100.0**exponent)
        angles = (positions.unsqueeze(-1).float() * inv_freq).to(tokens.dtype)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        xy = tokens.unflatten(-1, (2, dim))
        first, second = xy.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return (xy * angles.cos() + rotated * angles.sin()).flatten(-2)
