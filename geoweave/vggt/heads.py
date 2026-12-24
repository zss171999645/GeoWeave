# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms in geoweave/vggt/LICENSE.
#
# Adapted from VGGT, DiT, Depth Anything V2, and MoGe.
# https://github.com/facebookresearch/DiT
# https://github.com/DepthAnything/Depth-Anything-V2
# https://github.com/microsoft/MoGe

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import Block, Mlp


class CameraHead(nn.Module):
    """Refine translation, XYZW rotation, and the vertical and horizontal fields of view."""

    def __init__(self):
        super().__init__()
        dim = 2048
        self.trunk = nn.Sequential(*(Block(dim) for _ in range(4)))
        self.token_norm = nn.LayerNorm(dim)
        self.trunk_norm = nn.LayerNorm(dim)
        self.empty_pose_tokens = nn.Parameter(torch.zeros(1, 1, 9))
        self.embed_pose = nn.Linear(9, dim)
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.pose_branch = Mlp(dim, dim // 2, 9)

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.token_norm(tokens)
        pose = self.empty_pose_tokens.expand(*tokens.shape[:2], -1)
        normed = self.adaln_norm(tokens)
        for i in range(4):
            shift, scale, gate = self.poseLN_modulation(self.embed_pose(pose)).chunk(3, dim=-1)
            features = self.trunk(gate * (normed * (1 + scale) + shift) + tokens)
            delta = self.pose_branch(self.trunk_norm(features))
            pose = delta if i == 0 else pose + delta
        return torch.cat((pose[..., :7], F.relu(pose[..., 7:])), dim=-1)


def _upsample(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Keep large bilinear interpolations within the CUDA indexing limit."""
    count = size[0] * size[1] * x.shape[0] * x.shape[1]
    limit = 1_610_612_736
    if count <= limit:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=True)
    parts = [
        F.interpolate(chunk, size=size, mode="bilinear", align_corners=True)
        for chunk in x.chunk(count // limit + 1)
    ]
    return torch.cat(parts).contiguous()


class ResidualConvUnit(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv2 = nn.Conv2d(256, 256, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        # The residual uses the activated input, as in VGGT's in-place ReLU.
        x = F.relu_(x)
        return self.conv2(F.relu_(self.conv1(x))) + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, has_residual: bool = True):
        super().__init__()
        self.out_conv = nn.Conv2d(256, 256, 1)
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit()
        self.resConfUnit2 = ResidualConvUnit()

    def forward(self, x: Tensor, residual: Tensor | None = None, size=None) -> Tensor:
        if residual is not None:
            x = x + self.resConfUnit1(residual)
        x = self.resConfUnit2(x)
        if size is None:
            size = (x.shape[-2] * 2, x.shape[-1] * 2)
        return self.out_conv(_upsample(x, size))


class MultiScaleFusion(nn.Module):
    """Fuse the four transformer feature maps from coarse to fine."""

    def __init__(self, channels: tuple[int, ...], output_dim: int):
        super().__init__()
        for i, dim in enumerate(channels, start=1):
            setattr(self, f"layer{i}_rn", nn.Conv2d(dim, 256, 3, padding=1, bias=False))
        self.refinenet1 = FeatureFusionBlock()
        self.refinenet2 = FeatureFusionBlock()
        self.refinenet3 = FeatureFusionBlock()
        self.refinenet4 = FeatureFusionBlock(has_residual=False)
        self.output_conv1 = nn.Conv2d(256, 128, 3, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, output_dim, 1),
        )

    def forward(self, features: list[Tensor], size: tuple[int, int]) -> Tensor:
        level1 = self.layer1_rn(features[0])
        level2 = self.layer2_rn(features[1])
        level3 = self.layer3_rn(features[2])
        level4 = self.layer4_rn(features[3])
        x = self.refinenet4(level4, size=level3.shape[-2:])
        x = self.refinenet3(x, level3, size=level2.shape[-2:])
        x = self.refinenet2(x, level2, size=level1.shape[-2:])
        x = self.refinenet1(x, level1)
        x = _upsample(self.output_conv1(x), size)
        return self.output_conv2(_add_position_embedding(x, size))


def _add_position_embedding(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Add separable sinusoidal features for normalized image coordinates."""
    height, width = x.shape[-2:]
    aspect = size[1] / size[0]
    diagonal = (aspect**2 + 1.0) ** 0.5
    count = x.shape[1] // 4
    omega = torch.arange(count, device=x.device, dtype=torch.double) / count
    omega = 1.0 / 100.0**omega
    for axis, (length, span) in enumerate(((width, aspect / diagonal), (height, 1.0 / diagonal))):
        bound = span * (length - 1) / length
        pos = torch.linspace(-bound, bound, length, device=x.device, dtype=x.dtype)
        phase = omega[:, None] * pos.double()[None, :]
        values = torch.cat((phase.sin(), phase.cos()), dim=0).to(x.dtype)
        start = axis * 2 * count
        x[:, start : start + 2 * count].add_(values.unsqueeze(1 + axis), alpha=0.1)
    return x


class DPTHead(nn.Module):
    """Decode depth or 3D points together with per-pixel confidence."""

    def __init__(self, output_dim: int):
        super().__init__()
        channels = (256, 512, 1024, 1024)
        self.norm = nn.LayerNorm(2048)
        self.projects = nn.ModuleList(nn.Conv2d(2048, dim, 1) for dim in channels)
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(256, 256, kernel_size=4, stride=4),
                nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(1024, 1024, kernel_size=3, stride=2, padding=1),
            ]
        )
        self.scratch = MultiScaleFusion(channels, output_dim)
        self.is_depth = output_dim == 2

    def _decode(self, tokens: list[Tensor], size: tuple[int, int]) -> tuple[Tensor, Tensor]:
        batch, views = tokens[0].shape[:2]
        height, width = size
        features = []
        for layer, project, resize in zip(tokens, self.projects, self.resize_layers):
            # Skip the camera token and four registers at the start of each view.
            x = self.norm(layer[:, :, 5:].reshape(batch * views, -1, 2048))
            x = x.transpose(1, 2).reshape(batch * views, 2048, height // 14, width // 14)
            features.append(resize(_add_position_embedding(project(x), size)))
        output = self.scratch(features, size).permute(0, 2, 3, 1)
        raw = output[..., :-1]
        prediction = raw.exp() if self.is_depth else raw.sign() * raw.abs().expm1()
        confidence = 1 + output[..., -1].exp()
        return (
            prediction.view(batch, views, height, width, -1),
            confidence.view(batch, views, height, width),
        )

    def forward(self, tokens: list[Tensor], size: tuple[int, int]) -> tuple[Tensor, Tensor]:
        views = tokens[0].shape[1]
        if views <= 8:
            return self._decode(tokens, size)
        chunks = [
            self._decode([layer[:, start : start + 8] for layer in tokens], size)
            for start in range(0, views, 8)
        ]
        predictions, confidences = zip(*chunks)
        return torch.cat(predictions, dim=1), torch.cat(confidences, dim=1)
