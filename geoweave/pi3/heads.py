"""Per-view decoders for local point maps and camera-to-world transformations."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Block


class TransformerDecoder(nn.Module):
    def __init__(self, out_dim: int, rope: nn.Module):
        super().__init__()
        self.projects = nn.Linear(2048, 1024)
        self.blocks = nn.ModuleList(Block(rope=rope) for _ in range(5))
        self.linear_out = nn.Linear(1024, out_dim)

    def forward(self, hidden: Tensor, pos: Tensor) -> Tensor:
        hidden = self.projects(hidden)
        for block in self.blocks:
            hidden = block(hidden, pos)
        return self.linear_out(hidden)


class LinearPts3d(nn.Module):
    """Project each patch into a 14 × 14 grid of point predictions."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1024, 3 * 14 * 14)

    def forward(self, tokens: Tensor, patch_h: int, patch_w: int) -> Tensor:
        features = self.proj(tokens).transpose(1, 2)
        features = features.reshape(tokens.shape[0], -1, patch_h, patch_w)
        return F.pixel_shuffle(features, 14).permute(0, 2, 3, 1)


# Adapted from https://github.com/nianticlabs/marepo/blob/9a45e2bb07e5bb8cb997620088d352b439b13e0e/transformer/transformer.py#L172
class ResConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.res_conv1 = nn.Linear(512, 512)
        self.res_conv2 = nn.Linear(512, 512)
        self.res_conv3 = nn.Linear(512, 512)

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.res_conv1(x))
        y = F.relu(self.res_conv2(y))
        return x + F.relu(self.res_conv3(y))


class CameraHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.res_conv = nn.ModuleList(ResConvBlock() for _ in range(2))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU()
        )
        self.fc_t = nn.Linear(512, 3)
        self.fc_rot = nn.Linear(512, 9)

    @staticmethod
    def _rotation(matrix: Tensor) -> Tensor:
        """Project the normalized 9D prediction onto SO(3), correcting reflections."""
        matrix = F.normalize(matrix.reshape(-1, 3, 3), p=2, dim=-1)
        u, _, v = torch.svd(matrix.transpose(-1, -2))
        ut = u.transpose(-1, -2)
        det = torch.det(v @ ut).view(-1, 1, 1)
        return torch.cat((v[:, :, :-1], v[:, :, -1:] * det), dim=2) @ ut

    def forward(self, features: Tensor, patch_h: int, patch_w: int) -> Tensor:
        batch = features.shape[0]
        for block in self.res_conv:
            features = block(features)
        grid = features.transpose(1, 2).reshape(batch, 512, patch_h, patch_w).contiguous()
        pooled = self.more_mlps(self.avgpool(grid).flatten(1))
        poses = pooled.new_zeros((batch, 4, 4))
        poses[:, :3, 3] = self.fc_t(pooled)
        poses[:, :3, :3] = self._rotation(self.fc_rot(pooled))
        poses[:, 3, 3] = 1
        return poses
