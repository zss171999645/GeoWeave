# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms in geoweave/vggt/LICENSE.

import torch
from torch import Tensor, nn

from .encoder import DinoVisionTransformer
from .heads import CameraHead, DPTHead
from .layers import Block, RotaryPositionEmbedding2D


class SpecialTokens(nn.Module):
    """Separate camera and register tokens for the reference and remaining views."""

    def __init__(self):
        super().__init__()
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, 1024))
        self.register_token = nn.Parameter(torch.zeros(1, 2, 4, 1024))

    def forward(self, batch: int, views: int) -> Tensor:
        tokens = torch.cat((self.camera_token, self.register_token), dim=2)
        reference = tokens[:, :1].expand(batch, 1, -1, -1)
        others = tokens[:, 1:].expand(batch, views - 1, -1, -1)
        return torch.cat((reference, others), dim=1).flatten(0, 1)


class Aggregator(nn.Module):
    """Alternate within-frame and global attention over the same patch grid."""

    def __init__(self, indexer_cfg: dict):
        super().__init__()
        self.patch_embed = DinoVisionTransformer()
        self.rope = RotaryPositionEmbedding2D()
        self.frame_blocks = nn.ModuleList(Block(rope=self.rope) for _ in range(24))
        sparse_layers = set(indexer_cfg["indexer_layers"])
        self.global_blocks = nn.ModuleList(
            Block(rope=self.rope, indexer_cfg=indexer_cfg if i in sparse_layers else None)
            for i in range(24)
        )
        self.special_tokens = SpecialTokens()
        for name, values in (
            ("_resnet_mean", [0.485, 0.456, 0.406]),
            ("_resnet_std", [0.229, 0.224, 0.225]),
        ):
            self.register_buffer(name, torch.tensor(values).view(1, 1, 3, 1, 1), persistent=False)

    def forward(self, images: Tensor) -> list[Tensor]:
        batch, views, channels, height, width = images.shape
        if channels != 3 or height % 14 or width % 14:
            raise ValueError("Expected RGB images with height and width divisible by 14")
        images = ((images - self._resnet_mean) / self._resnet_std).flatten(0, 1)
        patches = torch.cat([self.patch_embed(chunk) for chunk in images.split(8)])
        special = self.special_tokens(batch, views)
        tokens = torch.cat((special, patches), dim=1)
        _, length, dim = tokens.shape

        # Special tokens occupy position zero along both axes.
        rows = torch.arange(height // 14, device=images.device)
        cols = torch.arange(width // 14, device=images.device)
        grid = torch.cartesian_prod(rows, cols) + 1
        positions = torch.cat((grid.new_zeros((special.shape[1], 2)), grid))
        frame_pos = positions.expand(batch * views, -1, -1)
        global_pos = frame_pos.reshape(batch, views * length, 2)

        features = []
        for i, (frame_block, global_block) in enumerate(zip(self.frame_blocks, self.global_blocks)):
            frame = frame_block(tokens.reshape(batch * views, length, dim), pos=frame_pos)
            tokens = global_block(frame.reshape(batch, views * length, dim), pos=global_pos)
            if i in (4, 11, 17, 23):
                paired = torch.cat((frame.view_as(tokens), tokens), dim=-1)
                features.append(paired.view(batch, views, length, 2 * dim))
        return features


class VGGT(nn.Module):
    """Predict camera parameters, depth, and world points from RGB views."""

    def __init__(self, indexer_cfg: dict):
        super().__init__()
        self.aggregator = Aggregator(indexer_cfg)
        self.camera_head = CameraHead()
        self.point_head = DPTHead(output_dim=4)
        self.depth_head = DPTHead(output_dim=2)

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        if images.ndim == 4:
            images = images.unsqueeze(0)
        features = self.aggregator(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose = self.camera_head(features[-1][:, :, 0])
            depth, depth_conf = self.depth_head(features, images.shape[-2:])
            points, point_conf = self.point_head(features, images.shape[-2:])
        return {
            "pose_enc": pose,
            "depth": depth,
            "depth_conf": depth_conf,
            "world_points": points,
            "world_points_conf": point_conf,
            "images": images,
        }
