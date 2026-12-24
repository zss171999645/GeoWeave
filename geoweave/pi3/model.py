"""GeoWeave-Pi3 reconstruction from a batch of RGB image sequences."""

import torch
from torch import Tensor, nn

from .encoder import DinoVisionTransformer
from .heads import CameraHead, LinearPts3d, TransformerDecoder
from .layers import Block
from .rope import RoPE2D


class Pi3(nn.Module):
    def __init__(self, indexer_cfg: dict):
        super().__init__()
        self.encoder = DinoVisionTransformer()
        rope = RoPE2D()
        self.decoder = nn.ModuleList()
        for layer in range(18):
            # Each pair alternates one per-view block with one global block.
            cfg = indexer_cfg if layer in indexer_cfg["indexer_layers"] else None
            self.decoder.append(Block(rope=rope, qk_norm=True, scale=0.01))
            self.decoder.append(Block(rope=rope, qk_norm=True, scale=0.01, indexer_cfg=cfg))
        self.register_token = nn.Parameter(torch.zeros(1, 1, 5, 1024))
        self.point_decoder = TransformerDecoder(1024, rope)
        self.point_head = LinearPts3d()
        self.camera_decoder = TransformerDecoder(512, rope)
        self.camera_head = CameraHead()
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _decode(
        self, patches: Tensor, views: int, patch_h: int, patch_w: int
    ) -> tuple[Tensor, Tensor]:
        count = patches.shape[0]
        batch = count // views
        registers = self.register_token[0].expand(count, -1, -1)
        x = torch.cat((registers, patches), dim=1)
        length = x.shape[1]

        # Zero is reserved for the five special tokens. All views share a grid.
        rows = torch.arange(patch_h, device=x.device)
        cols = torch.arange(patch_w, device=x.device)
        grid = torch.cartesian_prod(rows, cols) + 1
        pos = torch.cat((grid.new_zeros((5, 2)), grid), dim=0).expand(count, -1, -1)
        global_pos = pos.reshape(batch, views * length, 2)

        # The heads take the concatenation of the final local and global features.
        for i in range(0, len(self.decoder), 2):
            local = self.decoder[i](x, pos)
            fused = self.decoder[i + 1](local.reshape(batch, views * length, -1), global_pos)
            x = fused.reshape(count, length, -1)
        return torch.cat((local, x), dim=-1), pos

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        """Accept [batch, views, 3, height, width] RGB values in [0, 1]."""
        batch, views, channels, height, width = images.shape
        if channels != 3 or height % 14 or width % 14:
            raise ValueError("Expected RGB images with height and width divisible by 14")
        patch_h, patch_w = height // 14, width // 14
        images = (images - self.image_mean) / self.image_std
        patches = self.encoder(images.flatten(0, 1))
        hidden, pos = self._decode(patches, views, patch_h, patch_w)

        # No cross-view operations remain, so run the heads four views at a time.
        point_maps, poses = [], []
        for features, coords in zip(hidden.split(4), pos.split(4)):
            point_features = self.point_decoder(features, coords)
            camera_features = self.camera_decoder(features, coords)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                point_maps.append(self.point_head(point_features[:, 5:].float(), patch_h, patch_w))
                poses.append(self.camera_head(camera_features[:, 5:].float(), patch_h, patch_w))

        with torch.amp.autocast(device_type="cuda", enabled=False):
            raw = torch.cat(point_maps).reshape(batch, views, height, width, 3)
            xy, log_depth = raw.split((2, 1), dim=-1)
            depth = log_depth.exp()
            local_points = torch.cat((xy * depth, depth), dim=-1)
            camera_poses = torch.cat(poses).reshape(batch, views, 4, 4)
            homogeneous = torch.cat((local_points, torch.ones_like(depth)), dim=-1)
            points = torch.einsum("bnij,bnhwj->bnhwi", camera_poses, homogeneous)[..., :3]

        return {"points": points, "local_points": local_points, "camera_poses": camera_poses}
