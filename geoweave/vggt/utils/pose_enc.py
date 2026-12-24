# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms in geoweave/vggt/LICENSE.
#
# Quaternion conversion adapted from https://github.com/facebookresearch/pytorch3d

import torch


def _quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert scalar-last XYZW quaternions to rotation matrices."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    values = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        dim=-1,
    )
    return values.reshape(quaternions.shape[:-1] + (3, 3))


def pose_encoding_to_extri_intri(pose_encoding: torch.Tensor, image_size_hw):
    """Convert VGGT poses into world-to-camera matrices and pixel intrinsics."""
    translation = pose_encoding[..., :3]
    rotation = _quat_to_mat(pose_encoding[..., 3:7])
    extrinsics = torch.cat((rotation, translation[..., None]), dim=-1)

    height, width = image_size_hw
    intrinsics = torch.zeros(pose_encoding.shape[:2] + (3, 3), device=pose_encoding.device)
    intrinsics[..., 0, 0] = (width / 2.0) / torch.tan(pose_encoding[..., 8] / 2.0)
    intrinsics[..., 1, 1] = (height / 2.0) / torch.tan(pose_encoding[..., 7] / 2.0)
    intrinsics[..., 0, 2] = width / 2
    intrinsics[..., 1, 2] = height / 2
    intrinsics[..., 2, 2] = 1.0
    return extrinsics, intrinsics
