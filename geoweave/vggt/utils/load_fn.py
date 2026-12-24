# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms in geoweave/vggt/LICENSE.

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_and_preprocess_images(image_path_list, mode="crop", target_size=518):
    """Resize to the target width, center-crop tall views, and pad mixed heights."""
    if not image_path_list:
        raise ValueError("At least one image is required")
    if mode != "crop" or target_size <= 0 or target_size % 14:
        raise ValueError("VGGT requires crop mode and a positive target size divisible by 14")

    images = []
    for path in image_path_list:
        with Image.open(path) as source:
            if source.mode == "RGBA":
                background = Image.new("RGBA", source.size, (255, 255, 255, 255))
                source = Image.alpha_composite(background, source)
            height = max(14, round(source.height * (target_size / source.width) / 14) * 14)
            rgb = source.convert("RGB").resize((target_size, height), Image.Resampling.BICUBIC)
            image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous().float() / 255
            top = max(0, (height - target_size) // 2)
            images.append(image[:, top : top + target_size])

    max_height = max(image.shape[1] for image in images)
    for i, image in enumerate(images):
        pad = max_height - image.shape[1]
        if pad:
            images[i] = F.pad(image, (0, 0, pad // 2, pad - pad // 2), value=1.0)
    return torch.stack(images)
