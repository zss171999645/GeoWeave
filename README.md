# GeoWeave

**Learning Reliable Cross-View Dependencies for Feed-Forward 3D Reconstruction**

Reconstruct a scene from a directory of RGB images with GeoWeave-Pi3 or
GeoWeave-VGGT. Both models select up to 1,024 source tokens per query.

## Setup

Use Python 3.10 or 3.11. From the repository root, create a virtual environment
and install PyTorch for your device. For example, on Linux with CUDA 12.1 run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU inference, install a CPU build of PyTorch and the same requirements.
The CUDA backend uses Triton from the Linux PyTorch installation.

## Run inference

Provide the full GeoWeave checkpoint for the selected model, including the
indexer weights. This repository does not include model weights.
The loader accepts PyTorch state dictionaries and `.safetensors` files and
checks all parameter names and shapes. Only use checkpoints you trust.

```bash
python infer.py --model pi3 --checkpoint weights/geoweave_pi3.pth \
  --images images --output outputs/pi3

python infer.py --model vggt --checkpoint weights/geoweave_vggt.pth \
  --images images --output outputs/vggt
```

Add `--device cpu` for CPU inference or `--backend torch` to use PyTorch
without Triton on a GPU. See `python infer.py --help` for all options.

Images are read in natural filename order, so `frame2.jpg` precedes
`frame10.jpg`. Pi3 resizes all views to the first image's aspect ratio.
VGGT resizes each view and center-crops tall images. The default width is
518 pixels. Use `--image-size` for another multiple of 14 or `--max-images`
to limit the number of views.

## Outputs

Choose an empty output directory for each scene. Coordinates and scale are
relative to the reconstructed scene.

| File | Contents |
| --- | --- |
| `predictions.npz` | Input images and model predictions, including point maps and camera parameters |
| `points.ply` | Colored world points sampled every four pixels by default. Use `--point-stride 1` for all points |
| `metadata.json` | Input order, model settings, output shapes, and forward-pass time |

Pi3 returns `points`, `local_points`, and camera-to-world `camera_poses`.
VGGT returns `world_points`, `depth`, their confidence maps, `pose_enc`,
world-to-camera `extrinsics`, and pixel-space `intrinsics`.

## Acknowledgments

GeoWeave builds on [Pi3](geoweave/pi3/LICENSE), [VGGT](geoweave/vggt/LICENSE),
[DINOv2](LICENSE-DINOv2), and [EasyVolcap](license). The corresponding
licenses and source notices apply to their respective components.
