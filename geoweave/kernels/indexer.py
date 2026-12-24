"""Blockwise top-k selection for the GeoWeave indexer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_indices(previous, positions, output, start, topk, BLOCK: tl.constexpr):
    # A position addresses either the previous winners or the current key block.
    row = tl.program_id(0).to(tl.int64) * topk
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < topk
    pos = tl.load(positions + row + offsets, mask=valid, other=0).to(tl.int32)
    old = pos < topk
    index = tl.load(previous + row + pos, mask=valid & old, other=0)
    index = tl.where(old, index, start + pos - topk)
    tl.store(output + row + offsets, index, mask=valid)


def sparse_topk(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, topk: int, scale: float
) -> torch.Tensor:
    """Return int32 key indices [B, N, K] shared by all attention heads."""
    if q.ndim != 4 or q.shape != k.shape or w.shape != k.shape[:-1]:
        raise ValueError("Expected q, k [B, N, H, D] and key weights [B, N, H]")
    if not q.is_cuda or not q.device == k.device == w.device:
        raise ValueError("Indexer inputs must be on the same CUDA device")
    if not q.dtype == k.dtype == w.dtype:
        raise ValueError("Indexer inputs must have the same dtype")
    batch, length, _, _ = q.shape
    topk = min(topk, length)
    if topk < 1:
        raise ValueError("At least one key is required")

    q, k, w = q.contiguous(), k.contiguous(), w.contiguous()
    block = min(256, topk)
    shape = (batch, length, topk)
    scores = q.new_full(shape, -torch.inf)
    candidates = q.new_empty((batch, length, 2 * topk))
    positions = torch.empty(shape, device=q.device, dtype=torch.long)
    indices = torch.zeros(shape, device=q.device, dtype=torch.int32)
    next_indices = torch.empty_like(indices)
    grid = (batch * length, triton.cdiv(topk, 256))

    with torch.cuda.device(q.device):
        for start in range(0, length, block):
            end = min(start + block, length)
            dots = torch.einsum("bthd,bshd->bths", q, k[:, start:end]) * scale
            weights = w[:, start:end].transpose(1, 2).unsqueeze(1)
            # Bound memory by keeping just the previous top-k and one new block.
            window = candidates[:, :, : topk + end - start]
            window[:, :, :topk] = scores
            window[:, :, topk:] = (torch.relu(dots) * weights).sum(dim=2)
            torch.topk(window, topk, dim=-1, sorted=False, out=(scores, positions))
            _merge_indices[grid](
                indices,
                positions,
                next_indices,
                start,
                topk,
                BLOCK=256,
                num_warps=4,
                num_stages=1,
            )
            indices, next_indices = next_indices, indices
    return indices
