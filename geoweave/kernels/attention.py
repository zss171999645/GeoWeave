"""Sparse attention adapted from Phil Tillet's Triton FlashAttention tutorial.

https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_attention(
    Q,
    K,
    V,
    indices,
    output,
    scale,
    length,
    topk,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per query and head, with the same selected keys for all heads.
    query = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch = batch_head // HEADS
    head = batch_head % HEADS
    batch_start = batch.to(tl.int64) * length
    row = batch_start + query
    channels = head * DIM + tl.arange(0, DIM)
    q_offset = row * (HEADS * DIM) + channels
    q = tl.load(Q + q_offset).to(tl.float32)
    offsets = tl.arange(0, BLOCK)

    # Keep the running maximum and log normalizer in fp32 across key blocks.
    maximum = tl.full([1], -float("inf"), tl.float32)
    logsumexp = tl.full([1], -float("inf"), tl.float32)
    accum = tl.zeros([DIM], dtype=tl.float32)
    for start in range(0, topk, BLOCK):
        positions = start + offsets
        keys = tl.load(indices + row * topk + positions, mask=positions < topk, other=-1)
        valid = (keys >= 0) & (keys < length)
        key_rows = batch_start + tl.where(valid, keys, 0)
        kv_offset = key_rows[:, None] * (HEADS * DIM) + channels[None, :]
        k = tl.load(K + kv_offset, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + kv_offset, mask=valid[:, None], other=0.0).to(tl.float32)

        dots = tl.sum(k * q[None, :], axis=1)
        dots = tl.where(valid, dots, float("-inf"))
        new_max = tl.maximum(tl.max(dots, 0) * scale, maximum)
        weights = tl.exp(dots * scale - new_max)
        accum = accum * tl.exp(maximum - new_max) + tl.sum(weights[:, None] * v, axis=0)
        logsumexp = new_max + tl.log(tl.exp(logsumexp - new_max) + tl.sum(weights, 0))
        maximum = new_max

    tl.store(output + q_offset, accum * tl.exp(maximum - logsumexp))


def sparse_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Attend to selected keys without materializing the gathered K/V tensors."""
    if q.ndim != 4 or not q.shape == k.shape == v.shape or q.shape[-1] != 64:
        raise ValueError("Expected q, k, v with matching shapes [B, N, H, 64]")
    if not q.is_cuda or not q.device == k.device == v.device == indices.device:
        raise ValueError("Attention inputs must be on the same CUDA device")
    if not q.dtype == k.dtype == v.dtype or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Expected q, k, v with matching float16 or bfloat16 dtype")
    batch, length, heads, dim = q.shape
    if indices.ndim != 3 or indices.shape[:2] != (batch, length) or indices.dtype != torch.int32:
        raise ValueError("Expected int32 indices [B, N, K]")
    if not 0 < indices.shape[-1] <= length:
        raise ValueError("The number of selected keys must be in [1, N]")

    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    with torch.cuda.device(q.device):
        _sparse_attention[(length, batch * heads)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            indices.contiguous(),
            output,
            dim**-0.5,
            length,
            indices.shape[-1],
            HEADS=heads,
            DIM=dim,
            BLOCK=128,
            num_warps=4,
            num_stages=1,
        )
    return output
