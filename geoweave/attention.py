"""Shared GeoWeave token selection and sparse attention for Pi3 and VGGT."""

import torch
from torch import Tensor, nn


class LightningIndexer(nn.Module):
    """Select a common set of source tokens for the attention heads of each query."""

    def __init__(self, dim, n_heads, head_dim, qk_norm, rope):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.rope = rope
        self.q_proj = nn.Linear(dim, n_heads * head_dim)
        self.k_proj = nn.Linear(dim, n_heads * head_dim)
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.w_proj = nn.Linear(dim, n_heads)

    def forward(self, x, pos, topk, backend):
        shape = (*x.shape[:2], self.n_heads, self.head_dim)
        q = self.q_proj(x).view(shape)
        k = self.k_norm(self.k_proj(x).view(shape))
        w = self.w_proj(x)
        if self.rope is not None and pos is not None:
            q = self.rope(q.transpose(1, 2), pos).transpose(1, 2)
            k = self.rope(k.transpose(1, 2), pos).transpose(1, 2)

        topk = min(topk, k.shape[1])
        if backend == "cuda":
            from .kernels import sparse_topk

            return sparse_topk(q.half(), k.half(), w.half(), topk, self.scale)

        # Chunk the queries so the full N-by-N score matrix is never materialized.
        k = k.float()
        gates = w.float().transpose(1, 2).unsqueeze(1)
        indices = []
        for query in q.float().split(512, dim=1):
            dots = torch.einsum("bthd,bshd->bths", query, k) * self.scale
            scores = (dots.relu_() * gates).sum(dim=2, dtype=torch.float32)
            indices.append(scores.topk(topk, dim=-1, sorted=False).indices)
        return torch.cat(indices, dim=1)


def _gather(tensor: Tensor, indices: Tensor) -> Tensor:
    """Gather [batch, heads, queries, topk, channels] from shared token indices."""
    batch, heads, _, channels = tensor.shape
    flat = indices.flatten(1)[:, None, :, None].expand(-1, heads, -1, channels)
    selected = tensor.gather(2, flat)
    return selected.view(batch, heads, *indices.shape[1:], channels)


def _torch_attention(q, k, v, indices, scale):
    # Each 1024-token neighborhood spans all heads. Gather keys and values
    # separately in small batches of queries to bound peak memory.
    output = []
    for query, selection in zip(q.split(32, dim=2), indices.split(32, dim=1)):
        keys = _gather(k, selection)
        scores = torch.matmul(query.unsqueeze(-2), keys.transpose(-1, -2)) * scale
        del keys
        values = _gather(v, selection)
        output.append(torch.matmul(scores.softmax(dim=-1), values).squeeze(-2))
        del values
    return torch.cat(output, dim=2).transpose(1, 2)


class DSAAttention(nn.Module):
    """Multi-head attention on the neighborhoods predicted by the indexer."""

    def __init__(self, dim, num_heads, qk_norm, rope, indexer_cfg):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.rope = rope
        self.topk = indexer_cfg["topk"]
        self.backend = indexer_cfg["backend"]
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.indexer = LightningIndexer(
            dim, indexer_cfg["n_heads"], indexer_cfg["head_dim"], qk_norm, rope
        )

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)

        indices = self.indexer(x, pos, self.topk, self.backend)
        if self.backend == "cuda":
            from .kernels import sparse_attention

            output = sparse_attention(
                q.half().transpose(1, 2),
                k.half().transpose(1, 2),
                v.half().transpose(1, 2),
                indices,
            )
        else:
            output = _torch_attention(q.float(), k.float(), v.float(), indices, self.scale)
        return self.proj(output.to(q.dtype).reshape(batch, length, dim))
