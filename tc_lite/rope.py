"""Zero-copy orthogonal Virtual RoPE utilities for TC-Lite.

Key mathematical identity for standard fixed-frequency orthogonal RoPE:
    q^T R(delta) k  ==  (R(-delta) q)^T k

This allows us to shift the effective relative distance between the current query
and any selected history block WITHOUT modifying or copying cached keys.
"""

from __future__ import annotations

from typing import Tuple
import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard HuggingFace half-split rotation: [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def get_inv_freq(
    head_dim: int,
    rope_theta: float = 10000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute standard RoPE inverse frequencies of shape [head_dim // 2]."""
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** (idx / head_dim))
    return inv_freq.to(dtype=dtype)


def compute_rope_cos_sin(
    deltas: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (cos, sin) tables for arbitrary real/integer position deltas.

    Args:
        deltas: Tensor of shape [...], e.g. [B, H_kv, K_blocks].
        inv_freq: Tensor of shape [head_dim // 2].
        attention_scaling: Optional RoPE scaling factor (default 1.0).

    Returns:
        cos, sin: Tensors of shape [..., head_dim] in float32.
    """
    freqs = deltas.to(torch.float32).unsqueeze(-1) * inv_freq.to(
        device=deltas.device, dtype=torch.float32
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * attention_scaling
    sin = emb.sin() * attention_scaling
    return cos, sin


def apply_virtual_rope_to_query(
    q: torch.Tensor,
    deltas: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Rotate query q by -deltas for each selected block.

    Because q^T R(+delta) k == (R(-delta) q)^T k, shifting a cached block's
    effective position forward by +delta (making it closer to the query by delta)
    is mathematically identical to rotating q by -delta.

    Args:
        q: Query tensor of shape [B, H_kv, G, D] (single decode token).
        deltas: Positive compaction shifts of shape [B, H_kv, K_blk].
        inv_freq: Shape [D // 2].
        attention_scaling: Optional RoPE scaling factor.

    Returns:
        q_rot: Tensor of shape [B, H_kv, G, K_blk, D] in q.dtype.
    """
    cos, sin = compute_rope_cos_sin(-deltas, inv_freq, attention_scaling=attention_scaling)
    # cos, sin: [B, H_kv, K_blk, D] -> [B, H_kv, 1, K_blk, D]
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    q_fp32 = q.to(torch.float32).unsqueeze(3)  # [B, H_kv, G, 1, D]
    q_rot = q_fp32 * cos + rotate_half(q_fp32) * sin
    return q_rot.to(dtype=q.dtype)


def compute_block_virtual_deltas(
    selected_block_ids: torch.Tensor,
    total_blocks: int,
    block_size: int,
    alpha: float,
) -> torch.Tensor:
    """Compute virtual RoPE shift delta_b = alpha * G_b(S) for each selected block.

    For a sorted selection of block indices s_0 < s_1 < ... < s_{K-1} < total_blocks,
    the number of omitted blocks strictly between selected block s_j and the latest
    block (total_blocks - 1) is:
        omitted_blocks(j) = (total_blocks - 1 - s_j) - (K - 1 - j)

    Therefore the omitted token gap is:
        G_b(S) = omitted_blocks(j) * block_size
        delta_b = alpha * G_b(S)

    Note: The newest (tail) block always has omitted_blocks = 0 -> delta = 0.

    Args:
        selected_block_ids: Sorted integer tensor of shape [B, H_kv, K].
        total_blocks: Total number of physical blocks currently in cache.
        block_size: Tokens per block.
        alpha: Compaction fraction in [0.0, 1.0].

    Returns:
        deltas: Float32 tensor of shape [B, H_kv, K], >= 0.
    """
    if alpha <= 0.0:
        return torch.zeros_like(selected_block_ids, dtype=torch.float32)

    k_sel = selected_block_ids.shape[-1]
    rank = torch.arange(k_sel, device=selected_block_ids.device, dtype=torch.long)
    # Physical blocks after s_j minus selected blocks after s_j
    phys_after = (total_blocks - 1) - selected_block_ids
    sel_after = (k_sel - 1) - rank
    omitted_blocks = (phys_after - sel_after).clamp(min=0)
    return omitted_blocks.to(torch.float32) * float(block_size) * float(alpha)
