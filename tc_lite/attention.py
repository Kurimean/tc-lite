"""Compiled block-sparse decode attention with zero-copy Virtual RoPE."""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn.functional as F

from tc_lite.cache import TCLiteCache, LayerWorkingSet
from tc_lite.config import TCLiteConfig
from tc_lite.rope import apply_virtual_rope_to_query, compute_block_virtual_deltas


def select_working_set_blocks(
    q: torch.Tensor,
    cache: TCLiteCache,
    layer_idx: int,
    cfg: TCLiteConfig,
) -> torch.Tensor:
    """Select sorted block indices [B, H_kv, K_sel] for the current decode step.

    Uses GQA-shared block selection (all query heads in a KV group vote together)
    so the gathered KV tensor is genuinely smaller in HBM bandwidth.
    """
    summary = cache.summaries[layer_idx]
    assert summary is not None
    bsz, h_kv, n_blk, dim = summary.mean_k.shape
    device = q.device

    # Always protect sink blocks and recent blocks
    n_sink = min(cfg.sink_blocks, n_blk)
    n_recent = min(cfg.recent_blocks, max(0, n_blk - n_sink))
    middle_start = n_sink
    middle_end = n_blk - n_recent
    n_middle = max(0, middle_end - middle_start)

    if n_middle == 0:
        return (
            torch.arange(n_blk, device=device, dtype=torch.long)
            .view(1, 1, n_blk)
            .expand(bsz, h_kv, n_blk)
            .contiguous()
        )

    # Compute middle budget
    k_mid = max(cfg.min_middle_blocks, int(math.ceil(n_middle * cfg.budget_ratio)))
    if cfg.max_middle_blocks is not None:
        k_mid = min(k_mid, cfg.max_middle_blocks)
    k_mid = min(k_mid, n_middle)

    if k_mid >= n_middle:
        return (
            torch.arange(n_blk, device=device, dtype=torch.long)
            .view(1, 1, n_blk)
            .expand(bsz, h_kv, n_blk)
            .contiguous()
        )

    # q: [B, H_q, 1, D] -> group into [B, H_kv, G, D]
    h_q = q.shape[1]
    g = h_q // h_kv
    q_grp = q.squeeze(2).view(bsz, h_kv, g, dim)

    mid_mean = summary.mean_k[:, :, middle_start:middle_end, :]  # [B, H_kv, n_mid, D]
    scale = 1.0 / math.sqrt(dim)

    # Mean-key score averaged across GQA group heads: [B, H_kv, n_mid]
    mean_scores = torch.einsum("bhgd,bhnd->bhgn", q_grp, mid_mean).amax(dim=2) * scale

    if cfg.score_mode == "mean":
        scores = mean_scores
    else:
        mid_min = summary.min_k[:, :, middle_start:middle_end, :]
        mid_max = summary.max_k[:, :, middle_start:middle_end, :]
        # Quest-style upper bound: sum_d max(q_d * min_d, q_d * max_d)
        # Compute via group mean query for O(B * H_kv * n_mid * D) speed
        q_bar = q_grp.mean(dim=2, keepdim=True)  # [B, H_kv, 1, D]
        prod_min = q_bar * mid_min
        prod_max = q_bar * mid_max
        quest_scores = torch.maximum(prod_min, prod_max).sum(dim=-1) * scale

        if cfg.score_mode == "quest":
            scores = quest_scores
        else:
            w = cfg.hybrid_quest_weight
            scores = (1.0 - w) * mean_scores + w * quest_scores

    # Top-K middle blocks per (B, H_kv)
    top_rel = torch.topk(scores, k=k_mid, dim=-1, largest=True, sorted=False).indices
    top_mid = top_rel + middle_start  # [B, H_kv, k_mid]

    parts = []
    if n_sink > 0:
        sink_ids = (
            torch.arange(0, n_sink, device=device, dtype=torch.long)
            .view(1, 1, n_sink)
            .expand(bsz, h_kv, n_sink)
        )
        parts.append(sink_ids)
    parts.append(top_mid)
    if n_recent > 0:
        rec_ids = (
            torch.arange(middle_end, n_blk, device=device, dtype=torch.long)
            .view(1, 1, n_recent)
            .expand(bsz, h_kv, n_recent)
        )
        parts.append(rec_ids)

    selected = torch.cat(parts, dim=-1)
    selected, _ = torch.sort(selected, dim=-1)
    return selected


def get_or_refresh_working_set(
    q: torch.Tensor,
    cache: TCLiteCache,
    layer_idx: int,
    cfg: TCLiteConfig,
) -> torch.Tensor:
    """Return cached working-set block IDs, refreshing every `refresh_interval` steps."""
    summary = cache.summaries[layer_idx]
    assert summary is not None
    n_blk = summary.mean_k.shape[2]
    plan = cache.plans[layer_idx]

    need_refresh = (
        plan is None
        or (cache.decode_step - plan.created_at_step) >= cfg.refresh_interval
        or n_blk > plan.total_blocks_at_plan + 1
    )
    if need_refresh:
        sel = select_working_set_blocks(q, cache, layer_idx, cfg)
        cache.plans[layer_idx] = LayerWorkingSet(
            selected_block_ids=sel,
            total_blocks_at_plan=n_blk,
            created_at_step=cache.decode_step,
        )
        cache.plan_refreshes += 1
        return sel

    # If one new tail block appeared since last plan, ensure the new tail block is included
    sel = plan.selected_block_ids
    if n_blk > plan.total_blocks_at_plan:
        new_tail = torch.full(
            (sel.shape[0], sel.shape[1], 1),
            n_blk - 1,
            device=sel.device,
            dtype=torch.long,
        )
        sel = torch.cat((sel, new_tail), dim=-1)
        cache.plans[layer_idx] = LayerWorkingSet(
            selected_block_ids=sel,
            total_blocks_at_plan=n_blk,
            created_at_step=plan.created_at_step,
        )
    return sel


def compiled_decode_attention(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    cache: TCLiteCache,
    layer_idx: int,
    cfg: TCLiteConfig,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Execute single-token decode attention with block-sparse gather + optional Virtual RoPE.

    Args:
        q: [B, H_q, 1, D]
        k_full: [B, H_kv, T, D]
        v_full: [B, H_kv, T, D]
        cache: TCLiteCache instance
        layer_idx: Current transformer layer index
        cfg: TCLiteConfig
        inv_freq: [D // 2] RoPE inverse frequencies
        attention_scaling: RoPE scaling factor

    Returns:
        attn_out: [B, H_q, 1, D] in q.dtype
    """
    bsz, h_q, q_len, dim = q.shape
    _, h_kv, seq_len, _ = k_full.shape
    assert q_len == 1, "compiled_decode_attention expects single-token decode (q_len == 1)"

    g = h_q // h_kv
    sparse_start = cfg.resolved_sparse_start_layer(cache.num_layers)
    rope_start = cfg.resolved_rope_start_layer(cache.num_layers)

    # Dense path if forced (fallback), sequence too short, or early dense layer
    if (
        cache.force_dense
        or cfg.mode == "dense"
        or seq_len < cfg.min_seq_len_to_compile
        or layer_idx < sparse_start
    ):
        cache.kv_read_tokens_total += seq_len
        cache.kv_possible_tokens_total += seq_len
        k_rep = k_full.repeat_interleave(g, dim=1) if g > 1 else k_full
        v_rep = v_full.repeat_interleave(g, dim=1) if g > 1 else v_full
        return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)

    # 1. Get amortized Working Set block IDs: [B, H_kv, K_sel]
    selected_blocks = get_or_refresh_working_set(q, cache, layer_idx, cfg)
    k_sel = selected_blocks.shape[-1]
    blk = cfg.block_size
    n_blk = (seq_len + blk - 1) // blk

    # Track real KV read ratio
    approx_sel_tokens = min(seq_len, k_sel * blk)
    cache.kv_read_tokens_total += approx_sel_tokens
    cache.kv_possible_tokens_total += seq_len

    # 2. Gather ONLY the selected blocks' token indices: [B, H_kv, K_sel, blk]
    offsets = torch.arange(blk, device=q.device, dtype=torch.long).view(1, 1, 1, blk)
    tok_ids = selected_blocks.unsqueeze(-1) * blk + offsets  # [B, H_kv, K_sel, blk]
    valid_mask = tok_ids < seq_len
    tok_ids_clamped = tok_ids.clamp(max=seq_len - 1)

    flat_ids = tok_ids_clamped.view(bsz, h_kv, k_sel * blk, 1).expand(-1, -1, -1, dim)
    k_gathered = torch.gather(k_full, dim=2, index=flat_ids).view(bsz, h_kv, k_sel, blk, dim)
    v_gathered = torch.gather(v_full, dim=2, index=flat_ids).view(bsz, h_kv, k_sel, blk, dim)

    # 3. Compute attention logits (with or without zero-copy Virtual RoPE)
    q_grp = q.squeeze(2).view(bsz, h_kv, g, dim)  # [B, H_kv, G, D]
    scale = 1.0 / math.sqrt(dim)

    use_virtual_rope = (
        layer_idx >= rope_start
        and cfg.virtual_rope_alpha > 0.0
        and k_sel < n_blk
    )

    if use_virtual_rope:
        # deltas: [B, H_kv, K_sel]
        deltas = compute_block_virtual_deltas(
            selected_block_ids=selected_blocks,
            total_blocks=n_blk,
            block_size=blk,
            alpha=cfg.virtual_rope_alpha,
        )
        # Rotate ONLY query q once per selected block -> [B, H_kv, G, K_sel, D]
        q_rot = apply_virtual_rope_to_query(
            q=q_grp,
            deltas=deltas,
            inv_freq=inv_freq,
            attention_scaling=attention_scaling,
        )
        # Dot product per block: [B, H_kv, G, K_sel, blk]
        attn_logits = torch.einsum("bhgkd,bhkbd->bhgkb", q_rot, k_gathered) * scale
    else:
        attn_logits = torch.einsum("bhgd,bhkbd->bhgkb", q_grp, k_gathered) * scale

    # Mask out padded positions in the final partial block
    if not bool(valid_mask.all()):
        attn_logits = attn_logits.masked_fill(~valid_mask.unsqueeze(2), float("-inf"))

    # Softmax in float32 for numerical stability
    attn_probs = F.softmax(attn_logits.view(bsz, h_kv, g, k_sel * blk), dim=-1, dtype=torch.float32)
    attn_probs = attn_probs.to(dtype=v_gathered.dtype)

    v_flat = v_gathered.view(bsz, h_kv, k_sel * blk, dim)
    out = torch.einsum("bhgl,bhld->bhgd", attn_probs, v_flat)
    return out.reshape(bsz, h_q, 1, dim)
