"""Compiled block-sparse decode attention with epoch-cached sub-KV and fused SDPA.

Performance architecture:
  - Canonical KV (k_full, v_full) is NEVER modified (preserves lossless fallback).
  - Once every `refresh_interval` decode steps, we select the GQA-shared Working Set
    blocks, gather them ONCE into a compact contiguous `(k_sub, v_sub)` buffer, and
    (on late layers) apply Virtual RoPE compaction `+delta_b` ONCE to `k_sub`.
  - On all intermediate decode steps, we simply append the 1 new token to `(k_sub, v_sub)`
    and run a single fused `F.scaled_dot_product_attention` kernel — zero per-token
    `torch.gather` and zero `einsum` overhead!
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from tc_lite.cache import TCLiteCache, LayerWorkingSet
from tc_lite.config import TCLiteConfig
from tc_lite.rope import (
    compute_block_virtual_deltas,
    compute_rope_cos_sin,
    rotate_half,
)


def select_working_set_blocks(
    q: torch.Tensor,
    cache: TCLiteCache,
    layer_idx: int,
    cfg: TCLiteConfig,
) -> torch.Tensor:
    """Select sorted block indices [B, H_kv, K_sel] for the current decode epoch."""
    summary = cache.summaries[layer_idx]
    assert summary is not None
    bsz, h_kv, n_blk, dim = summary.mean_k.shape
    device = q.device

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

    h_q = q.shape[1]
    g = h_q // h_kv
    q_grp = q.squeeze(2).view(bsz, h_kv, g, dim)

    mid_mean = summary.mean_k[:, :, middle_start:middle_end, :]
    scale = 1.0 / math.sqrt(dim)

    mean_scores = torch.einsum("bhgd,bhnd->bhgn", q_grp, mid_mean).amax(dim=2) * scale

    if cfg.score_mode == "mean":
        scores = mean_scores
    else:
        mid_min = summary.min_k[:, :, middle_start:middle_end, :]
        mid_max = summary.max_k[:, :, middle_start:middle_end, :]
        q_bar = q_grp.mean(dim=2, keepdim=True)
        quest_scores = torch.maximum(q_bar * mid_min, q_bar * mid_max).sum(dim=-1) * scale
        if cfg.score_mode == "quest":
            scores = quest_scores
        else:
            w = cfg.hybrid_quest_weight
            scores = (1.0 - w) * mean_scores + w * quest_scores

    top_rel = torch.topk(scores, k=k_mid, dim=-1, largest=True, sorted=False).indices
    top_mid = top_rel + middle_start

    parts = []
    if n_sink > 0:
        parts.append(
            torch.arange(0, n_sink, device=device, dtype=torch.long)
            .view(1, 1, n_sink)
            .expand(bsz, h_kv, n_sink)
        )
    parts.append(top_mid)
    if n_recent > 0:
        parts.append(
            torch.arange(middle_end, n_blk, device=device, dtype=torch.long)
            .view(1, 1, n_recent)
            .expand(bsz, h_kv, n_recent)
        )

    selected = torch.cat(parts, dim=-1)
    selected, _ = torch.sort(selected, dim=-1)
    return selected


def _build_epoch_sub_kv(
    selected_blocks: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    block_size: int,
    use_virtual_rope: bool,
    alpha: float,
    inv_freq: torch.Tensor,
    attention_scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Gather selected blocks ONCE per epoch and optionally apply Virtual RoPE to k_sub.

    Returns contiguous (k_sub, v_sub) of shape [B, H_kv, L_sub, D] with NO duplicate
    padding tokens, ready for direct fused SDPA.
    """
    bsz, h_kv, seq_len, dim = k_full.shape
    k_sel = selected_blocks.shape[-1]
    n_blk = (seq_len + block_size - 1) // block_size
    last_blk_id = n_blk - 1
    rem = seq_len - last_blk_id * block_size  # 1..block_size

    # Because recent_blocks >= 1, the last selected block is always last_blk_id.
    # Full blocks are selected_blocks[..., :-1]; tail block has `rem` valid tokens.
    has_prefix = k_sel > 1
    k_parts = []
    v_parts = []

    if use_virtual_rope and k_sel < n_blk:
        deltas = compute_block_virtual_deltas(
            selected_block_ids=selected_blocks,
            total_blocks=n_blk,
            block_size=block_size,
            alpha=alpha,
        )
    else:
        deltas = None

    if has_prefix:
        prefix_blocks = selected_blocks[:, :, :-1]  # [B, H_kv, K_sel-1]
        k_pre = prefix_blocks.shape[-1]
        offsets = torch.arange(block_size, device=k_full.device, dtype=torch.long).view(
            1, 1, 1, block_size
        )
        tok_ids = (prefix_blocks.unsqueeze(-1) * block_size + offsets).reshape(
            bsz, h_kv, k_pre * block_size, 1
        ).expand(-1, -1, -1, dim)

        k_gathered = torch.gather(k_full, dim=2, index=tok_ids)
        v_gathered = torch.gather(v_full, dim=2, index=tok_ids)

        if deltas is not None:
            # Apply R(+delta_b) ONCE to the compact gathered copy (Canonical k_full untouched)
            cos, sin = compute_rope_cos_sin(
                deltas[:, :, :-1], inv_freq, attention_scaling=attention_scaling
            )
            # [B, H_kv, K_pre, 1, D]
            cos = cos.unsqueeze(3)
            sin = sin.unsqueeze(3)
            k_blk_view = k_gathered.view(bsz, h_kv, k_pre, block_size, dim).float()
            k_rot = (k_blk_view * cos + rotate_half(k_blk_view) * sin).to(dtype=k_full.dtype)
            k_gathered = k_rot.reshape(bsz, h_kv, k_pre * block_size, dim)

        k_parts.append(k_gathered)
        v_parts.append(v_gathered)

    # Tail block (always has delta == 0, no rotation needed)
    tail_start = last_blk_id * block_size
    k_parts.append(k_full[:, :, tail_start:seq_len, :])
    v_parts.append(v_full[:, :, tail_start:seq_len, :])

    k_sub = torch.cat(k_parts, dim=2).contiguous()
    v_sub = torch.cat(v_parts, dim=2).contiguous()
    return k_sub, v_sub, int(k_sub.shape[2])


def get_or_update_working_set(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    cache: TCLiteCache,
    layer_idx: int,
    cfg: TCLiteConfig,
    use_virtual_rope: bool,
    inv_freq: torch.Tensor,
    attention_scaling: float,
) -> LayerWorkingSet:
    """Return epoch-cached contiguous (k_sub, v_sub), refreshing every `refresh_interval` steps."""
    seq_len = k_full.shape[2]
    n_blk = (seq_len + cfg.block_size - 1) // cfg.block_size
    plan = cache.plans[layer_idx]

    need_refresh = (
        plan is None
        or (cache.decode_step - plan.created_at_step) >= cfg.refresh_interval
        or seq_len < plan.synced_seq_len
    )

    if need_refresh:
        sel = select_working_set_blocks(q, cache, layer_idx, cfg)
        k_sub, v_sub, valid_len = _build_epoch_sub_kv(
            selected_blocks=sel,
            k_full=k_full,
            v_full=v_full,
            block_size=cfg.block_size,
            use_virtual_rope=use_virtual_rope,
            alpha=cfg.virtual_rope_alpha,
            inv_freq=inv_freq,
            attention_scaling=attention_scaling,
        )
        plan = LayerWorkingSet(
            selected_block_ids=sel,
            k_sub=k_sub,
            v_sub=v_sub,
            valid_len=valid_len,
            total_blocks_at_plan=n_blk,
            created_at_step=cache.decode_step,
            synced_seq_len=seq_len,
        )
        cache.plans[layer_idx] = plan
        cache.plan_refreshes += 1
        return plan

    # Fast incremental path: append only newly generated token(s) since last step
    if seq_len > plan.synced_seq_len:
        new_k = k_full[:, :, plan.synced_seq_len:seq_len, :]
        new_v = v_full[:, :, plan.synced_seq_len:seq_len, :]
        plan.k_sub = torch.cat((plan.k_sub, new_k), dim=2)
        plan.v_sub = torch.cat((plan.v_sub, new_v), dim=2)
        plan.valid_len = int(plan.k_sub.shape[2])
        plan.synced_seq_len = seq_len

    return plan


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
    """Execute single-token decode attention via fused SDPA over epoch-cached sub-KV."""
    _, h_q, q_len, _ = q.shape
    _, h_kv, seq_len, _ = k_full.shape
    assert q_len == 1, "compiled_decode_attention expects single-token decode (q_len == 1)"

    g = h_q // h_kv
    sparse_start = cfg.resolved_sparse_start_layer(cache.num_layers)
    rope_start = cfg.resolved_rope_start_layer(cache.num_layers)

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

    use_virtual_rope = layer_idx >= rope_start and cfg.virtual_rope_alpha > 0.0
    plan = get_or_update_working_set(
        q=q,
        k_full=k_full,
        v_full=v_full,
        cache=cache,
        layer_idx=layer_idx,
        cfg=cfg,
        use_virtual_rope=use_virtual_rope,
        inv_freq=inv_freq,
        attention_scaling=attention_scaling,
    )

    cache.kv_read_tokens_total += plan.valid_len
    cache.kv_possible_tokens_total += seq_len

    k_rep = plan.k_sub.repeat_interleave(g, dim=1) if g > 1 else plan.k_sub
    v_rep = plan.v_sub.repeat_interleave(g, dim=1) if g > 1 else plan.v_sub
    return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
