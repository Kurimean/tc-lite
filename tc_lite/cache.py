"""Canonical KV Cache with incremental Block Metadata and amortized Working-Set plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch

from tc_lite.config import TCLiteConfig


@dataclass
class BlockSummary:
    """Per-layer block summary tensors for O(N_blocks) coarse routing."""

    mean_k: torch.Tensor  # [B, H_kv, N_blk, D]
    min_k: torch.Tensor   # [B, H_kv, N_blk, D]
    max_k: torch.Tensor   # [B, H_kv, N_blk, D]
    counts: torch.Tensor  # [N_blk] int32 token count in each block


@dataclass
class LayerWorkingSet:
    """Cached contiguous sub-KV working set reused across `refresh_interval` decode steps.

    Building (k_sub, v_sub) once per epoch (with optional Virtual RoPE applied to the
    small gathered copy while keeping Canonical KV untouched) lets every decode step
    run a single fused `F.scaled_dot_product_attention` kernel with zero gather overhead.
    """

    selected_block_ids: torch.Tensor  # [B, H_kv, K_sel] sorted ascending
    k_sub: torch.Tensor               # [B, H_kv, L_sub, D] contiguous (optionally RoPE-compacted)
    v_sub: torch.Tensor               # [B, H_kv, L_sub, D] contiguous
    valid_len: int                    # number of valid tokens currently in k_sub/v_sub
    total_blocks_at_plan: int
    created_at_step: int
    synced_seq_len: int               # canonical seq_len already reflected in k_sub/v_sub


class TCLiteCache:
    """Canonical KV cache + incremental block summaries + rollback support.

    Design invariants:
      1. Canonical K/V tensors are NEVER mutated or pruned in place.
      2. Block summaries update incrementally in O(1) per decode token.
      3. Supports exact 1-token rollback (`truncate_to`) so speculative fast-path
         fallback can re-evaluate a token cleanly without duplicating KV entries.
    """

    def __init__(self, num_layers: int, cfg: TCLiteConfig):
        self.num_layers = num_layers
        self.cfg = cfg
        self.block_size = cfg.block_size

        # Canonical KV per layer: [B, H_kv, T, D]
        self.key_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.value_cache: List[Optional[torch.Tensor]] = [None] * num_layers

        # Incremental block metadata per layer
        self.summaries: List[Optional[BlockSummary]] = [None] * num_layers

        # Amortized working-set plans per layer
        self.plans: List[Optional[LayerWorkingSet]] = [None] * num_layers

        # Runtime mode flag controlled by TCLiteEngine during fallback
        self.force_dense: bool = False
        self.decode_step: int = 0

        # Telemetry accumulators (reset per generation)
        self.kv_read_tokens_total: int = 0
        self.kv_possible_tokens_total: int = 0
        self.plan_refreshes: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        k = self.key_cache[layer_idx]
        return 0 if k is None else int(k.shape[2])

    def reset_telemetry(self) -> None:
        self.kv_read_tokens_total = 0
        self.kv_possible_tokens_total = 0
        self.plan_refreshes = 0

    def invalidate_plans(self) -> None:
        for i in range(self.num_layers):
            self.plans[i] = None

    def _build_full_summary(self, k: torch.Tensor) -> BlockSummary:
        """Build block summaries for a full prefill key tensor [B, H_kv, T, D]."""
        bsz, h_kv, seq_len, dim = k.shape
        blk = self.block_size
        n_full = seq_len // blk
        rem = seq_len % blk
        n_blk = n_full + (1 if rem > 0 else 0)

        mean_list = []
        min_list = []
        max_list = []
        counts = []

        if n_full > 0:
            k_full = k[:, :, : n_full * blk, :].view(bsz, h_kv, n_full, blk, dim)
            mean_list.append(k_full.mean(dim=3))
            min_list.append(k_full.amin(dim=3))
            max_list.append(k_full.amax(dim=3))
            counts.extend([blk] * n_full)

        if rem > 0:
            k_rem = k[:, :, n_full * blk :, :]
            mean_list.append(k_rem.mean(dim=2, keepdim=True))
            min_list.append(k_rem.amin(dim=2, keepdim=True))
            max_list.append(k_rem.amax(dim=2, keepdim=True))
            counts.append(rem)

        return BlockSummary(
            mean_k=torch.cat(mean_list, dim=2),
            min_k=torch.cat(min_list, dim=2),
            max_k=torch.cat(max_list, dim=2),
            counts=torch.tensor(counts, device=k.device, dtype=torch.int32),
        )

    def _append_summary_token(self, layer_idx: int, new_k: torch.Tensor) -> None:
        """O(1) incremental update of block metadata for 1 appended token [B, H_kv, 1, D]."""
        summary = self.summaries[layer_idx]
        if summary is None:
            self.summaries[layer_idx] = self._build_full_summary(self.key_cache[layer_idx])
            return

        last_count = int(summary.counts[-1].item())
        if last_count < self.block_size:
            # Update tail block in place
            old_c = float(last_count)
            new_c = old_c + 1.0
            summary.mean_k[:, :, -1:, :] = (
                summary.mean_k[:, :, -1:, :] * old_c + new_k
            ) / new_c
            summary.min_k[:, :, -1:, :] = torch.minimum(summary.min_k[:, :, -1:, :], new_k)
            summary.max_k[:, :, -1:, :] = torch.maximum(summary.max_k[:, :, -1:, :], new_k)
            summary.counts[-1] = last_count + 1
        else:
            # Start a new tail block
            summary.mean_k = torch.cat((summary.mean_k, new_k), dim=2)
            summary.min_k = torch.cat((summary.min_k, new_k), dim=2)
            summary.max_k = torch.cat((summary.max_k, new_k), dim=2)
            one = torch.tensor([1], device=summary.counts.device, dtype=torch.int32)
            summary.counts = torch.cat((summary.counts, one), dim=0)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
        **extra_kwargs: object,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V states [B, H_kv, T_new, D] to canonical cache and update summaries."""
        del cache_kwargs, extra_kwargs
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
            self.summaries[layer_idx] = self._build_full_summary(key_states)
        else:
            self.key_cache[layer_idx] = torch.cat(
                (self.key_cache[layer_idx], key_states), dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                (self.value_cache[layer_idx], value_states), dim=2
            )
            if key_states.shape[2] == 1:
                self._append_summary_token(layer_idx, key_states)
            else:
                self.summaries[layer_idx] = self._build_full_summary(
                    self.key_cache[layer_idx]
                )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        del new_seq_length
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def __len__(self) -> int:
        return self.num_layers

    def __getitem__(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def truncate_to(self, target_seq_len: int) -> None:
        """Roll back canonical KV cache to `target_seq_len` (used on exact fallback)."""
        for i in range(self.num_layers):
            if self.key_cache[i] is not None and self.key_cache[i].shape[2] > target_seq_len:
                self.key_cache[i] = self.key_cache[i][:, :, :target_seq_len, :]
                self.value_cache[i] = self.value_cache[i][:, :, :target_seq_len, :]
                # Rebuild only the affected tail summary (cheap for fallback steps)
                self.summaries[i] = self._build_full_summary(self.key_cache[i])
        self.invalidate_plans()

    def avg_kv_read_ratio(self) -> float:
        if self.kv_possible_tokens_total == 0:
            return 1.0
        return self.kv_read_tokens_total / float(self.kv_possible_tokens_total)
