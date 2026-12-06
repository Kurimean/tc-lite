"""Configuration for TC-Lite training-free inference compiler."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional, Dict, Any

ScoreMode = Literal["mean", "quest", "hybrid"]
MethodMode = Literal["dense", "block_sparse", "tc_rope", "tc_full"]


@dataclass
class TCLiteConfig:
    """Hyperparameters for TC-Lite training-free compilation.

    All defaults are chosen to be training-free, zero-copy on KV cache,
    and amortized across decode steps so planner overhead stays negligible.
    """

    # Execution mode preset
    mode: MethodMode = "tc_full"

    # Block partitioning & working-set budget
    block_size: int = 32
    sink_blocks: int = 1
    recent_blocks: int = 2
    budget_ratio: float = 0.35
    min_middle_blocks: int = 2
    max_middle_blocks: Optional[int] = None
    min_seq_len_to_compile: int = 256

    # Amortized step-level refresh
    refresh_interval: int = 16
    score_mode: ScoreMode = "hybrid"  # "mean", "quest" (extrema), or "hybrid"
    hybrid_quest_weight: float = 0.35

    # Layer-selective zero-copy virtual RoPE compaction
    # alpha=0.0 -> native RoPE; alpha=1.0 -> gapless; 0<alpha<1 -> elastic
    virtual_rope_alpha: float = 0.75
    rope_start_layer_ratio: float = 0.5  # Apply virtual RoPE on late half of layers
    sparse_start_layer_ratio: float = 0.25  # Keep earliest 25% layers dense for syntax/copying

    # Speculative fast path + logit-margin guard & lossless fallback
    enable_guard: bool = True
    margin_threshold: float = 1.5  # Fallback when (top1_logit - top2_logit) < threshold
    max_fallback_ratio: float = 0.35  # Safety cap to prevent degenerate thrashing

    def resolved_sparse_start_layer(self, num_layers: int) -> int:
        if self.mode == "dense":
            return num_layers
        return max(0, min(num_layers, int(num_layers * self.sparse_start_layer_ratio)))

    def resolved_rope_start_layer(self, num_layers: int) -> int:
        if self.mode in ("dense", "block_sparse") or self.virtual_rope_alpha <= 0.0:
            return num_layers
        return max(0, min(num_layers, int(num_layers * self.rope_start_layer_ratio)))

    def guard_active(self) -> bool:
        return self.mode == "tc_full" and self.enable_guard

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, mode: MethodMode, **overrides: Any) -> "TCLiteConfig":
        if mode == "dense":
            base = cls(mode="dense", virtual_rope_alpha=0.0, enable_guard=False)
        elif mode == "block_sparse":
            base = cls(mode="block_sparse", virtual_rope_alpha=0.0, enable_guard=False)
        elif mode == "tc_rope":
            base = cls(mode="tc_rope", virtual_rope_alpha=0.75, enable_guard=False)
        elif mode == "tc_full":
            base = cls(mode="tc_full", virtual_rope_alpha=0.75, enable_guard=True)
        else:
            raise ValueError(f"Unknown preset mode: {mode}")
        for k, v in overrides.items():
            if not hasattr(base, k):
                raise ValueError(f"Unknown TCLiteConfig field: {k}")
            setattr(base, k, v)
        return base
