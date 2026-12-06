"""TC-Lite inference engine: non-invasive HuggingFace integration + Speculative Guard/Fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tc_lite.attention import compiled_decode_attention
from tc_lite.cache import TCLiteCache
from tc_lite.config import TCLiteConfig
from tc_lite.rope import get_inv_freq


@dataclass
class GenerationStats:
    """Per-request accuracy & latency telemetry."""

    mode: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    tpot_ms: float
    tokens_per_sec: float
    avg_kv_read_ratio: float
    fast_steps: int
    fallback_steps: int
    plan_refreshes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Active runtime context used by the registered HuggingFace attention backend
_ACTIVE_CTX: Dict[str, Any] = {
    "cache": None,
    "cfg": None,
    "inv_freq": None,
    "attention_scaling": 1.0,
}


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _tc_lite_attention_interface(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """HuggingFace ALL_ATTENTION_FUNCTIONS backend for TC-Lite."""
    del dropout, kwargs
    q_len = query.shape[2]
    h_q = query.shape[1]
    h_kv = key.shape[1]
    g = h_q // h_kv

    cache: Optional[TCLiteCache] = _ACTIVE_CTX.get("cache")
    cfg: Optional[TCLiteConfig] = _ACTIVE_CTX.get("cfg")

    # Prefill or unmanaged call -> standard fast SDPA
    if q_len > 1 or cache is None or cfg is None:
        k_rep = key.repeat_interleave(g, dim=1) if g > 1 else key
        v_rep = value.repeat_interleave(g, dim=1) if g > 1 else value
        is_causal = attention_mask is None and q_len > 1
        attn_out = F.scaled_dot_product_attention(
            query,
            k_rep,
            v_rep,
            attn_mask=attention_mask,
            is_causal=is_causal,
            scale=scaling,
        )
        return attn_out.transpose(1, 2).contiguous(), None

    # Single-token decode -> TC-Lite compiled attention
    layer_idx = getattr(module, "layer_idx", 0)
    inv_freq = _ACTIVE_CTX["inv_freq"]
    rope_scaling = _ACTIVE_CTX["attention_scaling"]

    attn_out = compiled_decode_attention(
        q=query,
        k_full=key,
        v_full=value,
        cache=cache,
        layer_idx=layer_idx,
        cfg=cfg,
        inv_freq=inv_freq,
        attention_scaling=rope_scaling,
    )
    return attn_out.transpose(1, 2).contiguous(), None


def register_tc_lite_attention() -> bool:
    """Register 'tc_lite' in HuggingFace ALL_ATTENTION_FUNCTIONS if available."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["tc_lite"] = _tc_lite_attention_interface
        return True
    except Exception:
        return False


def _extract_rope_params(model: nn.Module) -> Tuple[torch.Tensor, float]:
    """Extract exact RoPE inv_freq and attention_scaling from a HF causal LM."""
    base = getattr(model, "model", model)
    rotary_emb = getattr(base, "rotary_emb", None)
    device = next(model.parameters()).device

    if rotary_emb is not None and hasattr(rotary_emb, "inv_freq"):
        inv_freq = rotary_emb.inv_freq.detach().to(device=device, dtype=torch.float32)
        attn_scale = float(getattr(rotary_emb, "attention_scaling", 1.0))
        return inv_freq, attn_scale

    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
    return get_inv_freq(head_dim, rope_theta=rope_theta, device=device), 1.0


def _compute_logit_margin(logits_1d: torch.Tensor) -> float:
    """Compute (top1 - top2) logit gap in float32 (nearly zero cost)."""
    top2 = torch.topk(logits_1d.float(), k=2, dim=-1).values
    return float((top2[0] - top2[1]).item())


class TCLiteEngine:
    """Non-invasive training-free Thought Compiler execution engine."""

    def __init__(self, model: nn.Module, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.num_layers = int(model.config.num_hidden_layers)
        self.inv_freq, self.attention_scaling = _extract_rope_params(model)

        if not register_tc_lite_attention():
            raise RuntimeError(
                "TC-Lite requires transformers>=4.48 with ALL_ATTENTION_FUNCTIONS support."
            )

        # Save original attention implementation so we can switch cleanly
        self._orig_attn_impl = getattr(model.config, "_attn_implementation", "sdpa")

    def _activate_backend(self, cache: TCLiteCache, cfg: TCLiteConfig) -> None:
        self.model.config._attn_implementation = "tc_lite"
        _ACTIVE_CTX["cache"] = cache
        _ACTIVE_CTX["cfg"] = cfg
        _ACTIVE_CTX["inv_freq"] = self.inv_freq
        _ACTIVE_CTX["attention_scaling"] = self.attention_scaling

    def _restore_backend(self) -> None:
        self.model.config._attn_implementation = self._orig_attn_impl
        _ACTIVE_CTX["cache"] = None
        _ACTIVE_CTX["cfg"] = None

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        cfg: TCLiteConfig,
        max_new_tokens: int = 128,
        stop_strings: Optional[List[str]] = None,
    ) -> Tuple[str, GenerationStats]:
        """Run greedy decoding under `cfg` with synchronized wall-clock timing."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        prompt_len = int(input_ids.shape[1])

        cache = TCLiteCache(num_layers=self.num_layers, cfg=cfg)
        self._activate_backend(cache, cfg)

        generated_ids: List[int] = []
        eos_id = self.tokenizer.eos_token_id
        fast_steps = 0
        fallback_steps = 0

        try:
            # 1. Prefill (always full dense SDPA, populates Canonical KV + Block Summaries)
            _sync_if_cuda(self.device)
            t0 = time.perf_counter()
            out = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
            _sync_if_cuda(self.device)
            t_prefill = time.perf_counter()
            ttft_ms = (t_prefill - t0) * 1000.0

            next_logits = out.logits[:, -1, :]
            next_token = int(torch.argmax(next_logits, dim=-1).item())
            generated_ids.append(next_token)

            # Reset telemetry after prefill so KV read ratio reflects decode only
            cache.reset_telemetry()

            # 2. Decode loop
            _sync_if_cuda(self.device)
            t_dec_start = time.perf_counter()

            for step in range(1, max_new_tokens):
                if eos_id is not None and next_token == eos_id:
                    break

                cache.decode_step = step
                cur_seq_before = cache.get_seq_length(0)
                token_tensor = torch.tensor(
                    [[next_token]], device=self.device, dtype=torch.long
                )

                # Fast compiled pass
                cache.force_dense = False
                step_out = self.model(
                    input_ids=token_tensor,
                    past_key_values=cache,
                    use_cache=True,
                )
                step_logits = step_out.logits[:, -1, :]

                # Speculative Margin Guard + Exact Lossless Fallback
                allow_fallback = (
                    cfg.guard_active()
                    and cur_seq_before >= cfg.min_seq_len_to_compile
                    and (fallback_steps / max(1, step)) < cfg.max_fallback_ratio
                )
                did_fallback = False
                if allow_fallback:
                    margin = _compute_logit_margin(step_logits[0])
                    if margin < cfg.margin_threshold:
                        # Roll back the 1-token append and re-evaluate cleanly in dense mode
                        cache.truncate_to(cur_seq_before)
                        cache.force_dense = True
                        step_out = self.model(
                            input_ids=token_tensor,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        step_logits = step_out.logits[:, -1, :]
                        cache.force_dense = False
                        did_fallback = True
                        fallback_steps += 1

                if not did_fallback:
                    fast_steps += 1

                next_token = int(torch.argmax(step_logits, dim=-1).item())
                generated_ids.append(next_token)

                if stop_strings:
                    text_so_far = self.tokenizer.decode(
                        generated_ids, skip_special_tokens=True
                    )
                    if any(s in text_so_far for s in stop_strings):
                        break

            _sync_if_cuda(self.device)
            t_dec_end = time.perf_counter()
        finally:
            self._restore_backend()

        decode_ms = (t_dec_end - t_dec_start) * 1000.0
        total_ms = ttft_ms + decode_ms
        n_gen = len(generated_ids)
        decode_steps = max(1, n_gen - 1)
        tpot_ms = decode_ms / decode_steps
        tps = (n_gen / (total_ms / 1000.0)) if total_ms > 0 else 0.0

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stats = GenerationStats(
            mode=cfg.mode,
            prompt_tokens=prompt_len,
            generated_tokens=n_gen,
            ttft_ms=round(ttft_ms, 2),
            decode_ms=round(decode_ms, 2),
            total_ms=round(total_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            tokens_per_sec=round(tps, 2),
            avg_kv_read_ratio=round(cache.avg_kv_read_ratio(), 4),
            fast_steps=fast_steps,
            fallback_steps=fallback_steps,
            plan_refreshes=cache.plan_refreshes,
        )
        return text, stats
