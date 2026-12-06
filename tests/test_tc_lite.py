"""Unit tests for TC-Lite mathematical identities, cache invariants, and attention parity."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from tc_lite.attention import compiled_decode_attention
from tc_lite.cache import TCLiteCache
from tc_lite.config import TCLiteConfig
from tc_lite.rope import (
    apply_virtual_rope_to_query,
    compute_block_virtual_deltas,
    compute_rope_cos_sin,
    get_inv_freq,
    rotate_half,
)


class TestTCLite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_virtual_rope_exact_identity(self) -> None:
        """Verify q^T R(+delta) k == (R(-delta) q)^T k in FP32."""
        bsz, h_kv, g, k_blk, blk, dim = 2, 4, 2, 5, 8, 64
        inv_freq = get_inv_freq(dim, rope_theta=1000000.0)
        q = torch.randn(bsz, h_kv, g, dim)
        k = torch.randn(bsz, h_kv, k_blk, blk, dim)
        deltas = torch.randint(0, 512, (bsz, h_kv, k_blk)).float()

        # Method A: rotate query by -delta (TC-Lite zero-copy path)
        q_rot = apply_virtual_rope_to_query(q, deltas, inv_freq)
        scores_q_rot = torch.einsum("bhgkd,bhktd->bhgkt", q_rot, k)

        # Method B: explicitly rotate keys by +delta (reference)
        cos, sin = compute_rope_cos_sin(deltas, inv_freq)
        cos = cos.unsqueeze(3)  # [B, H_kv, K_blk, 1, D]
        sin = sin.unsqueeze(3)
        k_rot = k * cos + rotate_half(k) * sin
        scores_k_rot = torch.einsum("bhgd,bhktd->bhgkt", q, k_rot)

        max_err = (scores_q_rot - scores_k_rot).abs().max().item()
        self.assertLess(max_err, 1e-4, f"RoPE identity error too large: {max_err}")

    def test_block_virtual_deltas(self) -> None:
        """Verify gapless/elastic delta calculation and tail-block invariance."""
        # 10 total blocks (0..9), selected [0, 3, 8, 9]
        # After block 0: phys_after=9, sel_after=3 -> omitted=6
        # After block 3: phys_after=6, sel_after=2 -> omitted=4
        # After block 8: phys_after=1, sel_after=1 -> omitted=0
        # After block 9: phys_after=0, sel_after=0 -> omitted=0
        sel = torch.tensor([[[0, 3, 8, 9]]], dtype=torch.long)
        deltas = compute_block_virtual_deltas(sel, total_blocks=10, block_size=32, alpha=1.0)
        expected = torch.tensor([[[6 * 32.0, 4 * 32.0, 0.0, 0.0]]])
        self.assertTrue(torch.allclose(deltas, expected))

        deltas_half = compute_block_virtual_deltas(
            sel, total_blocks=10, block_size=32, alpha=0.5
        )
        self.assertTrue(torch.allclose(deltas_half, expected * 0.5))

    def test_incremental_cache_summary_and_rollback(self) -> None:
        """Verify O(1) incremental summary matches full rebuild and rollback is exact."""
        cfg = TCLiteConfig(block_size=8)
        cache = TCLiteCache(num_layers=2, cfg=cfg)

        # Prefill 19 tokens (2 full blocks + 3 tail tokens)
        k0 = torch.randn(1, 2, 19, 16)
        v0 = torch.randn(1, 2, 19, 16)
        cache.update(k0, v0, layer_idx=0)
        cache.update(k0, v0, layer_idx=1)

        # Append 7 tokens one by one (crossing block boundary at 24)
        for _ in range(7):
            kt = torch.randn(1, 2, 1, 16)
            vt = torch.randn(1, 2, 1, 16)
            cache.update(kt, vt, layer_idx=0)
            cache.update(kt, vt, layer_idx=1)

        ref_summary = cache._build_full_summary(cache.key_cache[0])
        inc_summary = cache.summaries[0]
        self.assertIsNotNone(inc_summary)
        self.assertLess((inc_summary.mean_k - ref_summary.mean_k).abs().max().item(), 1e-5)
        self.assertLess((inc_summary.min_k - ref_summary.min_k).abs().max().item(), 1e-6)
        self.assertLess((inc_summary.max_k - ref_summary.max_k).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(inc_summary.counts, ref_summary.counts))

        # Test exact rollback (used by speculative fallback)
        cache.truncate_to(25)
        self.assertEqual(cache.get_seq_length(0), 25)
        self.assertEqual(cache.get_seq_length(1), 25)
        self.assertEqual(int(cache.summaries[0].counts.sum().item()), 25)

    def test_compiled_attention_dense_parity(self) -> None:
        """Verify compiled_decode_attention matches SDPA when budget=1.0 and alpha=0.0."""
        bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 300, 32
        cfg = TCLiteConfig(
            mode="block_sparse",
            block_size=32,
            budget_ratio=1.0,
            virtual_rope_alpha=0.0,
            min_seq_len_to_compile=64,
            sparse_start_layer_ratio=0.0,
        )
        cache = TCLiteCache(num_layers=4, cfg=cfg)
        q = torch.randn(bsz, h_q, 1, dim)
        k = torch.randn(bsz, h_kv, seq_len, dim)
        v = torch.randn(bsz, h_kv, seq_len, dim)
        cache.update(k, v, layer_idx=2)

        inv_freq = get_inv_freq(dim)
        out_compiled = compiled_decode_attention(
            q=q,
            k_full=k,
            v_full=v,
            cache=cache,
            layer_idx=2,
            cfg=cfg,
            inv_freq=inv_freq,
        )

        g = h_q // h_kv
        out_ref = F.scaled_dot_product_attention(
            q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), is_causal=False
        )
        max_err = (out_compiled - out_ref).abs().max().item()
        self.assertLess(max_err, 1e-5, f"Dense parity mismatch: {max_err}")


if __name__ == "__main__":
    unittest.main()
