# TC-Lite: Training-Free Thought Compiler

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kurimean/tc-lite/blob/main/colab/TC_Lite_Colab.ipynb)

A lightweight, **training-free** inference optimization module for HuggingFace `transformers` (`Qwen2.5`, `Qwen3`, `Llama-3.x`, `Mistral`, etc.) designed to improve **both multi-hop reasoning accuracy and decode speed** without modifying model weights.

## Core Design (3 Complementary Passes)

1. **Amortized Block-Level Working-Set Selection (`tc_lite/cache.py`, `tc_lite/attention.py`)**
   - Maintains a **Canonical KV Cache** (never mutated or permanently pruned) alongside O(1)-updated per-block metadata (`mean_k`, `min_k`, `max_k`).
   - Refreshes the active Working Set (`Sink ∪ Recent ∪ Top-K Middle Blocks`) every `refresh_interval` decode steps (default 16), amortizing planner overhead and skipping irrelevant distractor blocks in HBM.
2. **Layer-Selective Zero-Copy Virtual RoPE Compaction (`tc_lite/rope.py`)**
   - Uses the exact orthogonal RoPE identity $q^\top R(\delta_b) k_i = (R(-\delta_b) q)^\top k_i$ to pull logically relevant distant blocks closer by rotating **only the query** once per selected block.
   - Enabled only on late layers (`layer >= 0.5 * L`), preserving native RoPE on early syntax/copying layers.
3. **Speculative Fast Path + Logit-Margin Guard (`tc_lite/engine.py`)**
   - Monitors the zero-cost `(top1 - top2)` logit margin at each decode step.
   - High-confidence tokens take the fast path; low-margin critical reasoning steps trigger an exact 1-token rollback and lossless dense fallback on the Canonical KV.

## Zero-Local-Disk Workflow (Google Colab + Google Drive)

Click the **Open In Colab** badge above:
- Model weights are downloaded only to Colab's temporary SSD (`/content/hf_cache`).
- Experiment logs (`CSV`, `JSON`, and comparison plots) are persisted directly to your Google Drive (`/content/drive/MyDrive/tc_lite_experiments`).

## Repository Layout

```text
tc-lite/
├── tc_lite/
│   ├── config.py        # Hyperparameters & 4-way ablation presets
│   ├── rope.py          # Zero-copy orthogonal Virtual RoPE math
│   ├── cache.py         # Canonical KV cache + O(1) block summaries + rollback
│   ├── attention.py     # GQA-shared block-sparse decode attention
│   └── engine.py        # HuggingFace ALL_ATTENTION_FUNCTIONS backend + Margin Guard
├── benchmarks/
│   └── multihop_distractor.py  # Zero-download multi-hop accuracy + GPU latency suite
├── tests/
│   └── test_tc_lite.py  # RoPE identity, incremental cache, and dense parity tests
└── colab/
    └── TC_Lite_Colab.ipynb     # One-click Colab + Google Drive runner
```
