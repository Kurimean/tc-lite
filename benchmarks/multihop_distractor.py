"""Zero-download multi-hop distractor reasoning benchmark for TC-Lite.

Evaluates BOTH accuracy (exact match on multi-hop chained facts buried inside
long distractor context) AND synchronized GPU wall-clock decode speed across:
  1. dense        - native full-KV SDPA baseline
  2. block_sparse - block Top-K sparse decode (native RoPE, no guard)
  3. tc_rope      - block Top-K + late-layer zero-copy Virtual RoPE
  4. tc_full      - block Top-K + late-layer Virtual RoPE + margin guard/fallback
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tc_lite.config import TCLiteConfig, MethodMode
from tc_lite.engine import TCLiteEngine


@dataclass
class MultiHopCase:
    case_id: int
    prompt: str
    gold_answer: str
    hops: int
    num_distractors: int


_FILLER_TEMPLATES = [
    "Archive note #{idx}: Department {d} logged a routine audit for ledger code {code} with status verified.",
    "System memo #{idx}: Sensor node {d} reported ambient calibration value {code} during scheduled check.",
    "Catalog entry #{idx}: Warehouse aisle {d} updated inventory batch {code} with no anomalies detected.",
    "Dispatch log #{idx}: Regional hub {d} confirmed transit manifest {code} arrived on schedule.",
]

_ENTITIES = [
    "Atlas", "Boreal", "Cinder", "Delta", "Ember", "Fjord", "Granite", "Harbor",
    "Ivory", "Jasper", "Kestrel", "Lumen", "Marble", "Nimbus", "Opal", "Prism",
    "Quartz", "Ridge", "Sable", "Timber", "Umber", "Vertex", "Willow", "Zenith",
]


def build_multihop_cases(
    num_cases: int = 16,
    hops: int = 3,
    num_distractors: int = 120,
    seed: int = 42,
) -> List[MultiHopCase]:
    """Generate deterministic multi-hop variable-chaining prompts buried in distractors."""
    rng = random.Random(seed)
    cases: List[MultiHopCase] = []

    for cid in range(num_cases):
        chosen = rng.sample(_ENTITIES, hops + 1)
        final_code = str(rng.randint(1000, 9999))

        # Chain of relevant facts: E0 -> E1 -> ... -> E_{hops} -> final_code
        facts = []
        for h in range(hops):
            facts.append(f"KEY FACT: Vault {chosen[h]} forwards directly to Vault {chosen[h + 1]}.")
        facts.append(f"KEY FACT: Vault {chosen[-1]} contains access code {final_code}.")

        # Distractor paragraphs
        lines: List[str] = []
        for i in range(num_distractors):
            tpl = _FILLER_TEMPLATES[i % len(_FILLER_TEMPLATES)]
            lines.append(
                tpl.format(
                    idx=i + 1,
                    d=rng.choice(["North", "South", "East", "West", "Central"]),
                    code=rng.randint(1000, 9999),
                )
            )

        # Spread the multi-hop facts across the document (early, middle, late)
        # so naive sliding-window fails while block routing + Virtual RoPE shines.
        positions = sorted(rng.sample(range(2, max(6, num_distractors - 2)), len(facts)))
        for offset, (pos, fact) in enumerate(zip(positions, facts)):
            lines.insert(pos + offset, fact)

        context = "\n".join(lines)
        prompt = (
            "You are a precise reasoning assistant. Read the archive below, trace the vault "
            "forwarding chain step by step, and end your response with 'FINAL ANSWER: <code>'.\n\n"
            f"{context}\n\n"
            f"Question: Starting from Vault {chosen[0]}, follow the forwarding chain to find "
            "the 4-digit access code. Show each hop briefly, then write 'FINAL ANSWER: <code>'.\n"
            "Answer:\n"
        )
        cases.append(
            MultiHopCase(
                case_id=cid,
                prompt=prompt,
                gold_answer=final_code,
                hops=hops,
                num_distractors=num_distractors,
            )
        )
    return cases


def extract_answer_code(text: str) -> str:
    m = re.search(r"FINAL\s+ANSWER\s*:\s*(\d{4})", text, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    nums = re.findall(r"\b\d{4}\b", text)
    return nums[-1] if nums else ""


def run_benchmark(
    model_id: str,
    output_dir: str,
    modes: List[MethodMode],
    num_cases: int = 12,
    hops: int = 3,
    num_distractors: int = 120,
    max_new_tokens: int = 96,
    budget_ratio: float = 0.35,
    alpha: float = 0.75,
    margin_threshold: float = 1.5,
    block_size: int = 32,
    seed: int = 42,
) -> Dict[str, dict]:
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (
        device == "cuda"
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    print(f"[TC-Lite] Loading {model_id} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()

    engine = TCLiteEngine(model, tokenizer)
    cases = build_multihop_cases(
        num_cases=num_cases,
        hops=hops,
        num_distractors=num_distractors,
        seed=seed,
    )

    # Warmup (1 short forward) so CUDA kernels are compiled before timing
    warm_cfg = TCLiteConfig.from_preset("dense")
    engine.generate(cases[0].prompt, cfg=warm_cfg, max_new_tokens=8)

    rows: List[dict] = []
    summary: Dict[str, dict] = {}

    for mode in modes:
        cfg = TCLiteConfig.from_preset(
            mode,
            block_size=block_size,
            budget_ratio=budget_ratio,
            virtual_rope_alpha=alpha if mode in ("tc_rope", "tc_full") else 0.0,
            margin_threshold=margin_threshold,
        )
        correct = 0
        tpots: List[float] = []
        tpss: List[float] = []
        kv_ratios: List[float] = []
        fb_ratios: List[float] = []

        print(f"\n=== Mode: {mode} (budget={budget_ratio}, alpha={cfg.virtual_rope_alpha}) ===")
        for c in cases:
            text, stats = engine.generate(
                c.prompt,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
            )
            pred = extract_answer_code(text)
            is_ok = int(pred == c.gold_answer)
            correct += is_ok
            tpots.append(stats.tpot_ms)
            tpss.append(stats.tokens_per_sec)
            kv_ratios.append(stats.avg_kv_read_ratio)
            total_steps = max(1, stats.fast_steps + stats.fallback_steps)
            fb_ratios.append(stats.fallback_steps / total_steps)

            row = {
                "case_id": c.case_id,
                "mode": mode,
                "gold": c.gold_answer,
                "pred": pred,
                "correct": is_ok,
                **stats.to_dict(),
            }
            rows.append(row)
            print(
                f"  case {c.case_id:02d} | ok={is_ok} (pred={pred or 'NONE'}, gold={c.gold_answer}) "
                f"| prompt={stats.prompt_tokens} tok | tpot={stats.tpot_ms:.2f}ms "
                f"| kv_read={stats.avg_kv_read_ratio:.2f} | fb={stats.fallback_steps}/{total_steps}"
            )

        acc = correct / len(cases)
        summary[mode] = {
            "accuracy": round(acc, 4),
            "correct": correct,
            "total": len(cases),
            "avg_tpot_ms": round(sum(tpots) / len(tpots), 2),
            "avg_tokens_per_sec": round(sum(tpss) / len(tpss), 2),
            "avg_kv_read_ratio": round(sum(kv_ratios) / len(kv_ratios), 4),
            "avg_fallback_ratio": round(sum(fb_ratios) / len(fb_ratios), 4),
        }

    # Compute speedup vs dense if dense was run
    if "dense" in summary:
        dense_tpot = summary["dense"]["avg_tpot_ms"]
        for mode, s in summary.items():
            s["decode_speedup_vs_dense"] = round(
                dense_tpot / max(1e-6, s["avg_tpot_ms"]), 3
            )

    csv_path = os.path.join(output_dir, "multihop_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_path = os.path.join(output_dir, "multihop_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": model_id,
                "device": device,
                "num_cases": num_cases,
                "hops": hops,
                "num_distractors": num_distractors,
                "budget_ratio": budget_ratio,
                "alpha": alpha,
                "margin_threshold": margin_threshold,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print("\n================ SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Saved CSV -> {csv_path}")
    print(f"Saved JSON -> {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="TC-Lite multi-hop distractor benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["dense", "block_sparse", "tc_rope", "tc_full"],
        choices=["dense", "block_sparse", "tc_rope", "tc_full"],
    )
    parser.add_argument("--num-cases", type=int, default=12)
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--num-distractors", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--budget-ratio", type=float, default=0.35)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--margin-threshold", type=float, default=1.5)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_benchmark(
        model_id=args.model,
        output_dir=args.output_dir,
        modes=args.modes,
        num_cases=args.num_cases,
        hops=args.hops,
        num_distractors=args.num_distractors,
        max_new_tokens=args.max_new_tokens,
        budget_ratio=args.budget_ratio,
        alpha=args.alpha,
        margin_threshold=args.margin_threshold,
        block_size=args.block_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
