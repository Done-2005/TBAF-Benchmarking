"""Intrinsic Information-Theoretic & Structural Stress Metrics (ACL/ICML/NeurIPS Standards).

Computes on cached/train+test splits (CPU-only):
1. Zouhar et al. (ACL 2023) Renyi Efficiency (alpha=2.5) and Shannon Entropy Ratio H/ln(V)
   plus vocabulary utilization rate (% of fitted vocab observed in test), singleton rate.
2. TokEval/TokSuite-inspired edge-case & boundary probe:
   - Python indentation & multi-line preservation
   - Digit/number tokenization alignment
   - Non-ASCII / Unicode / math symbol survival (no silent <unk> / byte fallback check)
   - Adversarial / empty / whitespace-only inputs
3. Compression-vs-Vocab Pareto sweep (BPE 512, 2048, 8192, 16384 vs BYTE_260, RTF_FLAT, NRTF_CLEANROOM).
"""
from __future__ import annotations

import datetime
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

P6 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_CONFIRMATORY_VALIDATION_001")
sys.path.insert(0, str(P6 / "scripts"))
from benchmark_tokenizers import SPECIALS, Bpe2kArm, Byte260Arm, NrtfCleanroomArm, RtfFlatArm, load_docs


def info_theoretic_metrics(token_seqs: list, vocab_size: int, is_factored: bool = False) -> dict:
    counts: Counter = Counter()
    total = 0
    for s in token_seqs:
        for tok in s:
            val = tok[2] if is_factored else tok
            counts[val] += 1
            total += 1
    if total == 0 or vocab_size <= 1:
        return {}
    # Compute Shannon entropy and Renyi entropy (alpha=2.5) over observed distribution
    # Normalized by log(vocab_size) per Zouhar et al. (2023) / channel efficiency
    alpha = 2.5
    shannon_nats = 0.0
    sum_p_alpha = 0.0
    singletons = 0
    for c in counts.values():
        p = c / total
        shannon_nats -= p * math.log(p)
        sum_p_alpha += p ** alpha
        if c == 1:
            singletons += 1
    renyi_2_5 = (1.0 / (1.0 - alpha)) * math.log(sum_p_alpha)
    max_ent = math.log(vocab_size)
    return {
        "total_tokens": total,
        "unique_tokens_observed": len(counts),
        "vocab_size": vocab_size,
        "vocab_utilization_pct": (len(counts) / vocab_size) * 100.0,
        "singleton_types_pct_of_observed": (singletons / len(counts)) * 100.0 if counts else 0.0,
        "shannon_entropy_nats": shannon_nats,
        "shannon_efficiency": shannon_nats / max_ent,
        "renyi_entropy_2_5_nats": renyi_2_5,
        "renyi_efficiency_2_5": renyi_2_5 / max_ent,
    }


def edge_case_probes(train_docs_code: list[str], train_docs_math: list[str]) -> list[dict]:
    arms = [Byte260Arm(), Bpe2kArm(2048), RtfFlatArm(), NrtfCleanroomArm()]
    combined_fit = train_docs_code[:400] + train_docs_math[:400]
    for a in arms:
        a.fit(combined_fit)

    cases = [
        ("indentation", "def foo(x):\n    if x > 0:\n        return x * 2\n    return 0\n"),
        ("numbers_and_ops", "Compute 3.14159 * 10**9 + 123456789 <= 9999999999 -> True"),
        ("unicode_math", "Let α + β = π, Δ ≥ 0, and f(x) ≈ √x ≠ ∞."),
        ("camelcase_snakecase", "calculate_monthly_revenue vs calculateMonthlyRevenue_v2"),
        ("whitespace_only", "    \n\t  \n"),
    ]
    out = []
    for cname, text in cases:
        for a in arms:
            ids = a.encode(text)
            dec = a.decode(ids)
            has_unk = (1 in ids) or ("<unk>" in str(dec))
            out.append({
                "probe": cname,
                "arm": a.arm_id,
                "n_tokens": len(ids),
                "contains_unk": has_unk,
                "exact_raw_roundtrip": (dec == text),
                "source_roundtrip_contract": a.source_roundtrip(text),
                "structured_roundtrip_contract": a.structured_roundtrip(text),
            })
    return out


def bpe_vocab_sweep(datasets: list[tuple[str, Path]]) -> list[dict]:
    rows = []
    for ds_name, ds_dir in datasets:
        tr = load_docs(ds_dir, "train")
        te = load_docs(ds_dir, "test")
        te_bytes = sum(len(d.encode("utf-8")) for d in te)
        for v_target in [512, 2048, 8192, 16384]:
            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=v_target,
                special_tokens=SPECIALS,
                min_frequency=2,
                initial_alphabet=ByteLevelPreTokenizer.alphabet(),
            )
            tok.train_from_iterator(tr, trainer=trainer)
            seqs = [[2] + tok.encode(d).ids + [3] for d in te]
            tot_toks = sum(len(s) for s in seqs)
            it = info_theoretic_metrics(seqs, tok.get_vocab_size())
            rows.append({
                "dataset": ds_name,
                "arm": f"BPE_{v_target}",
                "actual_vocab": tok.get_vocab_size(),
                "tokens_per_utf8_byte": tot_toks / te_bytes,
                "renyi_efficiency_2_5": it["renyi_efficiency_2_5"],
                "shannon_efficiency": it["shannon_efficiency"],
                "vocab_utilization_pct": it["vocab_utilization_pct"],
            })
    return rows


def main() -> None:
    results = {"generated": datetime.datetime.now().isoformat(timespec="seconds"), "cached_arms": [], "edge_probes": [], "bpe_vocab_sweep": []}

    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm in ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]:
            c = pickle.loads((P6 / "cache" / f"{ds}__{arm}" / "encoded_splits.pkl").read_bytes())
            is_fac = (arm == "RTF_FACTORED")
            v_sz = c["vocab_sizes"]["value"] if is_fac else c["vocab_size"]
            it_tr = info_theoretic_metrics(c["train"]["seqs"], v_sz, is_fac)
            it_te = info_theoretic_metrics(c["test"]["seqs"], v_sz, is_fac)
            results["cached_arms"].append({
                "dataset": ds,
                "arm": arm,
                "vocab_size_effective": v_sz,
                "train_info": it_tr,
                "test_info": it_te,
            })
            print(
                f"INFO {ds:14s} | {arm:14s} | test_util={it_te['vocab_utilization_pct']:5.1f}% | "
                f"shannon_eff={it_te['shannon_efficiency']:.3f} | renyi_eff(2.5)={it_te['renyi_efficiency_2_5']:.3f} | "
                f"singletons={it_te['singleton_types_pct_of_observed']:4.1f}%"
            )

    code_tr = load_docs(P6 / "datasets_prepared/cpython_stdlib", "train")
    math_tr = load_docs(P6 / "datasets_prepared/gsm8k", "train")
    results["edge_probes"] = edge_case_probes(code_tr, math_tr)
    results["bpe_vocab_sweep"] = bpe_vocab_sweep([
        ("gsm8k_main", P6 / "datasets_prepared/gsm8k"),
        ("cpython_stdlib", P6 / "datasets_prepared/cpython_stdlib"),
    ])

    out_p = P6 / "results" / "intrinsic_metrics_and_renyi.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("WROTE:", out_p)


if __name__ == "__main__":
    main()
