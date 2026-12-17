"""Corrected Statistical Analysis for TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001 (Critical Issue 2).

Preserves original TBAF_PHASE6_CONFIRMATORY_VALIDATION_001 statistical outputs intact.
Computes:
1. Full descriptive statistics (n, mean, sample SD ddof=1, median, min, max, individual seeds)
   for all 50 re-evaluated Phase 6 runs AND all 24 new controlled GPU remediation runs (E1, E2, E3).
2. Paired analytical comparisons with paired Cohen's d_z = mean(diff) / sd(diff) and explicit
   seed-jitter vs corpus-sampling disclosure (never claiming population-level significance from
   n=5 or n=3 seeds on fixed split caches, and never conflating post-hoc tests with preregistration).
3. Strict comparability guardrails separating overall_acc (structurally influenced) from
   value_known_acc (real content tokens only), and restricting BPB strictly to lossless byte/BPE arms.
"""
from __future__ import annotations

import datetime
import json
import math
import statistics
from pathlib import Path

from scipy import stats

WS = Path(r"<workspace>")
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"


def desc(xs: list[float | None]) -> dict:
    clean = [float(x) for x in xs if x is not None]
    if not clean:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None, "values": []}
    return {
        "n": len(clean),
        "mean": statistics.mean(clean),
        "sd": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "median": statistics.median(clean),
        "min": min(clean),
        "max": max(clean),
        "values": clean,
    }


def paired_dz(xs_a: list[float], xs_b: list[float], label_a: str, label_b: str, metric: str, scope_note: str) -> dict:
    diffs = [a - b for a, b in zip(xs_a, xs_b)]
    m_d = statistics.mean(diffs)
    s_d = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    dz = (m_d / s_d) if s_d > 0 else None
    t_stat, p_t = stats.ttest_rel(xs_a, xs_b) if s_d > 0 else (None, None)
    return {
        "arm_a": label_a,
        "arm_b": label_b,
        "metric": metric,
        "n_paired_seeds": len(diffs),
        "mean_a": statistics.mean(xs_a),
        "mean_b": statistics.mean(xs_b),
        "mean_diff_a_minus_b": m_d,
        "sd_diff": s_d,
        "paired_cohens_dz": dz,
        "paired_t": float(t_stat) if t_stat is not None else None,
        "p_analytical_uncorrected": float(p_t) if p_t is not None else None,
        "preregistered": False,
        "variance_basis": "Fixed-split optimization seed jitter only; NOT cross-corpus population uncertainty.",
        "scope_note": scope_note,
    }


def holm_family(entries: list[dict]) -> None:
    indexed = [(i, e["p_analytical_uncorrected"]) for i, e in enumerate(entries) if e["p_analytical_uncorrected"] is not None]
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    running = 0.0
    for rank, (idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running = max(running, adj)
        entries[idx]["p_holm_within_family"] = running
    for e in entries:
        e.setdefault("p_holm_within_family", None)


def main() -> None:
    reeval = json.loads((REM / "results/remediated_50run_eval.json").read_text(encoding="utf-8"))["runs"]
    new_runs = json.loads((REM / "results/remediation_gpu_runs_full.json").read_text(encoding="utf-8"))["runs"]

    # 1. Descriptive cells for re-evaluated 50 runs
    orig_cells = []
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm in ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]:
            rs = sorted([r for r in reeval if r["dataset"] == ds and r["arm"] == arm], key=lambda x: x["seed"])
            orig_cells.append({
                "dataset": ds,
                "arm": arm,
                "canonical_status": rs[0]["canonical_status"],
                "seeds": [r["seed"] for r in rs],
                "params": rs[0]["params"],
                "train_corpus_epochs_mean": statistics.mean([r["train_corpus_epochs"] for r in rs]),
                "overall_avg_loss_nats": desc([r["test"]["overall_avg_loss_nats"] for r in rs]),
                "overall_bpt": desc([r["test"]["overall_bpt"] for r in rs]),
                "test_bpb": desc([r["test_bpb"] for r in rs]),
                "test_bpb_status": rs[0]["test_bpb_status"],
                "overall_top1_acc": desc([r["test"]["overall_top1_acc"] for r in rs]),
                "structural_top1_acc": desc([r["test"]["structural_top1_acc"] for r in rs]),
                "structural_share": statistics.mean([r["test"]["structural_share"] for r in rs]),
                "value_known_acc": desc([r["test"]["value_known_acc"] for r in rs]),
                "value_known_nll": desc([r["test"]["value_known_avg_loss_nats"] for r in rs]),
                "content_incl_unk_acc": desc([r["test"]["content_incl_unk_acc"] for r in rs]),
                "macro_content_acc": desc([r["test"]["macro_content_acc"] for r in rs]),
                "original_overfit_gap_alpha": desc([r["original_overfit_gap_alpha_slice"] for r in rs]),
                "remediated_overfit_gap_rep": desc([r["remediated_overfit_gap_rep_nats"] for r in rs]),
            })

    # 2. Descriptive groups for new 24 remediation GPU runs
    new_groups = []
    group_keys = []
    for r in new_runs:
        k = (r["track"], r["dataset"], r["arm"], r["train"]["max_steps"])
        if k not in group_keys:
            group_keys.append(k)
    for trk, ds, arm, st in group_keys:
        rs = sorted(
            [r for r in new_runs if r["track"] == trk and r["dataset"] == ds and r["arm"] == arm and r["train"]["max_steps"] == st],
            key=lambda x: x["seed"],
        )
        new_groups.append({
            "track": trk,
            "dataset": ds,
            "arm": arm,
            "max_steps": st,
            "canonical_status": rs[0]["canonical_status"],
            "seeds": [r["seed"] for r in rs],
            "params": rs[0]["params"],
            "train_corpus_epochs_mean": statistics.mean([r["train"]["train_corpus_epochs"] for r in rs]),
            "train_seconds": desc([r["train"]["train_seconds"] for r in rs]),
            "peak_alloc_mb": desc([(r["peak_alloc_bytes"] or 0) / (1024 * 1024) for r in rs]),
            "step0_val_loss_nats": desc([r["step0_val_loss_nats"] for r in rs]),
            "overall_avg_loss_nats": desc([r["test"]["overall_avg_loss_nats"] for r in rs]),
            "overall_bpt": desc([r["test"]["overall_bpt"] for r in rs]),
            "test_bpb": desc([r["test_bpb"] for r in rs]),
            "test_bpb_status": rs[0]["test_bpb_status"],
            "overall_top1_acc": desc([r["test"]["overall_top1_acc"] for r in rs]),
            "structural_top1_acc": desc([r["test"]["structural_top1_acc"] for r in rs]),
            "value_known_acc": desc([r["test"]["value_known_acc"] for r in rs]),
            "value_known_nll": desc([r["test"]["value_known_avg_loss_nats"] for r in rs]),
            "macro_content_acc": desc([r["test"]["macro_content_acc"] for r in rs]),
            "remediated_overfit_gap_rep": desc([r["overfit_gap_rep_nats"] for r in rs]),
        })

    # 3. Legitimate paired analytical comparisons (using paired d_z; grouped cleanly by family)
    bpb_family = []
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        bpe = sorted([r for r in reeval if r["dataset"] == ds and r["arm"] == "BPE_2K"], key=lambda x: x["seed"])
        byt = sorted([r for r in reeval if r["dataset"] == ds and r["arm"] == "BYTE_260"], key=lambda x: x["seed"])
        bpb_family.append(
            paired_dz(
                [r["test_bpb"] for r in bpe],
                [r["test_bpb"] for r in byt],
                "BPE_2K",
                "BYTE_260",
                f"test_bpb ({ds}, 600 steps)",
                "Valid lossless UTF-8 likelihood comparison; note fixed 600-step exposure gives BYTE_260 fewer corpus epochs on Stdlib (0.55 vs 1.62).",
            )
        )
    # Matched 2.0-epoch GSM8K BPB check (E2)
    e2_bpe = sorted([r for r in new_runs if r["track"] == "E2" and r["arm"] == "BPE_2K"], key=lambda x: x["seed"])
    e2_byt = sorted([r for r in new_runs if r["track"] == "E2" and r["arm"] == "BYTE_260"], key=lambda x: x["seed"])
    if len(e2_bpe) == 3 and len(e2_byt) == 3:
        bpb_family.append(
            paired_dz(
                [r["test_bpb"] for r in e2_bpe],
                [r["test_bpb"] for r in e2_byt],
                "BPE_2K (2.0 ep, 484 steps)",
                "BYTE_260 (2.0 ep, 1104 steps)",
                "test_bpb (gsm8k_main, matched 2.0 epochs)",
                "Equalizes corpus passes (2.0 epochs each) at 3 seeds.",
            )
        )
    # Parameter-matched E3 vs BPE_2K 600-step & 484-step
    e3_600 = sorted([r for r in new_runs if r["track"] == "E3" and r["train"]["max_steps"] == 600], key=lambda x: x["seed"])
    orig_bpe_gsm_3 = sorted([r for r in reeval if r["dataset"] == "gsm8k_main" and r["arm"] == "BPE_2K" and r["seed"] in (20261221, 20261222, 20261223)], key=lambda x: x["seed"])
    if len(e3_600) == 3 and len(orig_bpe_gsm_3) == 3:
        bpb_family.append(
            paired_dz(
                [r["test_bpb"] for r in e3_600],
                [r["test_bpb"] for r in orig_bpe_gsm_3],
                "BPE_2K_CAP_7M (7.11M params, 600 steps)",
                "BPE_2K (3.75M params, 600 steps)",
                "test_bpb (gsm8k_main capacity effect)",
                "Tests whether matching RTF_FLAT's ~7.1M total parameter count alters BPE_2K BPB.",
            )
        )
    holm_family(bpb_family)

    # RTF_FACTORED_V2 vs RTF_FLAT and vs RTF_FACTORED_V1 (within identical RTF atom stream!)
    rtf_family = []
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        v2 = sorted([r for r in new_runs if r["track"] == "E1" and r["dataset"] == ds], key=lambda x: x["seed"])
        flat = sorted([r for r in reeval if r["dataset"] == ds and r["arm"] == "RTF_FLAT" and r["seed"] in (20261221, 20261222, 20261223)], key=lambda x: x["seed"])
        v1 = sorted([r for r in reeval if r["dataset"] == ds and r["arm"] == "RTF_FACTORED" and r["seed"] in (20261221, 20261222, 20261223)], key=lambda x: x["seed"])
        if len(v2) == 3 and len(flat) == 3 and len(v1) == 3:
            rtf_family.append(
                paired_dz(
                    [r["test"]["overall_bpt"] for r in v2],
                    [r["test"]["overall_bpt"] for r in flat],
                    "RTF_FACTORED_V2 (Chain-Rule)",
                    "RTF_FLAT",
                    f"test_bpt ({ds}, same RTF atom stream)",
                    "Same RTF atom stream! Tests whether eliminating <none> CE waste in V2 matches or beats flat softmax.",
                )
            )
            rtf_family.append(
                paired_dz(
                    [r["test"]["value_known_acc"] for r in v2],
                    [r["test"]["value_known_acc"] for r in flat],
                    "RTF_FACTORED_V2 (Chain-Rule)",
                    "RTF_FLAT",
                    f"value_known_acc ({ds}, same RTF atom stream)",
                    "Same RTF atom stream! Compares real content value-atom accuracy.",
                )
            )
            rtf_family.append(
                paired_dz(
                    [r["test"]["overall_bpt"] for r in v2],
                    [r["test"]["overall_bpt"] for r in v1],
                    "RTF_FACTORED_V2 (Chain-Rule)",
                    "RTF_FACTORED_V1 (Original 3-head sum)",
                    f"test_bpt ({ds}, V2 vs V1)",
                    "Quantifies loss reduction from removing redundant <none> CE targets in V1.",
                )
            )
    holm_family(rtf_family)

    out = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "statistical_governance_note": (
            "All inferential tests here are post-hoc/analytical over n=3 or n=5 random optimization seeds on fixed datasets; "
            "paired Cohen's d_z reflects optimization consistency rather than population-level generalization variance. "
            "Per-token BPT and structural-tag accuracy across distinct tokenizers remain strictly descriptive."
        ),
        "re_evaluated_original_cells": orig_cells,
        "new_remediation_gpu_groups": new_groups,
        "paired_analytical_families": {
            "lossless_bpb_family": bpb_family,
            "same_stream_rtf_architecture_family": rtf_family,
        },
    }
    out_path = REM / "results/remediated_statistical_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
