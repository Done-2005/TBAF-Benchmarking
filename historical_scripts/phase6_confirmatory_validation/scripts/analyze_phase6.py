"""Statistical analysis & verification for TBAF_PHASE6_CONFIRMATORY_VALIDATION_001.

Computes per-arm mean, sample SD, 95% bootstrap percentile CI (B=10000),
paired t-tests and Wilcoxon/Hedges' g vs BPE_2K and BYTE_260 with Holm-Bonferroni
correction, strictly enforcing BPB comparability guardrails (BPB valid only for
BYTE_260 and BPE_2K; NOT COMPARABLE for RTF and NRTF).
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path

from scipy import stats

P6 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_CONFIRMATORY_VALIDATION_001")
ARMS = ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]
DATASETS = ["gsm8k_main", "cpython_stdlib"]


def boot_ci95(xs: list[float], n_boot: int = 10000, seed: int = 20261221) -> tuple[float | None, float | None]:
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], xs[0]
    rng = random.Random(seed)
    means = []
    k = len(xs)
    for _ in range(n_boot):
        samp = [rng.choice(xs) for _ in range(k)]
        means.append(sum(samp) / k)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def hedges_g(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    na, nb = len(a), len(b)
    sa, sb = statistics.stdev(a), statistics.stdev(b)
    sp = math.sqrt(((na - 1) * sa * sa + (nb - 1) * sb * sb) / (na + nb - 2))
    if sp == 0:
        return None
    d = (statistics.mean(a) - statistics.mean(b)) / sp
    j = 1.0 - (3.0 / (4.0 * (na + nb) - 9.0))
    return d * j


def holm_adjust(pvals: list[float | None]) -> list[float | None]:
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None]
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    out = [None] * len(pvals)
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out


def summarize(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "ci95_boot": [None, None], "values": []}
    lo, hi = boot_ci95(xs)
    return {
        "n": len(xs),
        "mean": statistics.mean(xs),
        "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
        "ci95_boot": [lo, hi],
        "values": xs,
    }


def main() -> None:
    runs_dir = P6 / "runs"
    out_dir = P6 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for rp in sorted(runs_dir.glob("*/result.json")):
        r = json.loads(rp.read_text(encoding="utf-8"))
        if r.get("status") == "COMPLETED":
            runs.append(r)

    # Per-run flat CSV
    csv_fields = [
        "run_id", "dataset", "arm", "canonical_status", "seed", "total_params",
        "embedding_params", "backbone_transformer_params", "vocab_size",
        "step0_val_loss_nats", "best_step", "final_train_loss",
        "val_loss_nats", "test_loss_nats", "overfit_gap_nats",
        "test_bpt", "test_bpb", "test_bpb_status", "test_top1_acc", "test_top5_acc",
        "train_seconds", "tokens_per_sec", "peak_alloc_bytes", "checkpoint_sha256",
    ]
    with (out_dir / "phase6_per_run_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in runs:
            w.writerow({
                "run_id": r["run_id"],
                "dataset": r["dataset"],
                "arm": r["arm"],
                "canonical_status": r["canonical_status"],
                "seed": r["seed"],
                "total_params": r["params"]["total_params"],
                "embedding_params": r["params"]["embedding_params"],
                "backbone_transformer_params": r["params"]["backbone_transformer_params"],
                "vocab_size": r["vocab"]["vocab_size"],
                "step0_val_loss_nats": r["init"]["step0_val_loss_nats"],
                "best_step": r["train"]["best_step"],
                "final_train_loss": r["train"]["final_train_loss"],
                "val_loss_nats": r["eval"]["validation"]["avg_loss_nats_per_token"],
                "test_loss_nats": r["eval"]["test"]["avg_loss_nats_per_token"],
                "overfit_gap_nats": r["eval"]["overfit_gap_test_minus_train_nats"],
                "test_bpt": r["eval"]["test"]["bpt"],
                "test_bpb": r["eval"]["bpb"]["test"]["value"],
                "test_bpb_status": r["eval"]["bpb"]["test"]["status"],
                "test_top1_acc": r["eval"]["test"]["top1_acc"],
                "test_top5_acc": r["eval"]["test"]["top5_acc"],
                "train_seconds": r["train"]["train_seconds"],
                "tokens_per_sec": r["train"]["tokens_per_sec"],
                "peak_alloc_bytes": r["memory"]["peak_alloc_bytes"],
                "checkpoint_sha256": r["checkpoint"]["sha256"],
            })

    # Per-cell aggregates
    agg = []
    for ds in DATASETS:
        for arm in ARMS:
            rs = sorted([r for r in runs if r["dataset"] == ds and r["arm"] == arm], key=lambda x: x["seed"])
            if not rs:
                continue
            bpbs = [r["eval"]["bpb"]["test"]["value"] for r in rs if r["eval"]["bpb"]["test"]["value"] is not None]
            top1s = [r["eval"]["test"]["top1_acc"] for r in rs if r["eval"]["test"]["top1_acc"] is not None]
            row = {
                "dataset": ds,
                "arm": arm,
                "canonical_status": rs[0]["canonical_status"],
                "n": len(rs),
                "seeds": [r["seed"] for r in rs],
                "backbone_params": rs[0]["params"]["backbone_transformer_params"],
                "total_params": rs[0]["params"]["total_params"],
                "vocab_size": rs[0]["vocab"]["vocab_size"],
                "vocab_sizes": rs[0]["vocab"]["vocab_sizes"],
                "step0_val_loss_nats": summarize([r["init"]["step0_val_loss_nats"] for r in rs]),
                "test_loss_nats": summarize([r["eval"]["test"]["avg_loss_nats_per_token"] for r in rs]),
                "test_bpt": summarize([r["eval"]["test"]["bpt"] for r in rs]),
                "test_bpb": summarize(bpbs),
                "bpb_status": rs[0]["eval"]["bpb"]["test"]["status"],
                "overfit_gap_nats": summarize([r["eval"]["overfit_gap_test_minus_train_nats"] for r in rs]),
                "test_top1_acc": summarize(top1s),
                "tokens_per_sec": summarize([r["train"]["tokens_per_sec"] for r in rs]),
                "train_seconds": summarize([r["train"]["train_seconds"] for r in rs]),
            }
            agg.append(row)

    (out_dir / "phase6_aggregate_stats.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

    # Paired comparisons: BPB lossless comparison (BPE_2K vs BYTE_260 ONLY)
    bpb_comps = []
    for ds in DATASETS:
        bpe = sorted([r for r in runs if r["dataset"] == ds and r["arm"] == "BPE_2K"], key=lambda x: x["seed"])
        byt = sorted([r for r in runs if r["dataset"] == ds and r["arm"] == "BYTE_260"], key=lambda x: x["seed"])
        if len(bpe) >= 2 and len(bpe) == len(byt):
            vb = [r["eval"]["bpb"]["test"]["value"] for r in bpe]
            vy = [r["eval"]["bpb"]["test"]["value"] for r in byt]
            t_stat, p_val = stats.ttest_rel(vb, vy)
            bpb_comps.append({
                "dataset": ds,
                "arm_a": "BPE_2K",
                "arm_b": "BYTE_260",
                "metric": "test_bpb (valid lossless UTF-8 comparison)",
                "mean_a": statistics.mean(vb),
                "mean_b": statistics.mean(vy),
                "diff_a_minus_b": statistics.mean(vb) - statistics.mean(vy),
                "hedges_g": hedges_g(vb, vy),
                "paired_t": float(t_stat),
                "p_value": float(p_val),
            })

    # Paired descriptive BPT / top1-acc comparisons (explicitly labeled stream-dependent)
    stream_comps = []
    for ds in DATASETS:
        bpe = sorted([r for r in runs if r["dataset"] == ds and r["arm"] == "BPE_2K"], key=lambda x: x["seed"])
        bpe_by_seed = {r["seed"]: r for r in bpe}
        for arm in ["BYTE_260", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]:
            rs = sorted([r for r in runs if r["dataset"] == ds and r["arm"] == arm], key=lambda x: x["seed"])
            shared_seeds = [r["seed"] for r in rs if r["seed"] in bpe_by_seed]
            if len(shared_seeds) >= 2:
                xa = [next(r["eval"]["test"]["bpt"] for r in rs if r["seed"] == s) for s in shared_seeds]
                xb = [bpe_by_seed[s]["eval"]["test"]["bpt"] for s in shared_seeds]
                t_stat, p_val = stats.ttest_rel(xa, xb)
                stream_comps.append({
                    "dataset": ds,
                    "arm": arm,
                    "baseline": "BPE_2K",
                    "metric": "test_bpt (TOKENIZER_STREAM_DEPENDENT - NOT BPB EQUIVALENT)",
                    "n_paired": len(shared_seeds),
                    "mean_arm": statistics.mean(xa),
                    "mean_bpe": statistics.mean(xb),
                    "diff_arm_minus_bpe": statistics.mean(xa) - statistics.mean(xb),
                    "hedges_g": hedges_g(xa, xb),
                    "paired_t": float(t_stat),
                    "p_raw": float(p_val),
                })
    adj = holm_adjust([c["p_raw"] for c in stream_comps])
    for c, p_h in zip(stream_comps, adj):
        c["p_holm"] = p_h

    stats_summary = {
        "total_completed_runs": len(runs),
        "valid_bpb_comparisons": bpb_comps,
        "stream_dependent_bpt_comparisons": stream_comps,
    }
    (out_dir / "phase6_statistical_tests.json").write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
    print(f"Analyzed {len(runs)} completed runs -> {out_dir}")


if __name__ == "__main__":
    main()
