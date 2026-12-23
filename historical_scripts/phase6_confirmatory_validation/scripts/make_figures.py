"""Generate publication-quality figures (SVG + 300 DPI PNG + Source CSV) for Phase 6.

Figures produced:
1. Fig1_Tokenizer_Compression_and_Vocab: tokens/byte & vocab size across 3 corpora.
2. Fig2_OOV_and_Roundtrip_Contracts: OOV rate (%) and source/structured exactness.
3. Fig3_Init_Defect_vs_Fixed_Phase5_vs_Phase6: Step-1/0 CE vs ln(V) (Phase 5 bug vs Phase 6 GPT-2 init).
4. Fig4_Phase6_LM_Performance_GSM8K_and_Stdlib: Held-out NLL (nats/tok), stream-dependent BPT, Top-1 Acc, and Valid Lossless BPB (BYTE_260 vs BPE_2K only, with explicit NOT COMPARABLE callouts).
5. Fig5_Generalization_Gap_and_Throughput: Overfit gap (Test - Train) and GPU throughput across arms.
6. Fig6_Renyi_Efficiency_and_BPE_Pareto: Renyi efficiency (alpha=2.5) trade-off & BPE vocab sweep (512..16384).
7. Fig7_CPU_Scaling_Variance_and_Speedup: Toyc-style multi-point batch scaling (N=1..500, repeat=10), std_total variance, and relative speedup vs RTF_FLAT baseline.
8. Fig8_Validation_Loss_Learning_Curves: Held-out validation loss trajectories across Steps 0-600 (5-seed mean +/- SD).
9. Fig9_Phase6_Pipeline_and_Architecture: End-to-end TBAF Phase 6 confirmatory validation workflow diagram.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ARM_ORDER = ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]
ARM_SHORT = {
    "BYTE_260": "Byte-260",
    "BPE_2K": "BPE-2K",
    "RTF_FLAT": "RTF Flat\n(0.2.1)",
    "RTF_FACTORED": "RTF Factored\n(Exp.)",
    "NRTF_CLEANROOM": "NRTF Proto\n(Non-Canon.)",
}
COLORS = {
    "BYTE_260": "#59A14F",
    "BPE_2K": "#4C78A8",
    "RTF_FLAT": "#F58518",
    "RTF_FACTORED": "#E45756",
    "NRTF_CLEANROOM": "#B279A2",
}


def get_hw_footer() -> str:
    scale_p = P6 / "results/toyc_scaling_benchmark.json"
    if scale_p.exists():
        hw = json.loads(scale_p.read_text(encoding="utf-8")).get("hardware", {})
        cpu = hw.get("cpu", "x86_64 CPU")
        gpu = hw.get("gpu", "NVIDIA GeForce RTX 3050 6GB Laptop GPU")
        ram = hw.get("ram_gb")
        ram_s = f" | RAM: {ram} GB" if ram else ""
        return f"Hardware — CPU: {cpu}{ram_s} | GPU: {gpu} | Backbone: 3.16M (tied) | Protocol: TBAF Phase 6 Locked (n=5 seeds/cell)"
    return "Hardware — GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU | Backbone: 3.16M (tied) | Protocol: TBAF Phase 6 Locked (n=5 seeds/cell)"


def save_fig(fig, name: str, headers: list[str], source_rows: list[list]) -> None:
    fig_dir = P6 / "figures"
    for sub in ["SVG", "PNG_300DPI", "Source_Data"]:
        (fig_dir / sub).mkdir(parents=True, exist_ok=True)
    fig.text(
        0.5, -0.03, get_hw_footer(),
        ha="center", va="top", fontsize=7.5, color="#555555", style="italic",
    )
    fig.savefig(fig_dir / "SVG" / f"{name}.svg", bbox_inches="tight")
    fig.savefig(fig_dir / "PNG_300DPI" / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (fig_dir / "Source_Data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(source_rows)


def fig1_tokenizer_compression(tok_rows: list[dict]) -> None:
    test_rows = [r for r in tok_rows if r["split"] == "test"]
    datasets = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
    ds_titles = {"gsm8k_main": "GSM8K (Math)", "cpython_stdlib": "CPython Stdlib (PSFL)", "mbpp_sanitized": "MBPP (Code Stress)"}
    arms = ["BYTE_260", "BPE_2K", "RTF_FLAT", "NRTF_CLEANROOM"]
    labels = ["Byte-260", "BPE-2K", "RTF Flat (0.2.1)", "NRTF Proto*"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(datasets))
    w = 0.19
    src = []

    for idx, arm in enumerate(arms):
        vals_tpb = []
        vals_voc = []
        for ds in datasets:
            r = next(x for x in test_rows if x["dataset"] == ds and x["arm"] == arm)
            vals_tpb.append(r["tokens_per_utf8_byte"])
            vals_voc.append(r["vocab_size"])
            src.append([ds, arm, r["vocab_size"], r["tokens_per_utf8_byte"]])
        offset = (idx - 1.5) * w
        b1 = axes[0].bar(x + offset, vals_tpb, width=w, label=labels[idx], color=COLORS[arm], edgecolor="black", linewidth=0.5)
        b2 = axes[1].bar(x + offset, vals_voc, width=w, label=labels[idx], color=COLORS[arm], edgecolor="black", linewidth=0.5)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.08, f"{int(rect.get_height()):,}", ha="center", va="bottom", fontsize=7, rotation=45)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ds_titles[d] for d in datasets])
    axes[0].set_ylabel("Tokens per UTF-8 Byte (lower = shorter stream)")
    axes[0].set_title("A. Sequence Length Efficiency (Test Splits)")
    axes[0].set_ylim(0, 1.32)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8, frameon=True)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ds_titles[d] for d in datasets])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Fitted Vocabulary Size (log scale)")
    axes[1].set_title("B. Vocabulary Growth by Corpus")
    axes[1].set_ylim(100, 400000)

    fig.suptitle("Tokenizer Sequence Compression vs. Vocabulary Growth (*NRTF Clean-Room = Non-Canonical Prototype)", fontsize=12, fontweight="bold", y=1.02)
    save_fig(fig, "Fig1_Tokenizer_Compression_and_Vocab", ["dataset", "arm", "vocab_size", "tokens_per_utf8_byte"], src)


def fig2_oov_and_roundtrip(tok_rows: list[dict]) -> None:
    test_rows = [r for r in tok_rows if r["split"] == "test"]
    datasets = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
    ds_titles = {"gsm8k_main": "GSM8K", "cpython_stdlib": "CPython Stdlib", "mbpp_sanitized": "MBPP"}
    arms = ["BYTE_260", "BPE_2K", "RTF_FLAT", "NRTF_CLEANROOM"]
    labels = ["Byte-260", "BPE-2K", "RTF Flat (0.2.1)", "NRTF Proto*"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(datasets))
    w = 0.19
    src = []

    for idx, arm in enumerate(arms):
        oovs = []
        exact_src = []
        for ds in datasets:
            r = next(row for row in test_rows if row["dataset"] == ds and row["arm"] == arm)
            oov_pct = r["oov_rate"] * 100.0
            oovs.append(oov_pct)
            s_rt = r["source_roundtrip_200"]
            tot_rt = sum(s_rt.values())
            src_pct = (s_rt.get("EXACT", 0) / tot_rt * 100.0) if tot_rt else 0.0
            exact_src.append(src_pct)
            src.append([ds, arm, oov_pct, src_pct, json.dumps(s_rt), json.dumps(r["structured_roundtrip_200"])])
        offset = (idx - 1.5) * w
        b1 = axes[0].bar(x + offset, oovs, width=w, label=labels[idx], color=COLORS[arm], edgecolor="black", linewidth=0.5)
        b2 = axes[1].bar(x + offset, exact_src, width=w, label=labels[idx], color=COLORS[arm], edgecolor="black", linewidth=0.5)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.5, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.0f}%", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([ds_titles[d] for d in datasets])
    axes[0].set_ylabel("Held-Out Test OOV / <unk> Rate (%)")
    axes[0].set_title("A. Unknown-Token Rate (lower is better)")
    axes[0].set_ylim(0, 33)
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([ds_titles[d] for d in datasets])
    axes[1].set_ylabel("Exact Raw Source-Text Round-Trip (%)")
    axes[1].set_title("B. Raw Source-Text Round-Trip (RTF structured=100% separate)")
    axes[1].set_ylim(0, 115)

    fig.suptitle("OOV Coverage & Lossless Round-Trip Contract Fidelity (RTF source-text NOT SUPPORTED; NRTF lossy on OOV)", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "Fig2_OOV_and_Roundtrip_Contracts", ["dataset", "arm", "oov_pct", "exact_source_roundtrip_pct", "source_rt_json", "structured_rt_json"], src)


def fig3_init_comparison(agg_p6: list[dict]) -> None:
    # Compare Phase 5 unscaled tied init on GSM8K vs Phase 6 GPT-2 init on GSM8K + theoretical ln(V)
    p5_agg = json.loads((WS / "TBAF_PHASE5_EXECUTION_001/results/aggregate_stats.json").read_text(encoding="utf-8"))
    # Phase 5 step-1 means from Phase 5 runs
    p5_step1 = {}
    for arm in ["bpe_baseline", "flat_rtf", "factored_rtf"]:
        vals = []
        for s in [20261221, 20261222, 20261223, 20261224, 20261225]:
            rj = json.loads((WS / "TBAF_PHASE5_EXECUTION_001/runs" / f"gsm8k_main__{arm}__seed_{s}/result.json").read_text(encoding="utf-8"))
            vals.append(rj["train"]["losses_first_last"][0])
        p5_step1[arm] = sum(vals) / len(vals)

    p6_gsm = {r["arm"]: r for r in agg_p6 if r["dataset"] == "gsm8k_main"}
    labels = ["Phase 5\nBPE (Defect)", "Phase 5\nFlat RTF (Defect)", "Phase 5\nFactored (Defect)", "Phase 6\nByte-260 (Fixed)", "Phase 6\nBPE-2K (Fixed)", "Phase 6\nRTF Flat (Fixed)", "Phase 6\nRTF Fact. (Fixed)", "Phase 6\nNRTF* (Fixed)"]
    actuals = [
        p5_step1["bpe_baseline"], p5_step1["flat_rtf"], p5_step1["factored_rtf"],
        p6_gsm["BYTE_260"]["step0_val_loss_nats"]["mean"],
        p6_gsm["BPE_2K"]["step0_val_loss_nats"]["mean"],
        p6_gsm["RTF_FLAT"]["step0_val_loss_nats"]["mean"],
        p6_gsm["RTF_FACTORED"]["step0_val_loss_nats"]["mean"],
        p6_gsm["NRTF_CLEANROOM"]["step0_val_loss_nats"]["mean"],
    ]
    expected = [
        math.log(2048), math.log(15107), math.log(8) + math.log(26) + math.log(15085),
        math.log(260), math.log(2048), math.log(p6_gsm["RTF_FLAT"]["vocab_size"]),
        math.log(p6_gsm["RTF_FACTORED"]["vocab_sizes"]["type"]) + math.log(p6_gsm["RTF_FACTORED"]["vocab_sizes"]["role"]) + math.log(p6_gsm["RTF_FACTORED"]["vocab_sizes"]["value"]),
        math.log(p6_gsm["NRTF_CLEANROOM"]["vocab_size"]),
    ]
    cols = ["#C44E52", "#C44E52", "#C44E52", "#4C78A8", "#4C78A8", "#4C78A8", "#4C78A8", "#4C78A8"]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(labels))
    bars = ax.bar(x, actuals, color=cols, edgecolor="black", linewidth=0.6, alpha=0.88, label="Measured Initial Loss (nats)")
    ax.plot(x, expected, "ko--", markersize=6, linewidth=1.2, label="Expected Uniform Entropy ln(V)")
    for i, rect in enumerate(bars):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.12, f"{actuals[i]:.1f}\n(exp {expected[i]:.1f})", ha="center", va="bottom", fontsize=7.5)

    ax.set_yscale("log")
    ax.set_ylim(2, 600)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Initial Cross-Entropy Loss (nats/token, log scale)")
    ax.set_title("Phase 5 Unscaled Tied-Weight Defect (95-216 nats) vs. Phase 6 Fixed GPT-2 Init (GSM8K)")
    ax.legend(loc="upper right")
    src = [[labels[i].replace("\n", " "), actuals[i], expected[i]] for i in range(len(labels))]
    save_fig(fig, "Fig3_Init_Defect_vs_Fixed_Phase5_vs_Phase6", ["config", "measured_initial_loss_nats", "expected_uniform_lnV"], src)


def fig4_phase6_lm_performance(agg_p6: list[dict]) -> None:
    datasets = ["gsm8k_main", "cpython_stdlib"]
    ds_titles = {"gsm8k_main": "GSM8K (Math, MIT)", "cpython_stdlib": "CPython Stdlib (Code, PSFL)"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(ARM_ORDER))
    w = 0.36
    src = []

    for ds_i, ds in enumerate(datasets):
        offset = (ds_i - 0.5) * w
        hatch = None if ds_i == 0 else "//"
        bpts, bpt_err, accs, acc_err, bpbs, bpb_err = [], [], [], [], [], []
        for arm in ARM_ORDER:
            r = next(row for row in agg_p6 if row["dataset"] == ds and row["arm"] == arm)
            bpts.append(r["test_bpt"]["mean"])
            bpt_err.append(r["test_bpt"]["sd"])
            a_m = (r["test_top1_acc"]["mean"] or 0.0) * 100.0
            a_s = (r["test_top1_acc"]["sd"] or 0.0) * 100.0
            accs.append(a_m)
            acc_err.append(a_s)
            bpb_m = r["test_bpb"]["mean"] if r["test_bpb"]["mean"] is not None else 0.0
            bpb_s = r["test_bpb"]["sd"] if r["test_bpb"]["sd"] is not None else 0.0
            bpbs.append(bpb_m)
            bpb_err.append(bpb_s)
            src.append([ds, arm, r["n"], r["test_bpt"]["mean"], r["test_bpt"]["sd"], a_m, a_s, r["test_bpb"]["mean"], r["bpb_status"]])

        b1 = axes[0].bar(x + offset, bpts, yerr=bpt_err, capsize=3, width=w, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5, label=ds_titles[ds], color=["#4C78A8" if ds_i == 0 else "#72B7B2"] * len(ARM_ORDER))
        b2 = axes[1].bar(x + offset, accs, yerr=acc_err, capsize=3, width=w, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5, label=ds_titles[ds], color=["#4C78A8" if ds_i == 0 else "#72B7B2"] * len(ARM_ORDER))
        b3 = axes[2].bar(x + offset, bpbs, yerr=bpb_err, capsize=3, width=w, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5, label=ds_titles[ds], color=["#4C78A8" if ds_i == 0 else "#72B7B2"] * len(ARM_ORDER))
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.0, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7)
        for i, rect in enumerate(b3):
            if bpbs[i] > 0:
                axes[2].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.08, f"{bpbs[i]:.2f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].set_xticks(x); axes[0].set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=8)
    axes[0].set_ylabel("Test Bits-Per-Token (stream-dependent)")
    axes[0].set_title("A. Per-Token BPT (Not Cross-Stream Comparable)")
    axes[0].legend(loc="upper left")

    axes[1].set_xticks(x); axes[1].set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=8)
    axes[1].set_ylabel("Next-Token / Joint-Atom Top-1 Accuracy (%)")
    axes[1].set_title("B. Next-Token Top-1 Prediction Accuracy")
    axes[1].set_ylim(0, 85)

    axes[2].set_xticks(x); axes[2].set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=8)
    axes[2].set_ylabel("Lossless Test Bits-Per-UTF-8-Byte (BPB)")
    axes[2].set_title("C. Valid Lossless BPB (Byte & BPE Only)")
    axes[2].set_ylim(0, 4.2)
    for i in [2, 3, 4]:
        axes[2].text(i, 0.35, "NOT\nCOMP.", ha="center", va="bottom", fontsize=7.5, color="#B00020", fontweight="bold")

    fig.suptitle("Phase 6 Confirmatory Held-Out Results (n=5 seeds/cell, identical 3.16M Transformer backbone)", fontsize=12, fontweight="bold", y=1.02)
    save_fig(fig, "Fig4_Phase6_LM_Performance_GSM8K_and_Stdlib", ["dataset", "arm", "n", "test_bpt_mean", "test_bpt_sd", "top1_acc_pct_mean", "top1_acc_pct_sd", "test_bpb_mean", "bpb_status"], src)


def fig5_gap_and_throughput(agg_p6: list[dict]) -> None:
    datasets = ["gsm8k_main", "cpython_stdlib"]
    ds_titles = {"gsm8k_main": "GSM8K", "cpython_stdlib": "CPython Stdlib"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(ARM_ORDER))
    w = 0.36
    src = []

    for ds_i, ds in enumerate(datasets):
        offset = (ds_i - 0.5) * w
        hatch = None if ds_i == 0 else "//"
        gaps, gap_err, tps, tps_err = [], [], [], []
        for arm in ARM_ORDER:
            r = next(row for row in agg_p6 if row["dataset"] == ds and row["arm"] == arm)
            gaps.append(r["overfit_gap_nats"]["mean"])
            gap_err.append(r["overfit_gap_nats"]["sd"])
            tps.append(r["tokens_per_sec"]["mean"] / 1000.0)
            tps_err.append(r["tokens_per_sec"]["sd"] / 1000.0)
            src.append([ds, arm, r["overfit_gap_nats"]["mean"], r["overfit_gap_nats"]["sd"], r["tokens_per_sec"]["mean"], r["train_seconds"]["mean"]])
        axes[0].bar(x + offset, gaps, yerr=gap_err, capsize=3, width=w, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5, label=ds_titles[ds], color=["#4C78A8" if ds_i == 0 else "#72B7B2"] * len(ARM_ORDER))
        axes[1].bar(x + offset, tps, yerr=tps_err, capsize=3, width=w, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5, label=ds_titles[ds], color=["#4C78A8" if ds_i == 0 else "#72B7B2"] * len(ARM_ORDER))

    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=8)
    axes[0].set_ylabel("Overfit Gap: Test − Train NLL (nats/token)")
    axes[0].set_title("A. Generalization Gap (Zero Collapse vs. Phase 5)")
    axes[0].legend(loc="upper left")

    axes[1].set_xticks(x); axes[1].set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=8)
    axes[1].set_ylabel("Training Throughput (k tokens / sec)")
    axes[1].set_title("B. Training Throughput on RTX 3050 6GB")

    fig.suptitle("Phase 6 Generalization Stability & Training Throughput (Matched 3.16M Backbone)", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "Fig5_Generalization_Gap_and_Throughput", ["dataset", "arm", "overfit_gap_mean", "overfit_gap_sd", "tokens_per_sec_mean", "train_seconds_mean"], src)


def fig6_renyi_and_bpe_pareto(renyi_data: dict, tok_rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    src = []

    tpb_lookup = {
        (r["dataset"], r["arm"]): r["tokens_per_utf8_byte"]
        for r in tok_rows
        if r.get("split") == "test"
    }

    # Panel A: Renyi Efficiency (alpha=2.5) vs Tokens/UTF-8 Byte
    arm_rows = [r for r in renyi_data.get("cached_arms", []) if r["dataset"] in ("gsm8k_main", "cpython_stdlib")]
    markers = {"gsm8k_main": "o", "cpython_stdlib": "s"}
    ds_labels = {"gsm8k_main": "GSM8K", "cpython_stdlib": "CPython Stdlib"}
    offsets = {
        ("gsm8k_main", "BYTE_260"): (-55, 8),
        ("cpython_stdlib", "BYTE_260"): (-62, -14),
        ("gsm8k_main", "BPE_2K"): (8, -12),
        ("cpython_stdlib", "BPE_2K"): (8, 6),
        ("gsm8k_main", "RTF_FLAT"): (8, 4),
        ("cpython_stdlib", "RTF_FLAT"): (8, 5),
        ("gsm8k_main", "RTF_FACTORED"): (8, -10),
        ("cpython_stdlib", "RTF_FACTORED"): (8, -10),
        ("gsm8k_main", "NRTF_CLEANROOM"): (8, 4),
        ("cpython_stdlib", "NRTF_CLEANROOM"): (8, 4),
    }
    for r in arm_rows:
        arm = r["arm"]
        ds = r["dataset"]
        tinfo = r["test_info"]
        tpb_key = "RTF_FLAT" if arm == "RTF_FACTORED" else arm
        x_val = tpb_lookup.get((ds, tpb_key))
        y_val = tinfo.get("renyi_efficiency_2_5")
        if x_val is None or y_val is None:
            continue
        axes[0].scatter(
            x_val, y_val,
            color=COLORS.get(arm, "#333333"),
            marker=markers[ds],
            s=85, edgecolor="black", linewidth=0.7, zorder=4,
        )
        dx, dy = offsets.get((ds, arm), (6, 4))
        axes[0].annotate(
            f"{ARM_SHORT[arm].splitlines()[0]} ({ds_labels[ds][:4]})",
            (x_val, y_val), textcoords="offset points", xytext=(dx, dy), fontsize=7.5,
        )
        src.append([
            "arm_tradeoff", ds, arm, r["vocab_size_effective"],
            x_val, y_val, tinfo.get("vocab_utilization_pct"), tinfo.get("singleton_types_pct_of_observed"),
        ])

    # Manual legend markers for datasets
    from matplotlib.lines import Line2D
    ds_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=7, label="GSM8K (Math)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=7, label="CPython Stdlib (Code)"),
    ]
    axes[0].legend(handles=ds_handles, loc="upper left", fontsize=8, frameon=True)
    axes[0].set_xlim(0.0, 1.12)
    axes[0].set_ylim(0.0, 0.78)
    axes[0].set_xlabel("Tokens per UTF-8 Byte (lower = higher sequence compression)")
    axes[0].set_ylabel("Renyi Efficiency (alpha = 2.5, higher = more balanced)")
    axes[0].set_title("A. Compression vs. Frequency Balance (Renyi alpha=2.5)")
    axes[0].grid(True, linestyle=":", alpha=0.45)

    # Panel B: BPE Vocab Sweep (512..16384) Pareto
    sweep = renyi_data.get("bpe_vocab_sweep", [])
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    for ds, ls, col_tpb, col_util in [
        ("gsm8k_main", "-", "#4C78A8", "#F58518"),
        ("cpython_stdlib", "--", "#2B5B84", "#E45756"),
    ]:
        sub = sorted([r for r in sweep if r["dataset"] == ds], key=lambda x: x["actual_vocab"])
        vs = [r["actual_vocab"] for r in sub]
        tpb = [r["tokens_per_utf8_byte"] for r in sub]
        util = [r["vocab_utilization_pct"] for r in sub]
        axes[1].plot(vs, tpb, marker="o", linestyle=ls, color=col_tpb, linewidth=1.8, label=f"{ds_labels[ds]}: Tok/Byte")
        ax2.plot(vs, util, marker="^", linestyle=ls, color=col_util, linewidth=1.6, label=f"{ds_labels[ds]}: Vocab Util %")
        for r in sub:
            src.append(["bpe_sweep", ds, r["arm"], r["actual_vocab"], r["tokens_per_utf8_byte"], r["renyi_efficiency_2_5"], r["vocab_utilization_pct"], None])

    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([512, 2048, 8192, 16384])
    axes[1].set_xticklabels(["512", "2048\n(P6 Ref)", "8192", "16384"])
    axes[1].set_xlabel("BPE Vocabulary Size (log2 scale)")
    axes[1].set_ylabel("Tokens per UTF-8 Byte", color="#4C78A8")
    ax2.set_ylabel("Test Vocab Utilization (%)", color="#E45756")
    axes[1].set_title("B. BPE Vocab Sweep: 2048 Near Utilization Peak (~90%)")
    axes[1].grid(True, linestyle=":", alpha=0.45)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, frameon=True)

    fig.suptitle("Information-Theoretic Token Efficiency & Vocabulary Utilization Pareto", fontsize=12, fontweight="bold", y=1.02)
    save_fig(
        fig,
        "Fig6_Renyi_Efficiency_and_BPE_Pareto",
        ["panel", "dataset", "arm", "vocab_size", "tokens_per_utf8_byte", "renyi_efficiency_2_5", "vocab_utilization_pct", "singleton_pct"],
        src,
    )


def fig7_cpu_scaling_toyc_style(scale_data: dict) -> None:
    rows = scale_data.get("rows", [])
    datasets = ["gsm8k_main", "cpython_stdlib"]
    ds_titles = {"gsm8k_main": "GSM8K (Math, MIT)", "cpython_stdlib": "CPython Stdlib (Code, PSFL)"}
    arms_plot = [
        ("BYTE_260", "Byte-260 (loop)", "#59A14F", "-", "o"),
        ("BPE_2K", "BPE-2K (single loop)", "#4C78A8", "--", "s"),
        ("BPE_2K_BATCH", "BPE-2K (Rust batch)", "#1F4E78", "-", "^"),
        ("RTF_FLAT", "RTF Flat 0.2.1 (baseline)", "#F58518", "-", "D"),
        ("RTF_FACTORED", "RTF Factored", "#E45756", ":", "v"),
        ("NRTF_CLEANROOM", "NRTF Proto* (loop)", "#B279A2", "-.", "P"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    src = []

    for r_i, ds in enumerate(datasets):
        sub_ds = [r for r in rows if r["dataset"] == ds]
        for arm_id, label, col, ls, mk in arms_plot:
            pts = sorted([r for r in sub_ds if r["arm"] == arm_id], key=lambda x: x["batch_size_docs"])
            if not pts:
                continue
            ns = [p["batch_size_docs"] for p in pts]
            mbs = [p["throughput_mb_s"] for p in pts]
            sds = [p["sd_ms"] for p in pts]
            spds = [p["speedup_vs_rtf_flat"] for p in pts]

            axes[r_i, 0].plot(ns, mbs, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes[r_i, 1].plot(ns, sds, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes[r_i, 2].plot(ns, spds, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            for p in pts:
                src.append([
                    ds, p["batch_size_docs"], p["batch_utf8_bytes"], arm_id, p["mode"],
                    p["mean_ms"], p["sd_ms"], p["throughput_mb_s"], p["tokens_per_s"], p["speedup_vs_rtf_flat"],
                ])

        axes[r_i, 0].set_xscale("log")
        axes[r_i, 0].set_yscale("log")
        axes[r_i, 1].set_xscale("log")
        axes[r_i, 1].set_yscale("log")
        axes[r_i, 2].set_xscale("log")
        axes[r_i, 2].set_yscale("log")
        axes[r_i, 2].axhline(1.0, color="#F58518", linestyle="--", linewidth=1.1, alpha=0.85)

        axes[r_i, 0].set_ylabel(f"{ds_titles[ds]}\nThroughput (MB/s, log)")
        axes[r_i, 1].set_ylabel("Timing Std Dev std_total (ms, log)")
        axes[r_i, 2].set_ylabel("Speedup vs. RTF Flat 0.2.1 (x, log)")
        for c_i in range(3):
            axes[r_i, c_i].grid(True, which="both", linestyle=":", alpha=0.4)

    axes[0, 0].set_title("A. Encode Throughput Scaling (N = 1..500 docs)")
    axes[0, 1].set_title("B. Batch Timing Variance (repeat = 10)")
    axes[0, 2].set_title("C. Relative Speedup (1x = RTF Flat Parity)")
    for c_i in range(3):
        axes[1, c_i].set_xlabel("Batch Size N (documents, log scale)")
    axes[0, 0].legend(loc="best", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Toyc-Style CPU Tokenizer Scaling, Variance & Speedup Benchmark (repeat=10, Single vs. Batch)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    save_fig(
        fig,
        "Fig7_CPU_Scaling_Variance_and_Speedup",
        ["dataset", "batch_size_docs", "batch_utf8_bytes", "arm", "mode", "mean_ms", "sd_ms", "throughput_mb_s", "tokens_per_s", "speedup_vs_rtf_flat"],
        src,
    )


def fig8_val_learning_curves() -> None:
    runs_dir = P6 / "runs"
    per_cell: dict[tuple[str, str], dict[int, list[float]]] = {}
    for rp in sorted(runs_dir.glob("*/result.json")):
        r = json.loads(rp.read_text(encoding="utf-8"))
        if r.get("status") != "COMPLETED":
            continue
        ds, arm = r["dataset"], r["arm"]
        cell = per_cell.setdefault((ds, arm), {})
        cell.setdefault(0, []).append(r["init"]["step0_val_loss_nats"])
        lp = rp.parent / "losses.jsonl"
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "val_loss" in rec and rec["val_loss"] is not None:
                    cell.setdefault(int(rec["step"]), []).append(float(rec["val_loss"]))

    if not per_cell:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), sharey=False)
    ds_titles = {"gsm8k_main": "GSM8K (Math, MIT)", "cpython_stdlib": "CPython Stdlib (Code, PSFL)"}
    src = []

    for ds_i, ds in enumerate(["gsm8k_main", "cpython_stdlib"]):
        for arm in ARM_ORDER:
            cell = per_cell.get((ds, arm))
            if not cell:
                continue
            steps = sorted(cell.keys())
            means = [float(np.mean(cell[s])) for s in steps]
            sds = [float(np.std(cell[s], ddof=1)) if len(cell[s]) > 1 else 0.0 for s in steps]
            lo = [m - sd for m, sd in zip(means, sds)]
            hi = [m + sd for m, sd in zip(means, sds)]
            col = COLORS[arm]
            lbl = ARM_SHORT[arm].replace("\n", " ")
            axes[ds_i].plot(steps, means, marker="o", markersize=4, linewidth=1.8, color=col, label=lbl)
            axes[ds_i].fill_between(steps, lo, hi, color=col, alpha=0.14)
            for s, m, sd in zip(steps, means, sds):
                src.append([ds, arm, s, len(cell[s]), m, sd])
        axes[ds_i].set_xlabel("Optimizer Step (eval_every = 100)")
        axes[ds_i].set_ylabel("Validation Cross-Entropy Loss (nats/token)")
        axes[ds_i].set_title(ds_titles[ds])
        axes[ds_i].grid(True, linestyle=":", alpha=0.45)
        axes[ds_i].legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Phase 6 Held-Out Validation Loss Trajectories (Steps 0-600, Mean +/- SD across 5 Seeds)", fontsize=12, fontweight="bold", y=1.02)
    save_fig(
        fig,
        "Fig8_Validation_Loss_Learning_Curves",
        ["dataset", "arm", "step", "n_seeds", "val_loss_mean_nats", "val_loss_sd_nats"],
        src,
    )


def fig9_architecture_pipeline() -> None:
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    boxes = [
        (2, 22, 18, 14, "#E8F1FA", "#2B5B84", "1. Leak-Free Corpora\n- GSM8K (MIT)\n- CPython 3.12 Stdlib (PSFL)\n  690 files, 0 path overlap\n- MBPP Stress (CC-BY-4.0)"),
        (24, 22, 21, 14, "#EEF7EE", "#38761D", "2. 5 Tokenizer Arms\n- BYTE_260 (lossless ref)\n- BPE_2K (lossless ref)\n- RTF_FLAT (0.2.1 atoms)\n- RTF_FACTORED [T,R,V]\n- NRTF Proto* (Non-Canon.)"),
        (49, 22, 22, 14, "#FFF4E5", "#B45309", "3. Controlled LM + Init Gate\n- Fixed 3.16M backbone\n- Tied emb + GPT-2 init\n  N(0, 0.02) / sqrt(2N)\n- 10/10 CPU Gate PASS:\n  Step-0 CE ~= ln(V)"),
        (75, 22, 23, 14, "#F3E8FF", "#6B21A8", "4. Confirmatory Execution\n- 50 GPU runs (5x2x5 seeds)\n- 600 steps, AdamW, cos LR\n- Paired stats + Holm corr.\n- Strict BPB guardrails\n- SVG + 300DPI PNG + CSV"),
        (16, 4, 32, 11, "#FCE8E6", "#991B1B", "Intrinsic & Contract Suite (CPU)\n- Tokens/Byte, Vocab Utilization, Renyi (a=2.5)\n- OOV%, V01-V05, RTF-SER-01 Round-Trip\n- Toyc-Style Scaling (N=1..500, repeat=10)"),
        (54, 4, 34, 11, "#E6FFFA", "#0F766E", "Verified Publication Bundle\n- Locked Prereg SHA-256 (334b1935...)\n- Phase 3..5B Consolidated + A0 BPB Fix\n- Reproducible Code + MANIFEST.sha256"),
    ]

    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#111111", linespacing=1.32)

    arrows = [
        ((20.8, 29), (23.2, 29)),
        ((45.8, 29), (48.2, 29)),
        ((71.8, 29), (74.2, 29)),
        ((34.5, 21.2), (32.0, 15.8)),
        ((86.5, 21.2), (71.0, 15.8)),
        ((48.8, 9.5), (53.2, 9.5)),
    ]
    for p0, p1 in arrows:
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.6))

    fig.suptitle("TBAF Phase 6 Confirmatory Tokenizer Validation Architecture & Verification Pipeline", fontsize=12.5, fontweight="bold", y=0.98)
    save_fig(
        fig,
        "Fig9_Phase6_Pipeline_and_Architecture",
        ["stage", "description"],
        [[b[6].splitlines()[0], b[6].replace("\n", " | ")] for b in boxes],
    )


def main() -> None:
    tok_p = P6 / "results/tokenizer_benchmark_results.json"
    renyi_p = P6 / "results/intrinsic_metrics_and_renyi.json"
    scale_p = P6 / "results/toyc_scaling_benchmark.json"
    agg_p = P6 / "results/phase6_aggregate_stats.json"

    generated = []
    tok_rows = []
    if tok_p.exists():
        tok_data = json.loads(tok_p.read_text(encoding="utf-8"))
        tok_rows = tok_data["rows"]
        fig1_tokenizer_compression(tok_rows)
        fig2_oov_and_roundtrip(tok_rows)
        generated.extend(["Fig1", "Fig2"])
    if renyi_p.exists() and tok_rows:
        renyi_data = json.loads(renyi_p.read_text(encoding="utf-8"))
        fig6_renyi_and_bpe_pareto(renyi_data, tok_rows)
        generated.append("Fig6")
    if scale_p.exists():
        scale_data = json.loads(scale_p.read_text(encoding="utf-8"))
        fig7_cpu_scaling_toyc_style(scale_data)
        generated.append("Fig7")
    if agg_p.exists():
        agg_p6 = json.loads(agg_p.read_text(encoding="utf-8"))
        fig3_init_comparison(agg_p6)
        fig4_phase6_lm_performance(agg_p6)
        fig5_gap_and_throughput(agg_p6)
        fig8_val_learning_curves()
        generated.extend(["Fig3", "Fig4", "Fig5", "Fig8"])
    fig9_architecture_pipeline()
    generated.append("Fig9")
    print("Generated figures (SVG + 300DPI PNG + Source CSV):", ", ".join(generated), "in", P6 / "figures")


if __name__ == "__main__":
    main()
