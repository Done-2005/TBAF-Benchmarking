"""Generate Publication Figures (SVG + 300 DPI PNG + Source CSV) for Phase 6 Remediation.

Produces 6 figures directly matching remediation audit & owner authorization specs:
1. RemFig1_Structural_vs_Content_Accuracy: Decomposes misleading Overall Acc vs Structural T/R Acc vs Value-Known Content Acc.
2. RemFig2_Subset_Artifact_and_True_Overfit_Gap: Original alphabetical [:250] overfit gap vs Representative SHA-256 subset gap.
3. RemFig3_RTF_Factored_V1_vs_V2_ChainRule: RTF_FLAT vs V1 (3-head <none> sum) vs V2 (Chain-Rule Partition + Masked Active-Head).
4. RemFig4_Matched_Exposure_and_Param_Budget: Track E2 (2.0-epoch matched corpus exposure) & Track E3 (7.1M parameter-matched BPE_2K).
5. RemFig5_Remediated_CPU_Scaling_Idle: Clean idle-host CPU Encode Throughput, Timing SD, and Speedup (N=1..500, repeat=10).
6. RemFig6_Remediated_CPU_Decode_Benchmark: Dedicated CPU Decode Throughput (MB/s), Decode SD, and Encode/Decode Parity.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WS = Path(r"<workspace>")
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def get_footer() -> str:
    cp = REM / "results/remediated_cpu_scaling.json"
    if cp.exists():
        hw = json.loads(cp.read_text(encoding="utf-8")).get("hardware_start", {})
        cpu = hw.get("cpu_name", "13th Gen Intel Core i5-13420H")
        ram = hw.get("ram_total_gb", "15.71")
        bg = hw.get("bg_cpu_pct", "?")
        return f"Idle Host — CPU: {cpu} | RAM: {ram} GB | Init BG CPU: {bg}% | GPU: RTX 3050 6GB | TBAF Phase 6 Scientific Remediation"
    return "GPU: NVIDIA GeForce RTX 3050 6GB | TBAF Phase 6 Scientific Remediation"


def save_fig(fig, name: str, headers: list[str], rows: list[list]) -> None:
    fdir = REM / "figures"
    for sub in ["SVG", "PNG_300DPI", "Source_Data"]:
        (fdir / sub).mkdir(parents=True, exist_ok=True)
    fig.text(0.5, -0.02, get_footer(), ha="center", va="top", fontsize=7.5, color="#555555", style="italic")
    fig.savefig(fdir / "SVG" / f"{name}.svg", bbox_inches="tight")
    fig.savefig(fdir / "PNG_300DPI" / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (fdir / "Source_Data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def rem_fig1_structural_vs_content(stats_data: dict) -> None:
    orig = stats_data["re_evaluated_original_cells"]
    newg = stats_data["new_remediation_gpu_groups"]
    arms = ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "RTF_FACTORED_V2", "NRTF_CLEANROOM"]
    labels = ["Byte-260", "BPE-2K", "RTF Flat\n(0.2.1)", "RTF Fact.\n(V1 Orig)", "RTF Fact.\n(V2 Chain)", "NRTF Proto*"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), sharey=True)
    src = []
    x = np.arange(len(arms))
    w = 0.26

    for ds_i, (ds, ttl) in enumerate([("gsm8k_main", "GSM8K (Math, MIT)"), ("cpython_stdlib", "CPython Stdlib (Code, PSFL)")]):
        ov_m, ov_s, st_m, st_s, vk_m, vk_s = [], [], [], [], [], []
        for arm in arms:
            if arm == "RTF_FACTORED_V2":
                row = next(g for g in newg if g["track"] == "E1" and g["dataset"] == ds)
            else:
                row = next(g for g in orig if g["dataset"] == ds and g["arm"] == arm)
            ov = row["overall_top1_acc"]
            st = row["structural_top1_acc"]
            vk = row["value_known_acc"]
            ov_m.append((ov["mean"] or 0.0) * 100.0)
            ov_s.append((ov["sd"] or 0.0) * 100.0)
            st_m.append((st["mean"] or 0.0) * 100.0 if st["mean"] is not None else 0.0)
            st_s.append((st["sd"] or 0.0) * 100.0 if st["sd"] is not None else 0.0)
            vk_m.append((vk["mean"] or 0.0) * 100.0)
            vk_s.append((vk["sd"] or 0.0) * 100.0)
            src.append([ds, arm, ov["mean"], st["mean"], vk["mean"], row.get("structural_share", 0.5 if "RTF" in arm else 0.0)])

        b1 = axes[ds_i].bar(x - w, ov_m, yerr=ov_s, capsize=2.5, width=w, color="#9CA3AF", edgecolor="black", linewidth=0.5, label="Overall Acc (incl. T/R tags)")
        b2 = axes[ds_i].bar(x, st_m, yerr=st_s, capsize=2.5, width=w, color="#F58518", alpha=0.85, edgecolor="black", linewidth=0.5, label="Structural T/R Tag Acc (RTF only)")
        b3 = axes[ds_i].bar(x + w, vk_m, yerr=vk_s, capsize=2.5, width=w, color="#2563EB", edgecolor="black", linewidth=0.5, label="Value-Known Content Acc (fair)")

        for i in range(len(arms)):
            axes[ds_i].text(x[i] - w, ov_m[i] + 1.2, f"{ov_m[i]:.1f}", ha="center", va="bottom", fontsize=6.8)
            if st_m[i] > 0:
                axes[ds_i].text(x[i], st_m[i] + 1.2, f"{st_m[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#9A3412")
            axes[ds_i].text(x[i] + w, vk_m[i] + 1.2, f"{vk_m[i]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1E40AF")

        axes[ds_i].set_xticks(x)
        axes[ds_i].set_xticklabels(labels, fontsize=8)
        axes[ds_i].set_title(ttl)
        axes[ds_i].set_ylim(0, 96)
        axes[ds_i].grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[0].set_ylabel("Next-Token Prediction Accuracy (%)")
    axes[0].legend(loc="upper left", fontsize=7.8, frameon=True)
    fig.suptitle("Issue 1 Remediation: Decomposing RTF Structural-Tag Inflation (50% T/R Tags) vs. True Content Accuracy", fontsize=12, fontweight="bold", y=1.02)
    save_fig(fig, "RemFig1_Structural_vs_Content_Accuracy", ["dataset", "arm", "overall_acc", "structural_acc", "value_known_acc", "structural_share"], src)


def rem_fig2_subset_gap(stats_data: dict) -> None:
    orig = stats_data["re_evaluated_original_cells"]
    arms = ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]
    short = ["Byte-260", "BPE-2K", "RTF Flat", "RTF Fact. V1", "NRTF Proto*"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(arms))
    w = 0.36
    src = []
    for ds_i, (ds, ttl) in enumerate([("gsm8k_main", "GSM8K (Math, MIT)"), ("cpython_stdlib", "CPython Stdlib (Path-Sorted [:250] Bias)")]):
        o_m, o_s, r_m, r_s = [], [], [], []
        for arm in arms:
            row = next(g for g in orig if g["dataset"] == ds and g["arm"] == arm)
            oa = row["original_overfit_gap_alpha"]
            ra = row["remediated_overfit_gap_rep"]
            o_m.append(oa["mean"]); o_s.append(oa["sd"])
            r_m.append(ra["mean"]); r_s.append(ra["sd"])
            src.append([ds, arm, oa["mean"], oa["sd"], ra["mean"], ra["sd"]])
        axes[ds_i].bar(x - w / 2, o_m, yerr=o_s, capsize=3, width=w, color="#DC2626", alpha=0.75, edgecolor="black", linewidth=0.5, label="Original train[:250] Slice")
        axes[ds_i].bar(x + w / 2, r_m, yerr=r_s, capsize=3, width=w, color="#059669", alpha=0.85, edgecolor="black", linewidth=0.5, label="Remediated SHA-256 Rep. Subset")
        axes[ds_i].axhline(0.0, color="black", linewidth=0.9)
        axes[ds_i].set_xticks(x)
        axes[ds_i].set_xticklabels(short, fontsize=8.5)
        axes[ds_i].set_title(ttl)
        axes[ds_i].set_ylabel("Overfit Gap: Test - Train Subset NLL (nats/tok)")
        axes[ds_i].grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle("Issue 4 Remediation: Eliminating Alphabetical CPython Subset Artifact (-0.310 nats) via SHA-256 Representative Sampling", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "RemFig2_Subset_Artifact_and_True_Overfit_Gap", ["dataset", "arm", "orig_gap_mean", "orig_gap_sd", "remed_gap_mean", "remed_gap_sd"], src)


def rem_fig3_factored_v1_v2(stats_data: dict) -> None:
    orig = stats_data["re_evaluated_original_cells"]
    newg = stats_data["new_remediation_gpu_groups"]
    p6_agg = json.loads((WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/results/phase6_aggregate_stats.json").read_text(encoding="utf-8"))

    arms = ["RTF_FLAT", "RTF_FACTORED", "RTF_FACTORED_V2"]
    lbls = ["RTF Flat\n(1-head)", "RTF Factored V1\n(3-head <none>\nsum)", "RTF Factored V2\n(Chain-Rule\nMasked)"]
    cols = ["#F58518", "#E45756", "#0D9488"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    x = np.arange(len(arms))
    w = 0.35
    src = []

    for ds_i, (ds, ttl, hatch) in enumerate([("gsm8k_main", "GSM8K", None), ("cpython_stdlib", "CPython Stdlib", "//")]):
        s0s, bpts, vk_accs = [], [], []
        for arm in arms:
            if arm == "RTF_FACTORED_V2":
                r = next(g for g in newg if g["track"] == "E1" and g["dataset"] == ds)
                s0 = r["step0_val_loss_nats"]["mean"]
            else:
                r = next(g for g in orig if g["dataset"] == ds and g["arm"] == arm)
                p6r = next(g for g in p6_agg if g["dataset"] == ds and g["arm"] == arm)
                s0 = p6r["step0_val_loss_nats"]["mean"]
            bpt = r["overall_bpt"]["mean"]
            vk = r["value_known_acc"]["mean"] * 100.0
            s0s.append(s0); bpts.append(bpt); vk_accs.append(vk)
            src.append([ds, arm, s0, bpt, vk, r["value_known_nll"]["mean"], r["params"].get("total_trainable_params", r["params"].get("total_params"))])
        off = (ds_i - 0.5) * w
        b1 = axes[0].bar(x + off, s0s, width=w, hatch=hatch, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, label=ttl)
        b2 = axes[1].bar(x + off, bpts, width=w, hatch=hatch, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, label=ttl)
        b3 = axes[2].bar(x + off, vk_accs, width=w, hatch=hatch, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, label=ttl)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.3, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.08, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
        for rect in b3:
            axes[2].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)

    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[0].set_ylabel("Step-0 Validation Loss (nats)"); axes[0].set_title("A. Step-0 Entropy Normalization"); axes[0].set_ylim(0, 19.5)
    axes[1].set_ylabel("Held-Out Test BPT (same RTF stream)"); axes[1].set_title("B. Test BPT (lower = tighter density)"); axes[1].set_ylim(0, 4.6)
    axes[2].set_ylabel("Value-Known Content Accuracy (%)"); axes[2].set_title("C. True Value-Known Acc"); axes[2].set_ylim(0, 42)
    axes[0].legend(loc="upper left")
    fig.suptitle("Issue 6 Remediation: Removing V1 <none> Cross-Entropy Waste via Chain-Rule Masked RTF_FACTORED_V2", fontsize=12, fontweight="bold", y=1.02)
    save_fig(fig, "RemFig3_RTF_Factored_V1_vs_V2_ChainRule", ["dataset", "arm", "step0_val_loss", "test_bpt", "value_known_acc_pct", "value_known_nll", "total_params"], src)


def rem_fig4_exposure_and_params(stats_data: dict) -> None:
    orig = stats_data["re_evaluated_original_cells"]
    newg = stats_data["new_remediation_gpu_groups"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    src = []

    # Panel A: E2 Matched 2.0-epoch GSM8K vs 600-step
    arms_e2 = ["BYTE_260", "BPE_2K", "RTF_FLAT", "NRTF_CLEANROOM"]
    x = np.arange(len(arms_e2))
    w = 0.35
    v600, ve2 = [], []
    for arm in arms_e2:
        r6 = next(g for g in orig if g["dataset"] == "gsm8k_main" and g["arm"] == arm)
        r2 = next(g for g in newg if g["track"] == "E2" and g["arm"] == arm)
        vk6 = r6["value_known_acc"]["mean"] * 100.0
        vk2 = r2["value_known_acc"]["mean"] * 100.0
        v600.append(vk6); ve2.append(vk2)
        src.append(["E2_exposure", arm, r6["train_corpus_epochs_mean"], vk6, r2["train_corpus_epochs_mean"], vk2, r2["test_bpb"]["mean"]])
    b1 = axes[0].bar(x - w / 2, v600, width=w, color="#64748B", edgecolor="black", linewidth=0.5, label="Orig 600 Steps (1.08-2.82 ep)")
    b2 = axes[0].bar(x + w / 2, ve2, width=w, color="#2563EB", edgecolor="black", linewidth=0.5, label="Matched 2.0 Epochs (421-1104 steps)")
    for rect in b1:
        axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Byte-260", "BPE-2K", "RTF Flat", "NRTF Proto*"])
    axes[0].set_ylabel("Value-Known Content Top-1 Accuracy (%)")
    axes[0].set_title("A. GSM8K: Fixed 600 Steps vs. Equalized 2.0 Corpus Epochs")
    axes[0].set_ylim(0, 52)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel B: E3 Total-Parameter-Matched BPE_2K_CAP_7M (7.11M vs 3.75M vs RTF_FLAT 7.09M)
    e3_items = [
        ("BPE_2K\n(3.75M, 600st)", next(g for g in orig if g["dataset"] == "gsm8k_main" and g["arm"] == "BPE_2K")),
        ("BPE_2K_CAP_7M\n(7.11M, 600st)", next(g for g in newg if g["track"] == "E3" and g["max_steps"] == 600)),
        ("BPE_2K_CAP_7M\n(7.11M, 2.0ep)", next(g for g in newg if g["track"] == "E3" and g["max_steps"] == 484)),
        ("RTF_FLAT\n(7.09M, 600st)", next(g for g in orig if g["dataset"] == "gsm8k_main" and g["arm"] == "RTF_FLAT")),
    ]
    x2 = np.arange(len(e3_items))
    vks = [r["value_known_acc"]["mean"] * 100.0 for _, r in e3_items]
    bpbs = [r["test_bpb"]["mean"] or 0.0 for _, r in e3_items]
    cols2 = ["#4C78A8", "#1D4ED8", "#0284C7", "#F58518"]
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    b_vk = axes[1].bar(x2 - 0.17, vks, width=0.33, color=cols2, edgecolor="black", linewidth=0.5, label="Value-Known Acc (%)")
    b_bpb = ax2.bar(x2 + 0.17, bpbs, width=0.33, hatch="//", color="#CBD5E1", edgecolor="black", linewidth=0.5, label="Valid Lossless BPB")
    for rect in b_vk:
        axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
    for i, rect in enumerate(b_bpb):
        if bpbs[i] > 0:
            ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.05, f"{bpbs[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        else:
            ax2.text(rect.get_x() + rect.get_width() / 2, 0.15, "NOT\nCOMP.", ha="center", va="bottom", fontsize=6.8, color="#B00020", fontweight="bold")
    for lbl, r in e3_items:
        src.append(["E3_param_match", lbl.replace("\n", " "), r["params"].get("total_trainable_params", r["params"].get("total_params")), r["value_known_acc"]["mean"] * 100.0, None, None, r["test_bpb"]["mean"]])
    axes[1].set_xticks(x2); axes[1].set_xticklabels([l for l, _ in e3_items], fontsize=8)
    axes[1].set_ylabel("Value-Known Content Accuracy (%)")
    ax2.set_ylabel("Valid Lossless Test BPB (lower = better)")
    axes[1].set_ylim(0, 44); ax2.set_ylim(0, 2.5)
    axes[1].set_title("B. Matching RTF's ~7.1M Total Params Improves BPE_2K Further")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.suptitle("Issue 3 Remediation: Equalizing Corpus Exposure (2.0 Epochs) & Total Parameter Capacity (~7.1M)", fontsize=12, fontweight="bold", y=1.02)
    save_fig(fig, "RemFig4_Matched_Exposure_and_Param_Budget", ["panel", "arm", "metric1", "val1", "metric2", "val2", "bpb"], src)


def rem_fig5_6_cpu_clean(cpu_data: dict) -> None:
    rows = cpu_data["rows"]
    arms_plot = [
        ("BYTE_260", "Byte-260 (loop)", "#59A14F", "-", "o"),
        ("BPE_2K", "BPE-2K (single)", "#4C78A8", "--", "s"),
        ("BPE_2K_BATCH", "BPE-2K (Rust batch)", "#1F4E78", "-", "^"),
        ("RTF_FLAT", "RTF Flat 0.2.1", "#F58518", "-", "D"),
        ("RTF_FACTORED", "RTF Factored", "#E45756", ":", "v"),
        ("NRTF_CLEANROOM", "NRTF Proto*", "#B279A2", "-.", "P"),
    ]
    ds_titles = {"gsm8k_main": "GSM8K (Math, MIT)", "cpython_stdlib": "CPython Stdlib (Code, PSFL)"}

    # RemFig5: Idle CPU ENCODE
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    src = []
    for r_i, ds in enumerate(["gsm8k_main", "cpython_stdlib"]):
        sub = [r for r in rows if r["dataset"] == ds]
        for arm_id, label, col, ls, mk in arms_plot:
            pts = sorted([r for r in sub if r["arm"] == arm_id], key=lambda x: x["batch_size_docs"])
            ns = [p["batch_size_docs"] for p in pts]
            axes[r_i, 0].plot(ns, [p["encode_mb_s"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes[r_i, 1].plot(ns, [p["encode_sd_ms"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes[r_i, 2].plot(ns, [p["encode_speedup_vs_rtf"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            for p in pts:
                src.append([ds, p["batch_size_docs"], arm_id, p["encode_mean_ms"], p["encode_sd_ms"], p["encode_median_ms"], p["encode_mb_s"], p["encode_speedup_vs_rtf"]])
        for c_i in range(3):
            axes[r_i, c_i].set_xscale("log"); axes[r_i, c_i].set_yscale("log"); axes[r_i, c_i].grid(True, which="both", linestyle=":", alpha=0.4)
        axes[r_i, 2].axhline(1.0, color="#F58518", linestyle="--", linewidth=1.0)
        axes[r_i, 0].set_ylabel(f"{ds_titles[ds]}\nEncode Throughput (MB/s)")
        axes[r_i, 1].set_ylabel("Encode SD (ms)")
        axes[r_i, 2].set_ylabel("Encode Speedup vs RTF (x)")
    axes[0, 0].set_title("A. Idle Encode Throughput (N=1..500)")
    axes[0, 1].set_title("B. Idle Encode Variance (repeat=10)")
    axes[0, 2].set_title("C. Encode Speedup vs RTF Flat 0.2.1")
    for c_i in range(3):
        axes[1, c_i].set_xlabel("Batch Size N (docs, log scale)")
    axes[0, 0].legend(loc="best", fontsize=7.5, frameon=True)
    fig.suptitle("Issue 5 Remediation: Idle-Host Toyc-Style CPU Encode Scaling, Variance, & Speedup", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    save_fig(fig, "RemFig5_Remediated_CPU_Scaling_Idle", ["dataset", "batch_size_docs", "arm", "encode_mean_ms", "encode_sd_ms", "encode_median_ms", "encode_mb_s", "encode_speedup_vs_rtf"], src)

    # RemFig6: Idle CPU DECODE
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True)
    src2 = []
    for r_i, ds in enumerate(["gsm8k_main", "cpython_stdlib"]):
        sub = [r for r in rows if r["dataset"] == ds]
        for arm_id, label, col, ls, mk in arms_plot:
            pts = sorted([r for r in sub if r["arm"] == arm_id], key=lambda x: x["batch_size_docs"])
            ns = [p["batch_size_docs"] for p in pts]
            axes2[r_i, 0].plot(ns, [p["decode_mb_s"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes2[r_i, 1].plot(ns, [p["decode_sd_ms"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            axes2[r_i, 2].plot(ns, [p["decode_speedup_vs_rtf"] for p in pts], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=label)
            for p in pts:
                src2.append([ds, p["batch_size_docs"], arm_id, p["decode_mean_ms"], p["decode_sd_ms"], p["decode_median_ms"], p["decode_mb_s"], p["decode_speedup_vs_rtf"]])
        for c_i in range(3):
            axes2[r_i, c_i].set_xscale("log"); axes2[r_i, c_i].set_yscale("log"); axes2[r_i, c_i].grid(True, which="both", linestyle=":", alpha=0.4)
        axes2[r_i, 2].axhline(1.0, color="#F58518", linestyle="--", linewidth=1.0)
        axes2[r_i, 0].set_ylabel(f"{ds_titles[ds]}\nDecode Throughput (MB/s)")
        axes2[r_i, 1].set_ylabel("Decode SD (ms)")
        axes2[r_i, 2].set_ylabel("Decode Speedup vs RTF (x)")
    axes2[0, 0].set_title("A. Idle Decode Throughput (N=1..500)")
    axes2[0, 1].set_title("B. Idle Decode Variance (repeat=10)")
    axes2[0, 2].set_title("C. Decode Speedup vs RTF Flat 0.2.1")
    for c_i in range(3):
        axes2[1, c_i].set_xlabel("Batch Size N (docs, log scale)")
    axes2[0, 0].legend(loc="best", fontsize=7.5, frameon=True)
    fig2.suptitle("Issue 5 Remediation: Idle-Host Separate CPU Decode Scaling, Variance, & Speedup", fontsize=12.5, fontweight="bold", y=0.995)
    fig2.tight_layout(rect=[0, 0.02, 1, 0.97])
    save_fig(fig2, "RemFig6_Remediated_CPU_Decode_Benchmark", ["dataset", "batch_size_docs", "arm", "decode_mean_ms", "decode_sd_ms", "decode_median_ms", "decode_mb_s", "decode_speedup_vs_rtf"], src2)


def main() -> None:
    stats_data = json.loads((REM / "results/remediated_statistical_summary.json").read_text(encoding="utf-8"))
    cpu_data = json.loads((REM / "results/remediated_cpu_scaling.json").read_text(encoding="utf-8"))
    rem_fig1_structural_vs_content(stats_data)
    rem_fig2_subset_gap(stats_data)
    rem_fig3_factored_v1_v2(stats_data)
    rem_fig4_exposure_and_params(stats_data)
    rem_fig5_6_cpu_clean(cpu_data)
    print("Generated 6 remediation figures (SVG + 300DPI PNG + CSV) in", REM / "figures")


if __name__ == "__main__":
    main()
