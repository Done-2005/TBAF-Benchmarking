"""Render Phase 10 charts Fig01-Fig05 from their Source_Data CSVs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from phase10_plot_common import (
    SRC, DS_ORDER, DS_LABEL, DS_DOCS, ARM_ORDER_CHART, P8_ARM_ORDER, ARM_COLOR,
    ARM_SHORT, P8_ARM_XLABEL, MASTER_XLABEL, MASTER_LEGEND_LABEL,
    log_plot, wrap, save_chart,
)

CHART5_ARMS = [
    "RTF_0_2_1_ORIG", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "RTF_0_4_0_STRUCT_BF",
    "NRTF_0_1_0_PROTO", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT",
]
CHART5_LABEL = {
    "RTF_0_2_1_ORIG": "RTF 0.2.1\n(legacy lossy)",
    "RTF_0_3_0_EXACT": "RTF 0.3.0 exact",
    "RTF_0_4_0_EXACT": "RTF 0.4.0 exact",
    "RTF_0_4_0_STRUCT_BF": "RTF 0.4.0\n(struct_bf lossy diag.)",
    "NRTF_0_1_0_PROTO": "NRTF 0.1.0*\n(legacy lossy)",
    "NRTF_0_2_0_EXACT": "NRTF 0.2.0* exact",
    "NRTF_0_3_0_EXACT": "NRTF 0.3.0* exact",
}
CHART5_COLOR = {
    "RTF_0_2_1_ORIG": "#D8C2A6",
    "RTF_0_3_0_EXACT": "#F2A65A",
    "RTF_0_4_0_EXACT": "#D95F02",
    "RTF_0_4_0_STRUCT_BF": "#E6D2B5",
    "NRTF_0_1_0_PROTO": "#B7C9C3",
    "NRTF_0_2_0_EXACT": "#7CC9B8",
    "NRTF_0_3_0_EXACT": "#1B9E77",
}
CHART5_LOSSY = {"RTF_0_2_1_ORIG", "RTF_0_4_0_STRUCT_BF", "NRTF_0_1_0_PROTO"}


def render_fig01():
    csv_name = "Fig01_Master_Tokens_Per_Byte.csv"
    df = pd.read_csv(SRC / csv_name)
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.8))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.795, bottom=0.215, wspace=0.22)
    fig.suptitle("Lossless Tokenization Efficiency: Tokens per UTF-8 Byte (Phase 6-8 Evidence)", y=0.985)
    fig.text(0.5, 0.947,
             "Test split. Lower tokens/byte = fewer tokens per UTF-8 byte. Lossless tokenizers only; values are means (P6 BYTE/BPE baselines n=5; P7/P8 exact arms).",
             ha="center", va="center", fontsize=10.2, color="#333333")
    handles = []
    for a in ARM_ORDER_CHART:
        handles.append(Patch(facecolor=ARM_COLOR[a], edgecolor="#222222", linewidth=0.7,
                             hatch=("///" if a in ("BYTE_260", "BPE_2K") else ""),
                             label=MASTER_LEGEND_LABEL[a]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=6,
               frameon=False, fontsize=8.1, handlelength=1.8, columnspacing=1.0)
    for ax, ds in zip(axes, DS_ORDER):
        sub = df[df["dataset"] == ds].set_index("arm_id").reindex(ARM_ORDER_CHART)
        x = np.arange(len(ARM_ORDER_CHART))
        vals = sub["tokens_per_byte"].astype(float).values
        colors = [ARM_COLOR[a] for a in ARM_ORDER_CHART]
        hatches = ["///" if sub.loc[a, "phase"] == "P6" else "" for a in ARM_ORDER_CHART]
        bars = ax.bar(x, vals, width=0.72, color=colors, edgecolor="#222222", linewidth=0.65)
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        for i, a in enumerate(ARM_ORDER_CHART):
            v = float(sub.loc[a, "tokens_per_byte"])
            ax.text(x[i], v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
            log_plot("Fig01", csv_name, {"dataset": ds, "arm_id": a}, v, "tokens_per_byte")
        ax.set_title(f"{DS_LABEL[ds]}", pad=8)
        ax.set_xticks(x)
        fig01_labels = {
            "BYTE_260": "BYTE_260\n(P6 ref)",
            "BPE_2K": "BPE_2K\n(P6 ref)",
            "RTF_0_3_0_EXACT": "RTF 0.3.0\n(P7 exact)",
            "RTF_0_4_0_EXACT": "RTF 0.4.0\n(P8 exact)",
            "NRTF_0_2_0_EXACT": "NRTF 0.2.0*\n(P7 exact)",
            "NRTF_0_3_0_EXACT": "NRTF 0.3.0*\n(P8 exact)",
        }
        ax.set_xticklabels([fig01_labels[a] for a in ARM_ORDER_CHART], fontsize=7.2)
        ax.set_ylim(0, 1.42)
        ax.set_yticks(np.arange(0, 1.41, 0.2))
        ax.set_ylabel("Tokens per UTF-8 byte (lower is better)" if ds == DS_ORDER[0] else "")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
    fig.text(0.06, 0.062,
             "P6 BYTE_260 / BPE_2K are lossless reference baselines carried forward from Phase 6; they were NOT re-run in Phase 8. P6 lossy RTF_FLAT and NRTF_CLEANROOM are excluded from this lossless comparison.",
             fontsize=7.8, color="#444444")
    fig.text(0.06, 0.038,
             "NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE (0.2.0* P7, 0.3.0* P8); canonical rights/canonical acceptance NOT_VALIDATED. P7/P8 exact arms are 100% byte-exact in P8 reconstruction (Fig05).",
             fontsize=7.8, color="#444444")
    fig.text(0.06, 0.016,
             "Phase 10 source: Source_Data/Fig01_Master_Tokens_Per_Byte.csv | Evidence: TBAF_PHASE6_CONFIRMATORY_VALIDATION_001 Fig1; TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001 intrinsic CSVs; TBAF_PHASE8_FINAL_CLOSURE_001 PHASE8_BENCHMARK_RESULTS.csv (idle, repeat=5). | Chart ID: Fig01.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig01_Master_Tokens_Per_Byte")


def render_fig02():
    csv_name = "Fig02_Master_BPB_Comparison.csv"
    df = pd.read_csv(SRC / csv_name)
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 11.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.795, bottom=0.215, wspace=0.21)
    fig.suptitle("Master Language-Model BPB Comparison (Phase 6 Reference, Phase 7 Measured, Phase 8 Measured)", y=0.985)
    fig.text(0.5, 0.951,
             "Test split BPB (bits per byte; lower is better). Error bars = \u00b11 SD across seeds (P6 n=5; P7/P8 n=3). Dataset, phase, parameter count, epochs and provenance are shown for every cell.",
             ha="center", va="center", fontsize=9.9, color="#333333")
    fig.text(0.5, 0.898,
             "These measurements are not a fully matched-budget, equal-exposure comparison. Numerical ranking does not establish tokenizer superiority.",
             ha="center", va="center", fontsize=11.6, fontweight="bold", color="#8B1A1A",
             bbox=dict(facecolor="#FFF1E6", edgecolor="#B22222", boxstyle="round,pad=0.45", linewidth=1.2))
    handles = [
        Patch(facecolor="#C9CDD2", edgecolor="#222222", hatch="///", linewidth=0.7,
              label="P6 reference baseline carried into comparison (hatched; not a Phase 8 joint re-run)"),
        Patch(facecolor="#D95F02", edgecolor="#222222", hatch="", linewidth=0.7,
              label="P7 / P8 measured run (solid; byte-exact lossless)"),
        Line2D([0], [0], marker="X", color="#777777", linestyle="None", markersize=8,
               label="NOT MEASURED (no LM run exists for that dataset/phase/arm)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.869), ncol=3,
               frameon=False, fontsize=8.3, columnspacing=1.6)
    for ax, ds in zip(axes, DS_ORDER):
        sub = df[df["dataset"] == ds].set_index("arm_id").reindex(ARM_ORDER_CHART)
        x = np.arange(len(ARM_ORDER_CHART))
        ax.set_ylim(0, 3.45)
        ax.set_yticks(np.arange(0, 3.1, 0.5))
        labels = []
        for i, a in enumerate(ARM_ORDER_CHART):
            row = sub.loc[a]
            measured = str(row["bpb_status"]) != "NOT_MEASURED"
            phase_short = "P6 ref" if str(row["phase"]) == "P6" else str(row["phase"])
            if measured:
                m = float(row["bpb_mean"]); sd = float(row["bpb_sd"])
                ax.bar(x[i], m, width=0.70, color=ARM_COLOR[a], edgecolor="#222222", linewidth=0.7,
                       hatch=("///" if str(row["phase"]) == "P6" else ""),
                       yerr=sd, capsize=3.5, error_kw=dict(ecolor="#333333", lw=1.0, capthick=1.0))
                ax.text(x[i], m + sd + 0.055, f"{m:.3f}\n\u00b1{sd:.3f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", linespacing=0.95)
                log_plot("Fig02", csv_name, {"dataset": ds, "arm_id": a}, m, "BPB mean")
                log_plot("Fig02", csv_name, {"dataset": ds, "arm_id": a}, sd, "BPB SD")
                labels.append(
                    f"{ARM_SHORT[a].replace(' exact', '')}\n{phase_short}, n={int(float(row['n_seeds']))}\n"
                    f"{float(row['total_params'])/1e6:.2f}M params\n{float(row['train_corpus_epochs']):.2f} epochs"
                )
            else:
                ax.plot([x[i]], [0.20], marker="X", color="#8A8A8A", markersize=9, linestyle="None", clip_on=False, zorder=5)
                ax.text(x[i], 0.34, "NOT MEASURED", ha="center", va="bottom", rotation=90,
                        fontsize=6.8, color="#777777", fontweight="bold")
                labels.append(f"{ARM_SHORT[a].replace(' exact', '')}\n{phase_short}\nno LM run")
        ax.set_title(DS_LABEL[ds], pad=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel("Bits per byte (lower is better)" if ds == DS_ORDER[0] else "")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
        if ds == "mbpp_sanitized":
            ax.text(0.5, 0.82, "No LM BPB measurement\nexists on MBPP in\nPhase 6, 7 or 8.\n\nExplicitly NOT MEASURED;\nno imputation.",
                    ha="center", va="center", fontsize=10.0, color="#555555", fontweight="bold",
                    transform=ax.transAxes,
                    bbox=dict(facecolor="#F4F4F4", edgecolor="#AAAAAA", boxstyle="round,pad=0.55"))
        elif ds == "gsm8k_main":
            ax.text(0.98, 0.97, "Phase 8 bounded LM check was\nCPython Stdlib only (no GSM8K P8 run).",
                    ha="right", va="top", transform=ax.transAxes, fontsize=7.2, color="#555555",
                    bbox=dict(facecolor="white", edgecolor="#CCCCCC", boxstyle="round,pad=0.35"))
    fig.text(0.055, 0.063,
             "P6 BYTE_260 / BPE_2K are P6 lossless reference baselines carried into this comparison; they were NOT jointly re-run alongside P7/P8 arms. P7/P8 values are measured test-split means (split provenance audited in Phase 10). BPB protocol: NLL over 256-token non-overlapping chunks, first token of each chunk never scored; denominator = all raw test bytes (BPB over scored tokens against raw test bytes, not complete raw-stream likelihood).",
             fontsize=7.2, color="#444444")
    fig.text(0.055, 0.039,
             "NRTF* rows = NON_CANONICAL_INTERNAL_PROTOTYPE (P7 0.2.0* mislabeled in DEF-P7-01 raw JSON, annotated only in Phase 10; P8 0.3.0*). Canonical NRTF rights/canonical acceptance NOT_VALIDATED. MBPP and P8 GSM8K are absent evidence, not zero or carry-over values.",
             fontsize=7.7, color="#444444")
    fig.text(0.055, 0.016,
             "Phase 10 source: Source_Data/Fig02_Master_BPB_Comparison.csv | Evidence: remediated_50run_eval.json; phase7_lm_runs.json; phase8_lm_bounded_runs.json; see PHASE10_BPB_COMPARISON_AND_AUDIT.md for fairness analysis. | Chart ID: Fig02.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig02_Master_BPB_Comparison")


def render_fig03():
    csv_name = "Fig03_Encode_Throughput_Comparison.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(18, 10.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], left=0.06, right=0.985, top=0.795, bottom=0.145, wspace=0.25, hspace=0.58)
    fig.suptitle("Encoding Throughput (Lossless Arms Only): Controlled Phase 8 Benchmark and Phase 6 Reference Condition", y=0.985)
    fig.text(0.5, 0.952,
             "MB/s of original UTF-8 input; higher is better. Panel A is the directly comparable controlled P8 panel. Panel B is a separate P6 reference condition and must not be ranked against Panel A.",
             ha="center", va="center", fontsize=9.8, color="#333333")
    handles = [Patch(facecolor=ARM_COLOR[a], edgecolor="#222222", label=ARM_SHORT[a]) for a in P8_ARM_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=4,
               frameon=False, fontsize=8.6, handlelength=1.6, columnspacing=2.0)
    fig.text(0.06, 0.852,
             "A. P8 controlled lossless encode - idle host, whole test split, repeat=5 (raw encode; 100% byte-exact arms only)",
             fontsize=9.8, fontweight="bold", color="#1F3A5F")
    for idx, ds in enumerate(DS_ORDER):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[(df["panel"] == "A_P8_controlled_lossless") & (df["dataset"] == ds)].set_index("arm_id").reindex(P8_ARM_ORDER)
        x = np.arange(len(P8_ARM_ORDER))
        vals = sub["value"].astype(float).values
        sds = sub["sd_value"].astype(float).values
        ax.bar(x, vals, width=0.68, color=[ARM_COLOR[a] for a in P8_ARM_ORDER], edgecolor="#222222", linewidth=0.7,
               yerr=sds, capsize=4, error_kw=dict(ecolor="#333333", lw=1.0, capthick=1.0))
        for i, a in enumerate(P8_ARM_ORDER):
            v = float(sub.loc[a, "value"]); sd = float(sub.loc[a, "sd_value"])
            ax.text(x[i], v + sd + 0.25, f"{v:.2f}\n\u00b1{sd:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", linespacing=0.95)
            log_plot("Fig03", csv_name, {"panel": "A_P8_controlled_lossless", "dataset": ds, "arm_id": a}, v, "encode MB/s")
            log_plot("Fig03", csv_name, {"panel": "A_P8_controlled_lossless", "dataset": ds, "arm_id": a}, sd, "encode SD MB/s")
        ndocs = int(sub["n_docs"].iloc[0])
        ax.set_title(f"{DS_LABEL[ds]}  ({ndocs} docs)", pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels([P8_ARM_XLABEL[a] for a in P8_ARM_ORDER], fontsize=7.0)
        ax.set_ylim(0, 15.2)
        ax.set_ylabel("Encode throughput (MB/s, higher is better)" if idx == 0 else "")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
    axb = fig.add_subplot(gs[1, 0])
    subb = df[(df["panel"] == "B_P6_lossless_reference") & (df["dataset"] == "cpython_stdlib")].set_index("arm_id").reindex(["BYTE_260", "BPE_2K", "BPE_2K_BATCH"])
    xb = np.arange(3)
    vb = subb["value"].astype(float).values
    bars_b = axb.bar(xb, vb, width=0.62, color=[ARM_COLOR["BYTE_260"], ARM_COLOR["BPE_2K"], "#7AA3D6"], edgecolor="#222222", linewidth=0.7)
    for b, h in zip(bars_b, ["///", "///", "..."]):
        b.set_hatch(h)
    for i, a in enumerate(["BYTE_260", "BPE_2K", "BPE_2K_BATCH"]):
        v = float(subb.loc[a, "value"])
        axb.text(xb[i], v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        log_plot("Fig03", csv_name, {"panel": "B_P6_lossless_reference", "dataset": "cpython_stdlib", "arm_id": a}, v, "encode MB/s")
    axb.set_title("B. P6 lossless reference - CPython Stdlib\nN=500-doc batch, repeat=10; DIFFERENT harness/corpus slice", fontsize=9.7)
    axb.set_xticks(xb)
    axb.set_xticklabels(["BYTE_260\n(single loop)", "BPE_2K\n(single loop)", "BPE_2K\n(Rust batch)"], fontsize=7.8)
    axb.set_ylim(0, 54.0)
    axb.set_yticks(np.arange(0, 51, 10))
    axb.set_ylabel("Encode throughput (MB/s)")
    axb.grid(axis="y", alpha=0.28, linestyle="--")
    axb.set_axisbelow(True)
    axn = fig.add_subplot(gs[1, 1:])
    axn.axis("off")
    p1 = wrap("Panel A is the only directly comparable lossless encode comparison: four exact arms, same host, same whole-test-split documents, same harness, repeat=5, across all three datasets. NRTF 0.3.0* is fastest on every dataset, followed by NRTF 0.2.0*; RTF 0.4.0 is faster than RTF 0.3.0 on every dataset.", 104)
    p2 = wrap("Panel B is a Phase 6 reference condition only (CPython Stdlib, N=500-doc batch, repeat=10, different harness/corpus slice). BYTE_260 is fastest; BPE_2K Rust batch is faster than BPE_2K single-loop. Do NOT rank Panel B values directly against Panel A.", 104)
    p3 = wrap("Excluded from this chart because they are NOT lossless: P6 RTF_FLAT, RTF_FACTORED and NRTF_CLEANROOM; P8 RTF 0.2.1, NRTF 0.1.0* and RTF 0.4.0 struct_bf (all 0% byte-exact reconstruction).", 104)
    p4 = wrap("NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE (0.2.0* P7 version, 0.3.0* P8 version). Canonical rights/canonical acceptance NOT_VALIDATED; exact byte reconstruction does not change non-canonical governance status.", 104)
    txt = "HOW TO READ THIS CHART\n\n\u2022 " + p1 + "\n\n\u2022 " + p2 + "\n\n\u2022 " + p3 + "\n\n\u2022 " + p4
    axn.text(0.0, 1.02, txt, transform=axn.transAxes, va="top", ha="left", fontsize=8.55, linespacing=1.35,
             bbox=dict(facecolor="#F7F9FC", edgecolor="#B8C4D6", boxstyle="round,pad=0.65"))
    fig.text(0.06, 0.070,
             "Panel A source: TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv (idle host, repeat=5; P7 versions re-benchmarked in P8 for controlled comparison). Panel B source: TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_cpu_scaling.csv (cpython_stdlib, batch_size_docs=500).",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.040,
             "Phase 10 source: Source_Data/Fig03_Encode_Throughput_Comparison.csv. Original Phase 7 encode timings are a different, non-idle condition and are not mixed into this chart; see Phase 10 reports for P7-original vs P8 re-benchmark provenance.",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.014,
             "Chart ID: Fig03 | Units: MB/s (higher is better) | Missing values: no imputation; lossless-only scope.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig03_Encode_Throughput_Comparison")


def render_fig04():
    csv_name = "Fig04_Decode_Throughput_Comparison.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(18, 14.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.22, 0.88, 0.95], left=0.06, right=0.985, top=0.807, bottom=0.115, wspace=0.25, hspace=0.62)
    fig.suptitle("Decoding Throughput: Controlled Lossless Primary Panels vs Separately Labeled Historical Lossy Legacy Panel", y=0.987)
    fig.text(0.5, 0.956,
             "MB/s of original UTF-8 input; higher is better. Panels A-B are lossless-only comparisons. Panel C is historical LOSSY legacy decode (0% byte-exact) and is NOT comparable to lossless decode.",
             ha="center", va="center", fontsize=9.8, color="#333333")
    handles = [Patch(facecolor=ARM_COLOR[a], edgecolor="#222222", label=ARM_SHORT[a]) for a in P8_ARM_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.926), ncol=4,
               frameon=False, fontsize=8.6, handlelength=1.6, columnspacing=2.0)
    fig.text(0.06, 0.867,
             "A. P8 controlled lossless decode (raw_byte_decode) - idle host, whole test split, repeat=5; 100% byte-exact arms only",
             fontsize=9.8, fontweight="bold", color="#1F3A5F")
    for idx, ds in enumerate(DS_ORDER):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[(df["panel"] == "A_P8_controlled_lossless") & (df["dataset"] == ds)].set_index("arm_id").reindex(P8_ARM_ORDER)
        x = np.arange(len(P8_ARM_ORDER))
        vals = sub["value"].astype(float).values
        sds = sub["sd_value"].astype(float).values
        ax.bar(x, vals, width=0.68, color=[ARM_COLOR[a] for a in P8_ARM_ORDER], edgecolor="#222222", linewidth=0.7,
               yerr=sds, capsize=4, error_kw=dict(ecolor="#333333", lw=1.0, capthick=1.0))
        for i, a in enumerate(P8_ARM_ORDER):
            v = float(sub.loc[a, "value"]); sd = float(sub.loc[a, "sd_value"])
            ax.text(x[i], v + sd + 0.40, f"{v:.2f}\n\u00b1{sd:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", linespacing=0.95)
            log_plot("Fig04", csv_name, {"panel": "A_P8_controlled_lossless", "dataset": ds, "arm_id": a}, v, "decode MB/s")
            log_plot("Fig04", csv_name, {"panel": "A_P8_controlled_lossless", "dataset": ds, "arm_id": a}, sd, "decode SD MB/s")
        ndocs = int(sub["n_docs"].iloc[0])
        ax.set_title(f"{DS_LABEL[ds]}  ({ndocs} docs)", pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels([P8_ARM_XLABEL[a] for a in P8_ARM_ORDER], fontsize=7.0)
        ax.set_ylim(0, 26.0)
        ax.set_ylabel("Lossless decode throughput (MB/s, higher is better)" if idx == 0 else "")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
    axb = fig.add_subplot(gs[1, 0])
    subb = df[(df["panel"] == "B_P6_lossless_reference") & (df["dataset"] == "cpython_stdlib")].set_index("arm_id").reindex(["BYTE_260", "BPE_2K", "BPE_2K_BATCH"])
    xb = np.arange(3)
    vb = subb["value"].astype(float).values
    bars_b = axb.bar(xb, vb, width=0.62, color=[ARM_COLOR["BYTE_260"], ARM_COLOR["BPE_2K"], "#7AA3D6"], edgecolor="#222222", linewidth=0.7)
    for b, h in zip(bars_b, ["///", "///", "..."]):
        b.set_hatch(h)
    for i, a in enumerate(["BYTE_260", "BPE_2K", "BPE_2K_BATCH"]):
        v = float(subb.loc[a, "value"])
        axb.text(xb[i], v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        log_plot("Fig04", csv_name, {"panel": "B_P6_lossless_reference", "dataset": "cpython_stdlib", "arm_id": a}, v, "decode MB/s")
    axb.set_title("B. P6 lossless reference - CPython Stdlib\nN=500-doc batch, repeat=10; DIFFERENT harness/corpus slice", fontsize=9.7)
    axb.set_xticks(xb)
    axb.set_xticklabels(["BYTE_260\n(single loop)", "BPE_2K\n(single loop)", "BPE_2K\n(Rust batch)"], fontsize=7.8)
    axb.set_ylim(0, 24.0)
    axb.set_ylabel("Decode throughput (MB/s)")
    axb.grid(axis="y", alpha=0.28, linestyle="--")
    axb.set_axisbelow(True)
    axn = fig.add_subplot(gs[1, 1:])
    axn.axis("off")
    p1 = wrap("Panel A is the only directly comparable lossless decode panel: same host, whole-test-split documents, repeat=5, raw_byte_decode, four exact arms across all three datasets. NRTF 0.3.0* has the highest lossless decode throughput on every dataset; RTF 0.4.0 improves over RTF 0.3.0 on every dataset (see Fig07).", 104)
    p2 = wrap("Panel B is a Phase 6 reference condition only (CPython Stdlib, N=500-doc batch, different harness/corpus slice). BYTE_260 is faster than BPE_2K single-loop; BPE_2K Rust batch is slightly faster than single-loop. Do NOT rank Panel B values directly against Panel A.", 104)
    p3 = wrap("Panel C (next row) is a separate historical LOSSY legacy panel from P8 re-benchmarks: RTF 0.2.1 and NRTF 0.1.0* use legacy_string_or_sym_decode and reconstruct 0% of documents byte-exactly. Higher legacy throughput does NOT represent lossless decoding. RTF 0.4.0 struct_bf is also lossy (0% byte-exact) and is excluded from all lossless panels.", 104)
    p4 = wrap("NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE; canonical rights NOT_VALIDATED. Replacement/improvement percentages for RTF/NRTF versions are in Fig07; original Phase 7 timings were measured under a different (non-idle) condition and are not mixed here.", 104)
    txt = "HOW TO READ THIS CHART\n\n\u2022 " + p1 + "\n\n\u2022 " + p2 + "\n\n\u2022 " + p3 + "\n\n\u2022 " + p4
    axn.text(0.0, 1.02, txt, transform=axn.transAxes, va="top", ha="left", fontsize=8.45, linespacing=1.32,
             bbox=dict(facecolor="#F7F9FC", edgecolor="#B8C4D6", boxstyle="round,pad=0.6"))
    axc = fig.add_subplot(gs[2, :])
    subc = df[df["panel"] == "C_P8_historical_lossy_legacy"]
    arms_c = [("RTF_0_2_1_ORIG", "RTF 0.2.1 (legacy lossy, 0% exact)"), ("NRTF_0_1_0_PROTO", "NRTF 0.1.0* (legacy lossy prototype, 0% exact; NON_CANONICAL)")]
    xc = np.arange(len(DS_ORDER))
    w = 0.34
    for j, (aid, lab) in enumerate(arms_c):
        vals = []
        for ds in DS_ORDER:
            row = subc[(subc["dataset"] == ds) & (subc["arm_id"] == aid)].iloc[0]
            vals.append(float(row["value"]))
        pos = xc + (j - 0.5) * w
        color = "#A56A6A" if j == 0 else "#B8A06A"
        axc.bar(pos, vals, width=w * 0.92, color=color, edgecolor="#222222", linewidth=0.8, hatch="//", label=lab)
        for k, ds in enumerate(DS_ORDER):
            row = subc[(subc["dataset"] == ds) & (subc["arm_id"] == aid)].iloc[0]
            v = float(row["value"]); sd = float(row["sd_value"])
            axc.text(pos[k], v + 1.0, f"{v:.2f}\n\u00b1{sd:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", linespacing=0.95)
            log_plot("Fig04", csv_name, {"panel": "C_P8_historical_lossy_legacy", "dataset": ds, "arm_id": aid}, v, "legacy lossy decode MB/s")
    axc.set_title("C. P8 re-benchmark of historical LOSSY legacy versions - legacy string/symbol decode only (NOT lossless; do not compare to Panels A-B)",
                  fontsize=9.8, color="#8B1A1A", fontweight="bold")
    axc.set_xticks(xc)
    axc.set_xticklabels([f"{DS_LABEL[d]} ({DS_DOCS[d]} docs)" for d in DS_ORDER], fontsize=8.5)
    axc.set_ylim(0, 67)
    axc.set_ylabel("Legacy lossy decode (MB/s)\n[LOSSY legacy; not comparable]")
    axc.grid(axis="y", alpha=0.28, linestyle="--")
    axc.set_axisbelow(True)
    axc.legend(loc="upper left", frameon=True, facecolor="#FFF4F4", edgecolor="#C97A7A", fontsize=8.0)
    axc.text(0.985, 0.955, "HISTORICAL LOSSY LEGACY: 0% byte-exact reconstruction\n(legacy_string_or_sym_decode; not raw_byte_decode)",
             transform=axc.transAxes, ha="right", va="top", fontsize=8.0, color="#8B1A1A", fontweight="bold",
             bbox=dict(facecolor="#FFF1F1", edgecolor="#B22222", boxstyle="round,pad=0.4"))
    fig.text(0.06, 0.068,
             "Panel A/C source: TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv + PHASE8_RECONSTRUCTION_RESULTS.csv (idle host, repeat=5). Panel B source: TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_cpu_scaling.csv (cpython_stdlib, batch_size_docs=500).",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.040,
             "Phase 10 source: Source_Data/Fig04_Decode_Throughput_Comparison.csv. Legacy lossy arms are shown only in Panel C for historical continuity; they are excluded from lossless decoding claims.",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.014,
             "Chart ID: Fig04 | Units: MB/s (higher is better) | Primary scope: lossless only; lossy legacy separately labeled. Missing values not imputed.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig04_Decode_Throughput_Comparison")


def render_fig05():
    csv_name = "Fig05_Losslessness_OOV_Comparison.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(19.2, 13.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], left=0.075, right=0.985, top=0.805, bottom=0.175, wspace=0.33, hspace=0.52)
    fig.suptitle("Losslessness and OOV: Byte-Exact Reconstruction, UNK Rates, Byte-Fallback Share and Adversarial Validation", y=0.986)
    fig.text(0.5, 0.950,
             "Phase 8 whole-test-split benchmark (1,755 docs across 3 datasets). Exact arms reconstruct 100% of documents byte-exactly; lossy legacy arms and struct_bf reconstruct 0%. OOV is 0% for exact arms because UTF-8 byte fallback absorbs unseen strings.",
             ha="center", va="center", fontsize=9.6, color="#333333")
    handles = [
        Patch(facecolor="#D95F02", edgecolor="#222222", hatch="", label="Exact lossless arm (solid; 100% byte-exact)"),
        Patch(facecolor="#D8C2A6", edgecolor="#222222", hatch="///", label="Lossy legacy / diagnostic arm (hatched; 0% byte-exact)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.921), ncol=2,
               frameon=False, fontsize=8.6, columnspacing=2.5)
    for idx, ds in enumerate(DS_ORDER):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[df["dataset"] == ds].set_index("arm_id").reindex(CHART5_ARMS)
        y = np.arange(len(CHART5_ARMS))
        for i, a in enumerate(CHART5_ARMS):
            v = float(sub.loc[a, "exact_byte_pct"]); hits = int(sub.loc[a, "exact_byte_sha256_hits"]); docs = int(sub.loc[a, "docs_tested"])
            ax.barh(y[i], v, height=0.62, color=CHART5_COLOR[a], edgecolor="#222222", linewidth=0.7,
                    hatch=("///" if a in CHART5_LOSSY else ""))
            ax.text(v + 2.0, y[i], f"{v:.0f}%  ({hits}/{docs})", va="center", ha="left", fontsize=7.8,
                    fontweight="bold" if v == 100 else "normal", color="#111111" if v == 100 else "#8B1A1A")
            log_plot("Fig05", csv_name, {"dataset": ds, "arm_id": a}, v, "exact byte pct")
            log_plot("Fig05", csv_name, {"dataset": ds, "arm_id": a}, hits, "exact hits")
            log_plot("Fig05", csv_name, {"dataset": ds, "arm_id": a}, docs, "docs tested")
        docs_ds = int(sub["docs_tested"].iloc[0])
        ax.set_yticks(y)
        ax.set_yticklabels([CHART5_LABEL[a] for a in CHART5_ARMS], fontsize=7.3)
        ax.invert_yaxis()
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(f"{DS_LABEL[ds]}  -  {docs_ds} docs tested", pad=8)
        ax.set_xlabel("% documents reconstructed byte-exactly (SHA-256 parity)")
        ax.grid(axis="x", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
    axo = fig.add_subplot(gs[1, 0])
    ds_colors = {"gsm8k_main": "#3B6FB6", "cpython_stdlib": "#E08214", "mbpp_sanitized": "#2CA02C"}
    x = np.arange(len(CHART5_ARMS)); w = 0.26
    for j, ds in enumerate(DS_ORDER):
        vals = []
        for a in CHART5_ARMS:
            row = df[(df["dataset"] == ds) & (df["arm_id"] == a)].iloc[0]
            v = float(row["oov_pct"]); vals.append(v)
            log_plot("Fig05", csv_name, {"dataset": ds, "arm_id": a}, v, "OOV pct")
        pos = x + (j - 1) * w
        axo.bar(pos, vals, width=w * 0.92, color=ds_colors[ds], edgecolor="#222222", linewidth=0.4, label=DS_LABEL[ds])
        for k, v in enumerate(vals):
            if v > 0.01:
                axo.text(pos[k], v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    axo.set_title("D. OOV rate (% of test tokens)", fontsize=10.3)
    axo.set_xticks(x)
    axo.set_xticklabels([CHART5_LABEL[a].replace("\n", " ") for a in CHART5_ARMS], rotation=28, ha="right", fontsize=7.0)
    axo.set_ylim(0, 32.5)
    axo.set_ylabel("OOV / UNK rate (% of test tokens; lower is better)")
    axo.legend(fontsize=7.0, frameon=True, loc="upper left")
    axo.grid(axis="y", alpha=0.28, linestyle="--")
    axo.set_axisbelow(True)
    axo.text(0.02, 0.965, "Exact arms: 0% OOV (see fallback panel E)", transform=axo.transAxes, fontsize=7.3,
             va="top", color="#1B6B3A", bbox=dict(facecolor="#F0FFF4", edgecolor="#9CD3A8", boxstyle="round,pad=0.25"))
    axf = fig.add_subplot(gs[1, 1])
    for j, ds in enumerate(DS_ORDER):
        vals = []
        for a in CHART5_ARMS:
            row = df[(df["dataset"] == ds) & (df["arm_id"] == a)].iloc[0]
            v = float(row["fallback_pct"]); vals.append(v)
            log_plot("Fig05", csv_name, {"dataset": ds, "arm_id": a}, v, "fallback pct")
        pos = x + (j - 1) * w
        axf.bar(pos, vals, width=w * 0.92, color=ds_colors[ds], edgecolor="#222222", linewidth=0.4, label=DS_LABEL[ds])
        for k, v in enumerate(vals):
            if v > 0.05:
                axf.text(pos[k], v + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    axf.set_title("E. UTF-8 byte-fallback rate (% of test tokens)", fontsize=10.3)
    axf.set_xticks(x)
    axf.set_xticklabels([CHART5_LABEL[a].replace("\n", " ") for a in CHART5_ARMS], rotation=28, ha="right", fontsize=7.0)
    axf.set_ylim(0, 41.0)
    axf.set_ylabel("Fallback tokens (% of test tokens)")
    axf.grid(axis="y", alpha=0.28, linestyle="--")
    axf.set_axisbelow(True)
    axf.text(0.02, 0.965, "Exact arms: 0% OOV achieved via byte fallback;\nlegacy lossy arms: 0% fallback and nonzero OOV.", transform=axf.transAxes, fontsize=7.2,
             va="top", color="#333333", bbox=dict(facecolor="#F7F9FC", edgecolor="#B8C4D6", boxstyle="round,pad=0.25"))
    axa = fig.add_subplot(gs[1, 2]); axa.axis("off")
    adv_lines = [
        "ADVERSARIAL VALIDATION (separate audit provenance)",
        "",
        "13 / 13  adversarial inputs reconstructed byte-exact (100%)",
        "Versions audited: RTF 0.3.0, 0.4.0, 0.4.1;",
        "NRTF 0.2.0*, 0.3.0*, 0.3.1* (internal prototypes).",
        "",
        "\u2022 Source: TBAF_FINAL_TECHNICAL_AUDIT_001/",
        "  BYTE_RECONSTRUCTION_AND_INTEGRITY_REPORT.md;",
        "  script audit_fuzz_tokenizers.py.",
        "\u2022 Separate from Phase 8 evidence; NOT re-run in Phase 10.",
        "\u2022 Phase 8: 1,755 / 1,755 documents SHA-256 byte-exact",
        "  for all four exact arms (1,319 GSM8K + 179 Stdlib",
        "  + 257 MBPP).",
        "\u2022 Shared validation: Phase 7 pytest 10 passed;",
        "  Phase 8 pytest 9 passed.",
        "\u2022 NRTF* exactness does NOT change non-canonical status;",
        "  canonical rights / acceptance NOT_VALIDATED.",
    ]
    axa.text(0.0, 1.02, "\n".join(adv_lines), transform=axa.transAxes, va="top", ha="left", fontsize=8.2, linespacing=1.32,
             bbox=dict(facecolor="#F3FAF5", edgecolor="#7FB78B", boxstyle="round,pad=0.6"))
    fig.text(0.075, 0.105,
             "Phase 8 top panels: Source_Data derived from TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_RECONSTRUCTION_RESULTS.csv + PHASE8_OOV_RESULTS.csv (exact_byte_sha256_hits, docs_tested, oov_pct, fallback_pct). Adversarial 13/13 is from the separate TBAF Final Technical Audit, not from Phase 8.",
             fontsize=7.4, color="#444444")
    fig.text(0.075, 0.073,
             "Reading notes: exact arms (RTF 0.3.0/0.4.0; NRTF 0.2.0*/0.3.0*) are 100% byte-exact with 0% OOV via UTF-8 byte fallback. RTF 0.2.1, NRTF 0.1.0* and RTF 0.4.0 struct_bf are lossy (0% byte-exact); their nonzero OOV is shown in Panel D. Do not treat fallback-heavy tokenization as vocabulary coverage.",
             fontsize=7.4, color="#444444")
    fig.text(0.075, 0.040,
             "Phase 10 source: Source_Data/Fig05_Losslessness_OOV_Comparison.csv | Chart ID: Fig05 | Units: %, counts, docs | No values imputed. NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig05_Losslessness_And_OOV_Comparison")
