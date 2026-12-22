"""Render Phase 10 charts Fig06-Fig10 from their Source_Data CSVs."""
from __future__ import annotations

import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

from phase10_plot_common import (
    SRC, DS_ORDER, DS_LABEL, DS_DOCS, ARM_COLOR, ARM_SHORT,
    log_plot, wrap, save_chart,
)

P6_HATCH = "///"


def render_fig06():
    csv_name = "Fig06_Phase6_Matched_Budget_Comparison.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(19.2, 9.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.0], left=0.055, right=0.985, top=0.742, bottom=0.228, wspace=0.27)
    fig.suptitle("Phase 6 Steps-Matched / Total-Parameter-Matched Contrast (ARCHITECTURE NOT MATCHED): BPE_2K_CAP_7M vs RTF_FLAT (GSM8K, test split)", y=0.987)
    fig.text(0.5, 0.954,
             "Near tie on value-known content accuracy at nominal 600 steps and ~7.1M total params, but architecture, exposure and n differ, and BPB is NOT COMPARABLE because RTF_FLAT 0.2.1 is lossy. Legacy CSV stem 'Matched_Budget' is retained for traceability only.",
             ha="center", va="center", fontsize=9.4, color="#333333")
    fig.text(0.5, 0.902,
             "QUALIFIER: steps matched (600) and total parameters ~7.1M matched (7,107,840 vs 7,092,736); ARCHITECTURE IS NOT MATCHED (E3 d_model=320, n_layers=5, ffn=1344; shared core 6,452,480 vs 3,225,088; embedding/head 655,360 vs 3,867,648); exposure and n differ (2.46 vs 1.70 epochs; n=3 vs n=5); no equivalence test; the 0.0435 pp near tie is not a capacity-matched tokenizer win.",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color="#8B1A1A",
             bbox=dict(facecolor="#FFF1E6", edgecolor="#B22222", boxstyle="round,pad=0.36", linewidth=1.0))
    # Panel A primary
    axa = fig.add_subplot(gs[0, 0])
    pa = df[df["panel"] == "matched_600_step_primary"].set_index("arm_id")
    order_a = ["BPE_2K_CAP_7M", "RTF_FLAT"]
    xa = np.arange(2)
    va = [float(pa.loc[a, "value_known_acc_pct"]) for a in order_a]
    sda = [float(pa.loc[a, "value_known_acc_sd_pct"]) for a in order_a]
    axa.bar(xa, va, width=0.58, color=[ARM_COLOR["BPE_2K"], ARM_COLOR["RTF_0_4_0_EXACT"]],
            edgecolor="#222222", linewidth=0.8, yerr=sda, capsize=5,
            error_kw=dict(ecolor="#333333", lw=1.1, capthick=1.1))
    for i, a in enumerate(order_a):
        v = float(pa.loc[a, "value_known_acc_pct"]); sd = float(pa.loc[a, "value_known_acc_sd_pct"])
        axa.text(xa[i], v + sd + 1.0, f"{v:.2f}%\n\u00b1{sd:.2f} pp", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        log_plot("Fig06", csv_name, {"panel": "matched_600_step_primary", "arm_id": a}, v, "value-known acc %")
        log_plot("Fig06", csv_name, {"panel": "matched_600_step_primary", "arm_id": a}, sd, "value-known acc SD pp")
    axa.plot([0, 1], [39.2, 39.2], color="#8B1A1A", lw=1.1)
    axa.text(0.5, 40.0, "Near tie: \u0394 = +0.04 pp\n(no formal equivalence test in P10)", ha="center", va="bottom", fontsize=8.4, color="#8B1A1A", fontweight="bold")
    n0 = int(pa.loc["BPE_2K_CAP_7M", "n_seeds"]); n1 = int(pa.loc["RTF_FLAT", "n_seeds"])
    axa.set_xticks(xa)
    axa.set_xticklabels([
        f"BPE_2K_CAP_7M (E3)\n7,107,840 params\n600 steps, 2.46 epochs\nn={n0}",
        f"RTF_FLAT 0.2.1 (original)\n7,092,736 params\n600 steps, 1.70 epochs\nn={n1}",
    ], fontsize=7.7)
    axa.set_ylim(0, 48)
    axa.set_yticks(np.arange(0, 50, 10))
    axa.set_ylabel("Value-known content accuracy (%) - test split")
    axa.set_title("A. Primary steps-matched contrast (architecture NOT matched)\n600 steps; total params ~7.1M matched but architecture differs", fontsize=9.8)
    axa.grid(axis="y", alpha=0.28, linestyle="--"); axa.set_axisbelow(True)
    # Panel B equal epoch context
    axb = fig.add_subplot(gs[0, 1])
    pb = df[df["panel"] == "equal_epoch_context_annotation"].set_index("arm_id")
    xb = np.arange(2)
    vb = [float(pb.loc[a, "value_known_acc_pct"]) for a in order_a]
    sdb = [float(pb.loc[a, "value_known_acc_sd_pct"]) for a in order_a]
    axb.bar(xb, vb, width=0.58, color=[ARM_COLOR["BPE_2K"], ARM_COLOR["RTF_0_4_0_EXACT"]],
            edgecolor="#222222", linewidth=0.8, yerr=sdb, capsize=5,
            error_kw=dict(ecolor="#333333", lw=1.1, capthick=1.1), alpha=0.9, hatch="xx")
    for i, a in enumerate(order_a):
        v = float(pb.loc[a, "value_known_acc_pct"]); sd = float(pb.loc[a, "value_known_acc_sd_pct"])
        axb.text(xb[i], v + sd + 1.0, f"{v:.2f}%\n\u00b1{sd:.2f} pp", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        log_plot("Fig06", csv_name, {"panel": "equal_epoch_context_annotation", "arm_id": a}, v, "value-known acc %")
        log_plot("Fig06", csv_name, {"panel": "equal_epoch_context_annotation", "arm_id": a}, sd, "value-known acc SD pp")
    axb.set_xticks(xb)
    axb.set_xticklabels([
        "BPE_2K_CAP_7M (E3)\n7,107,840 params\n484 steps, 1.99 epochs\nn=3",
        "RTF_FLAT 0.2.1 (E2 701-step run)\n7,092,736 params\n701 steps, 1.99 epochs\nn=3",
    ], fontsize=7.7)
    axb.set_ylim(0, 48)
    axb.set_yticks(np.arange(0, 50, 10))
    axb.set_ylabel("Value-known content accuracy (%) - test split")
    axb.set_title("B. Equal-epoch context (~2.0 ep; schedule differs) - NOT the primary 600-step bars\nsteps differ (484 vs 701); architecture not matched", fontsize=9.7)
    axb.grid(axis="y", alpha=0.28, linestyle="--"); axb.set_axisbelow(True)
    axb.text(0.5, 0.965, "Do not substitute E2 RTF_FLAT (33.68%) for the\nmatched 600-step RTF_FLAT row (31.91%) in Panel A.",
             transform=axb.transAxes, ha="center", va="top", fontsize=7.6, color="#555555",
             bbox=dict(facecolor="#FFF8E8", edgecolor="#D6B06E", boxstyle="round,pad=0.35"))
    # Panel C BPB comparability
    axc = fig.add_subplot(gs[0, 2])
    bpb = float(pa.loc["BPE_2K_CAP_7M", "bpb_mean"]); bpbsd = float(pa.loc["BPE_2K_CAP_7M", "bpb_sd"])
    axc.bar([0], [bpb], width=0.5, color=ARM_COLOR["BPE_2K"], edgecolor="#222222", linewidth=0.8,
            yerr=[bpbsd], capsize=5, error_kw=dict(ecolor="#333333", lw=1.1, capthick=1.1))
    axc.text(0, bpb + bpbsd + 0.07, f"{bpb:.4f}\n\u00b1{bpbsd:.4f} BPB", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    log_plot("Fig06", csv_name, {"panel": "matched_600_step_primary", "arm_id": "BPE_2K_CAP_7M"}, bpb, "BPB mean")
    log_plot("Fig06", csv_name, {"panel": "matched_600_step_primary", "arm_id": "BPE_2K_CAP_7M"}, bpbsd, "BPB SD")
    axc.add_patch(Rectangle((0.62, 0.36), 0.76, 1.08, facecolor="#FFF1F1", edgecolor="#B22222", linewidth=1.1, linestyle="--"))
    axc.text(1.0, 0.90, "NOT\nCOMPARABLE", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#8B1A1A")
    axc.text(1.0, 0.56, "RTF_FLAT 0.2.1 is lossy\n(0% byte-exact);\nno byte-exact BPB exists.", ha="center", va="center", fontsize=7.2, color="#8B1A1A")
    axc.set_xticks([0, 1])
    axc.set_xticklabels(["BPE_2K_CAP_7M\nlossless: MEASURED", "RTF_FLAT 0.2.1\nlossy: NOT COMPARABLE"], fontsize=8.1)
    axc.set_xlim(-0.55, 1.55)
    axc.set_ylim(0, 2.35)
    axc.set_ylabel("BPB (bits per byte; lower is better)")
    axc.set_title("C. BPB comparability at ~7.1M total params\nBPB only defined for lossless tokenizations", fontsize=10.0)
    axc.grid(axis="y", alpha=0.28, linestyle="--"); axc.set_axisbelow(True)
    fig.text(0.055, 0.136,
             "Primary contrast: nominal 600 steps, ~7.1M total params (BPE 7,107,840; RTF 7,092,736) - TOTAL-PARAMETER-MATCHED ONLY; ARCHITECTURE NOT MATCHED (E3 d_model=320, n_layers=5, ffn=1344; shared core 6,452,480 vs 3,225,088). Value-known test accuracy is a near tie (31.87% \u00b1 0.26 vs 31.91% \u00b1 0.30; n=3 vs n=5). Exposures differ (2.46 vs 1.70 epochs); no formal equivalence test was performed in Phase 10.",
             fontsize=7.4, color="#444444")
    fig.text(0.055, 0.104,
             "Value-known accuracy is a tokenization-dependent descriptive content-position accuracy, NOT a general fairness anchor: it excludes structural T/R and UNK/special positions, so denominators differ (GSM8K targets: BPE_2K_CAP_7M 249,841 of 251,156 scored tokens; RTF_FLAT 201,226 of 411,528).",
             fontsize=7.4, color="#444444")
    fig.text(0.055, 0.072,
             "BPB: BPE_2K_CAP_7M is lossless and measured (1.7898 \u00b1 0.0060 BPB). RTF_FLAT 0.2.1 is lossy (0% byte-exact source roundtrip), so BPB is NOT COMPARABLE. Overall RTF accuracy (57.39%) is structurally inflated: 49.95% of positions are T/R tags with 83.00% structural accuracy; use 31.91% value-known content accuracy (see Fig09), with the denominator caveat above.",
             fontsize=7.4, color="#444444")
    fig.text(0.055, 0.041,
             "Phase 10 source: Source_Data/Fig06_Phase6_Matched_Budget_Comparison.csv | Evidence: TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (E3 600/484 steps, E2 701 steps) and remediated_50run_eval.json (original RTF_FLAT 600 steps; the Panel A RTF row is the original 600-step checkpoint, NOT the E2 701-step run).",
             fontsize=6.9, color="#555555")
    fig.text(0.055, 0.015,
             "Split: test. Values are re-evaluated report-matched means. P6 lossy RTF_FLAT BPB = NOT_COMPARABLE in source evidence; no BPB value is imputed. Chart ID: Fig06 | CSV stem retained: Fig06_Phase6_Matched_Budget_Comparison.csv (legacy name; see qualifier).",
             fontsize=6.9, color="#555555")
    save_chart(fig, "Fig06_Phase6_Matched_Budget_Comparison")


def _metric_label(metric):
    return {
        "tokens_per_byte": ("tokens / byte", "lower is better", "{:.4f}"),
        "encode_mb_s": ("Encode (MB/s)", "higher is better", "{:.2f}"),
        "decode_mb_s": ("Decode (MB/s)", "higher is better", "{:.2f}"),
    }[metric]


def render_fig07():
    csv_name = "Fig07_Phase7_to_Phase8_Improvements.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(19.2, 15.2))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.88], left=0.06, right=0.985, top=0.80, bottom=0.145, wspace=0.46, hspace=0.64)
    fig.suptitle("Phase 7 Version to Phase 8 Version: Paired Lossless Improvement Summary (RTF and NRTF Separately)", y=0.986)
    fig.text(0.5, 0.952,
             "Same P8 idle-host harness (repeat=5, whole test split) used for both versions; exact lossless arms only. P7-version values are P8 re-benchmarks of the P7 tokenizer versions. P8-version values are current P8 versions.",
             ha="center", va="center", fontsize=9.7, color="#333333")
    handles = [
        Patch(facecolor="#E8E8E8", edgecolor="#222222", hatch=P6_HATCH, label="Phase 7 version (P8 re-benchmark)"),
        Patch(facecolor="#555555", edgecolor="#222222", label="Phase 8 version (P8 controlled)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.923), ncol=2, frameon=False, fontsize=8.6, columnspacing=2.6)
    color_pairs = {
        "RTF": ("#F2A65A", "#D95F02"),
        "NRTF": ("#7CC9B8", "#1B9E77"),
    }
    metric_specs = [
        ("tokens_per_byte", (0, 1.52), "tokens / UTF-8 byte"),
        ("encode_mb_s", (0, 16.8), "Encode throughput (MB/s)"),
        ("decode_mb_s", (0, 29.5), "Decode throughput (MB/s)"),
    ]
    panel_letters = [["A1", "A2", "A3"], ["B1", "B2", "B3"]]
    for r, arch in enumerate(["RTF", "NRTF"]):
        old_c, new_c = color_pairs[arch]
        for c, (metric, (ymin, ymax), ylab) in enumerate(metric_specs):
            ax = fig.add_subplot(gs[r, 2 * c:2 * c + 2])
            sub = df[(df["architecture"] == arch) & (df["metric"] == metric)].set_index("dataset").reindex(DS_ORDER)
            x = np.arange(3)
            w = 0.34
            oldv = sub["phase7_value"].astype(float).values
            newv = sub["phase8_value"].astype(float).values
            olds = sub["phase7_sd"].values
            news = sub["phase8_sd"].values
            err_old = [0.0 if pd.isna(v) else float(v) for v in olds]
            err_new = [0.0 if pd.isna(v) else float(v) for v in news]
            bars_old = ax.bar(x - w / 2, oldv, width=w, color=old_c, edgecolor="#222222", linewidth=0.65,
                              hatch=P6_HATCH, yerr=err_old, capsize=3, error_kw=dict(ecolor="#444444", lw=0.8, capthick=0.8))
            bars_new = ax.bar(x + w / 2, newv, width=w, color=new_c, edgecolor="#222222", linewidth=0.65,
                              yerr=err_new, capsize=3, error_kw=dict(ecolor="#333333", lw=0.9, capthick=0.9))
            disp, direction, fmt = _metric_label(metric)
            for i, ds in enumerate(DS_ORDER):
                row = sub.loc[ds]
                v7 = float(row["phase7_value"]); v8 = float(row["phase8_value"])
                s7 = 0.0 if pd.isna(row["phase7_sd"]) else float(row["phase7_sd"])
                s8 = 0.0 if pd.isna(row["phase8_sd"]) else float(row["phase8_sd"])
                pad = (ymax - ymin) * 0.018
                ax.text(x[i] - w / 2, v7 + s7 + pad, fmt.format(v7), ha="center", va="bottom", fontsize=6.0, color="#333333")
                ax.text(x[i] + w / 2, v8 + s8 + pad, fmt.format(v8), ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#111111")
                delta = v8 - v7
                pct = (delta / v7 * 100.0) if v7 != 0 else np.nan
                favorable = (delta < -1e-12) if direction == "lower is better" else (delta > 1e-12)
                neutral = abs(delta) <= 1e-12
                col = "#1B6B3A" if favorable else ("#8B1A1A" if not neutral else "#555555")
                txt = "0.0%" if neutral else f"{pct:+.1f}%"
                ax.text(x[i], ymax * 0.94, txt, ha="center", va="top", fontsize=7.8, fontweight="bold", color=col)
                log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": metric}, v7, "phase7_value")
                log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": metric}, v8, "phase8_value")
            ax.set_title(f"{panel_letters[r][c]}. {arch}: {disp}\n({direction}; label = % change, green = improvement)", fontsize=9.5, pad=6)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{DS_LABEL[d]}\n({DS_DOCS[d]} docs)" for d in DS_ORDER], fontsize=7.6)
            ax.set_ylim(ymin, ymax)
            ax.set_ylabel(ylab)
            ax.grid(axis="y", alpha=0.28, linestyle="--")
            ax.set_axisbelow(True)
    # Bottom left: losslessness
    axe = fig.add_subplot(gs[2, 0:3])
    x = np.arange(3)
    w = 0.19
    exact_specs = [("RTF", "RTF_0_3_0_EXACT", -1.5, "#F2A65A", P6_HATCH, "RTF P7 ver"),
                   ("RTF", "RTF_0_4_0_EXACT", -0.5, "#D95F02", "", "RTF P8 ver"),
                   ("NRTF", "NRTF_0_2_0_EXACT", 0.5, "#7CC9B8", P6_HATCH, "NRTF P7 ver"),
                   ("NRTF", "NRTF_0_3_0_EXACT", 1.5, "#1B9E77", "", "NRTF P8 ver")]
    for arch, aid, off, col, hatch, lab in exact_specs:
        vals = []
        for ds in DS_ORDER:
            row = df[(df["architecture"] == arch) & (df["dataset"] == ds) & (df["metric"] == "exact_byte_pct")].iloc[0]
            # phase7_arm_id distinguishes old vs new
            if (aid.endswith("0_3_0_EXACT") and "0_3_0" not in str(row["phase7_arm_id"]) and arch == "RTF") or \
               (aid.endswith("0_4_0_EXACT") and "0_4_0" not in str(row["phase8_arm_id"])):
                pass
            vals.append(row)
        # Select value by matching phase arm id
        series = []
        for ds in DS_ORDER:
            row = df[(df["architecture"] == arch) & (df["dataset"] == ds) & (df["metric"] == "exact_byte_pct")].iloc[0]
            is_old = "0_3_0" in str(row["phase7_arm_id"]) if arch == "RTF" else "0_2_0" in str(row["phase7_arm_id"])
            target_old = aid in ("RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT")
            val = float(row["phase7_value"] if target_old else row["phase8_value"])
            series.append(val)
        pos = x + off * w
        axe.bar(pos, series, width=w * 0.92, color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch, label=lab)
        for i, ds in enumerate(DS_ORDER):
            if abs(off) == 1.5 or abs(off) == 0.5:
                pass
        # label once per group at the center
    for i, ds in enumerate(DS_ORDER):
        axe.text(x[i], 102.0, "100% \u2192 100%\n(0.0 pp change)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1B6B3A")
        for arch, aid_old, aid_new in [("RTF", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT"), ("NRTF", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT")]:
            row = df[(df["architecture"] == arch) & (df["dataset"] == ds) & (df["metric"] == "exact_byte_pct")].iloc[0]
            assert str(row["phase7_arm_id"]) == aid_old and str(row["phase8_arm_id"]) == aid_new
            log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": "exact_byte_pct"}, float(row["phase7_value"]), "phase7_value")
            log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": "exact_byte_pct"}, float(row["phase8_value"]), "phase8_value")
    axe.set_title("C. Losslessness: byte-exact SHA-256 parity (% documents; higher is better)", fontsize=10.2)
    axe.set_xticks(x)
    axe.set_xticklabels([f"{DS_LABEL[d]} ({DS_DOCS[d]} docs)" for d in DS_ORDER], fontsize=8.2)
    axe.set_ylim(0, 142)
    axe.set_yticks([0, 25, 50, 75, 100])
    axe.set_ylabel("Byte-exact documents (%)")
    axe.legend(loc="upper center", ncol=4, fontsize=6.6, frameon=True, bbox_to_anchor=(0.5, 1.005),
               handlelength=1.3, columnspacing=0.9, borderpad=0.35)
    axe.grid(axis="y", alpha=0.28, linestyle="--"); axe.set_axisbelow(True)
    # Bottom right: OOV
    axo = fig.add_subplot(gs[2, 3:6])
    for arch, aid_old, aid_new, col_old, col_new in [
        ("RTF", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "#F2A65A", "#D95F02"),
        ("NRTF", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT", "#7CC9B8", "#1B9E77"),
    ]:
        for ds in DS_ORDER:
            row = df[(df["architecture"] == arch) & (df["dataset"] == ds) & (df["metric"] == "oov_pct")].iloc[0]
            assert str(row["phase7_arm_id"]) == aid_old and str(row["phase8_arm_id"]) == aid_new
            assert abs(float(row["phase7_value"])) < 1e-12 and abs(float(row["phase8_value"])) < 1e-12
            log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": "oov_pct"}, float(row["phase7_value"]), "phase7_value")
            log_plot("Fig07", csv_name, {"architecture": arch, "dataset": ds, "metric": "oov_pct"}, float(row["phase8_value"]), "phase8_value")
        for i, ds in enumerate(DS_ORDER):
            axo.scatter([i - 0.15 if arch == "RTF" else i + 0.15], [0.0], marker="o" if arch == "RTF" else "s",
                        s=46, facecolor=col_new, edgecolor="#222222", zorder=4)
    for i, ds in enumerate(DS_ORDER):
        axo.text(i, 0.12, "RTF 0% \u2192 0%\nNRTF 0% \u2192 0%", ha="center", va="bottom", fontsize=7.7, color="#1B6B3A", fontweight="bold")
    axo.set_title("D. OOV rate: 0% \u2192 0% for all six exact pairs (% of test tokens; lower is better)", fontsize=10.0)
    axo.set_xticks(x)
    axo.set_xticklabels([f"{DS_LABEL[d]} ({DS_DOCS[d]} docs)" for d in DS_ORDER], fontsize=8.2)
    axo.set_xlim(-0.55, 2.55)
    axo.set_ylim(0, 2.2)
    axo.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    axo.set_ylabel("OOV / UNK rate (%)")
    axo.grid(axis="y", alpha=0.28, linestyle="--"); axo.set_axisbelow(True)
    axo.text(0.5, 0.94, "All 12 exact-arm OOV means are 0.00%, so zero markers and labels are drawn at the baseline.\nOOV is 0% because UTF-8 byte fallback absorbs unseen strings; fallback shares differ (see Fig05).",
             transform=axo.transAxes, ha="center", va="top", fontsize=7.4, color="#333333",
             bbox=dict(facecolor="#F3FAF5", edgecolor="#7FB78B", boxstyle="round,pad=0.35"))
    fig.text(0.06, 0.078,
             "Reading notes: top panels show P7-version -> P8-version means; green percentages denote favorable change after respecting metric direction. Error bars where available are \u00b11 SD (P8 benchmark repeat-level SD across repeated measurements per arm; not seed SD). NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE; canonical rights NOT_VALIDATED.",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.045,
             "Scope: exact lossless arms only (RTF 0.3.0 -> RTF 0.4.0; NRTF 0.2.0* -> NRTF 0.3.0*), all on the same P8 idle-host harness. Phase 7 original (non-idle) timings are NOT mixed into these paired percent changes; only P8 re-benchmarks are compared.",
             fontsize=7.5, color="#444444")
    fig.text(0.06, 0.016,
             "Phase 10 source: Source_Data/Fig07_Phase7_to_Phase8_Improvements.csv | Evidence: TBAF_PHASE8_FINAL_CLOSURE_001 benchmark, reconstruction and OOV CSVs; see PHASE10_PHASE8_ANALYSIS.md. Chart ID: Fig07.",
             fontsize=7.2, color="#555555")
    save_chart(fig, "Fig07_Phase7_To_Phase8_Improvements")


def render_fig08():
    csv_name = "Fig08_LM_BPB_and_Parameter_Budget.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(19.2, 9.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.06], left=0.055, right=0.985, top=0.795, bottom=0.235, wspace=0.27)
    fig.suptitle("Language-Model BPB and Parameter Budget: BPB Alongside Parameters and Training Exposure", y=0.985)
    fig.text(0.5, 0.950,
             "Test split. Error bars = \u00b11 SD across seeds (P6 n=5; P7/P8 n=3). Phase, dataset and evaluation coverage differ; read BPB together with parameter count and epochs, not as a simple tokenizer ranking.",
             ha="center", va="center", fontsize=9.7, color="#333333")
    fig.text(0.5, 0.894,
             "NOT a controlled tokenizer-only comparison: tokenizers, phases, parameter budgets, exposures and dataset coverage differ. Numerical ordering does not establish tokenizer superiority.",
             ha="center", va="center", fontsize=10.2, fontweight="bold", color="#8B1A1A",
             bbox=dict(facecolor="#FFF1E6", edgecolor="#B22222", boxstyle="round,pad=0.4", linewidth=1.1))
    arm_order_gsm = ["BYTE_260", "BPE_2K", "BPE_2K_CAP_7M", "RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"]
    arm_order_std = ["BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"]
    arm_display = {
        "BYTE_260": ("BYTE_260", "P6 ref"),
        "BPE_2K": ("BPE_2K", "P6 ref"),
        "BPE_2K_CAP_7M": ("BPE_2K_CAP_7M", "P6 E3 control"),
        "RTF_0_3_0_EXACT": ("RTF 0.3.0 exact", "P7"),
        "NRTF_0_2_0_EXACT": ("NRTF 0.2.0* exact", "P7"),
        "RTF_0_4_0_EXACT": ("RTF 0.4.0 exact", "P8"),
        "NRTF_0_3_0_EXACT": ("NRTF 0.3.0* exact", "P8"),
    }
    arm_color_full = dict(ARM_COLOR)
    arm_color_full["BPE_2K_CAP_7M"] = "#2B4C7E"

    def draw_bpb_panels(ax, ds, order, title, ymax):
        sub = df[(df["dataset"] == ds) & (df["status"] == "MEASURED")].set_index("arm_id").reindex(order)
        x = np.arange(len(order))
        vals = sub["test_bpb_mean"].astype(float).values
        sds = sub["test_bpb_sd"].astype(float).values
        cols = [arm_color_full[a] for a in order]
        hatches = [P6_HATCH if str(sub.loc[a, "phase"]) == "P6" else "" for a in order]
        bars = ax.bar(x, vals, width=0.66, color=cols, edgecolor="#222222", linewidth=0.7,
                      yerr=sds, capsize=4, error_kw=dict(ecolor="#333333", lw=1.0, capthick=1.0))
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        labels = []
        for i, a in enumerate(order):
            row = sub.loc[a]
            v = float(row["test_bpb_mean"]); sd = float(row["test_bpb_sd"])
            ax.text(x[i], v + sd + ymax * 0.018, f"{v:.4f}\n\u00b1{sd:.4f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", linespacing=0.95)
            log_plot("Fig08", csv_name, {"dataset": ds, "arm_id": a}, v, "test_bpb_mean")
            log_plot("Fig08", csv_name, {"dataset": ds, "arm_id": a}, sd, "test_bpb_sd")
            short, ph = arm_display[a]
            labels.append(
                f"{short.replace(' exact', '')}\n{ph}, n={int(float(row['n_seeds']))}\n"
                f"{float(row['total_params'])/1e6:.2f}M params\n{float(row['train_corpus_epochs']):.2f} epochs"
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.7)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Test BPB (bits per byte; lower is better)")
        ax.set_title(title, fontsize=10.3)
        ax.grid(axis="y", alpha=0.28, linestyle="--"); ax.set_axisbelow(True)
        return sub

    axa = fig.add_subplot(gs[0, 0])
    draw_bpb_panels(axa, "gsm8k_main", arm_order_gsm, "A. GSM8K (main) - measured arms", 3.55)
    axa.text(0.98, 0.97, "P8 RTF 0.4.0 / NRTF 0.3.0* on GSM8K:\nNOT MEASURED (P8 LM check = CPython only)",
             transform=axa.transAxes, ha="right", va="top", fontsize=7.2, color="#8B1A1A",
             bbox=dict(facecolor="#FFF1F1", edgecolor="#C97A7A", boxstyle="round,pad=0.35"))
    axb = fig.add_subplot(gs[0, 1])
    draw_bpb_panels(axb, "cpython_stdlib", arm_order_std, "B. CPython Stdlib - measured arms", 3.55)
    axb.text(0.02, 0.97, "P6 refs (hatched) are NOT P8 joint re-runs;\nP8 has no BYTE/BPE joint re-run.",
             transform=axb.transAxes, ha="left", va="top", fontsize=7.1, color="#555555",
             bbox=dict(facecolor="#F7F9FC", edgecolor="#B8C4D6", boxstyle="round,pad=0.3"))
    # Panel C scatter
    axc = fig.add_subplot(gs[0, 2])
    meas = df[df["status"] == "MEASURED"]
    marker_map = {"gsm8k_main": "o", "cpython_stdlib": "s"}
    for _, row in meas.iterrows():
        ds = row["dataset"]; aid = row["arm_id"]
        col = arm_color_full[aid]
        is_p6 = str(row["phase"]) == "P6"
        axc.errorbar(float(row["total_params"]) / 1e6, float(row["test_bpb_mean"]),
                     yerr=float(row["test_bpb_sd"]), fmt=marker_map[ds], markersize=8.0,
                     color=col, markerfacecolor=("none" if is_p6 else col), markeredgecolor=col,
                     markeredgewidth=1.8, ecolor="#666666", elinewidth=0.9, capsize=2.5, alpha=0.92, zorder=4)
        log_plot("Fig08", csv_name, {"dataset": ds, "arm_id": aid}, float(row["test_bpb_mean"]), "test_bpb_mean")
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#6B7280", markeredgecolor="#6B7280", markersize=7, label="BYTE_260 (P6 ref)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#3B6FB6", markeredgecolor="#3B6FB6", markersize=7, label="BPE_2K (P6 ref)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2B4C7E", markeredgecolor="#2B4C7E", markersize=7, label="BPE_2K_CAP_7M (P6 E3)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F2A65A", markeredgecolor="#F2A65A", markersize=7, label="RTF 0.3.0 (P7)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D95F02", markeredgecolor="#D95F02", markersize=7, label="RTF 0.4.0 (P8)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7CC9B8", markeredgecolor="#7CC9B8", markersize=7, label="NRTF 0.2.0* (P7)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1B9E77", markeredgecolor="#1B9E77", markersize=7, label="NRTF 0.3.0* (P8)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#444444", markersize=7, label="GSM8K point (circle; P6 refs hollow)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor="#444444", markersize=7, label="CPython point (square; P6 refs hollow)"),
    ]
    axc.legend(handles=legend_handles, loc="upper right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#BBBBBB", labelspacing=0.32, borderpad=0.45)
    axc.set_xlim(2.7, 14.2)
    axc.set_ylim(1.65, 3.15)
    axc.set_xlabel("Total trainable LM parameters (millions)")
    axc.set_ylabel("Test BPB (bits per byte; lower is better)")
    axc.set_title("C. BPB vs parameter budget (all measured arms)", fontsize=10.3)
    axc.grid(alpha=0.28, linestyle="--"); axc.set_axisbelow(True)
    fig.text(0.055, 0.124,
             "Reading notes: BPB is test-split bits per byte (negative log-likelihood over 256-token non-overlapping chunks; first token of each chunk never scored; denominator = all raw test bytes; BPB over scored tokens against raw test bytes, not a complete raw-stream likelihood). P6 BYTE/BPE are reference baselines carried forward, not P8 joint re-runs.",
             fontsize=7.2, color="#444444")
    fig.text(0.055, 0.100,
             "All arms except E3 share a 3,225,088 LM core; E3 widens the backbone to a 6,452,480 shared core (embedding/head 655,360 vs 3,867,648 = -3,212,288 vs RTF_FLAT; total +15,104 params = 7,107,840). E3 is total-parameter-matched only, NOT architecture-matched; the 0.0435 pp near tie is not a capacity-matched tokenizer win. P8 provides only CPython Stdlib bounded LM runs (RTF 0.4.0, NRTF 0.3.0*); P8 GSM8K/MBPP LM is NOT MEASURED. P6 refs are hollow markers in Panel C.",
             fontsize=7.2, color="#444444")
    fig.text(0.055, 0.072,
             "Confounders: tokenizer/version, total parameters, epochs, dataset and phase are not jointly matched across these arms (e.g. CPython epochs 0.55-1.38; GSM8K epochs 1.08-2.47). Lower BPB is therefore a descriptive measurement, not evidence of tokenizer superiority. NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE.",
             fontsize=7.4, color="#444444")
    fig.text(0.055, 0.044,
             "Phase 10 source: Source_Data/Fig08_LM_BPB_and_Parameter_Budget.csv | Evidence: remediated_50run_eval.json; PHASE6_REMEDIATION_RESULTS.json (E3); phase7_lm_runs.json; phase8_lm_bounded_runs.json (all test-split values).",
             fontsize=7.1, color="#555555")
    fig.text(0.055, 0.016,
             "Chart ID: Fig08 | Units: BPB (bits/byte), millions of params, epochs | Missing P8 GSM8K/MBPP entries are explicitly NOT MEASURED and imputed nowhere.",
             fontsize=7.0, color="#555555")
    save_chart(fig, "Fig08_LM_BPB_And_Parameter_Budget")


def render_fig09():
    csv_name = "Fig09_Structural_Tag_Inflation.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(16.8, 12.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.25], left=0.065, right=0.985, top=0.795, bottom=0.195, wspace=0.20, hspace=0.40)
    fig.suptitle("Structural-Tag Inflation of RTF Overall Accuracy: Position Composition and Accuracy Interpretation", y=0.986)
    fig.text(0.5, 0.948,
             "Phase 6 re-evaluated original RTF_FLAT 0.2.1 checkpoints (n=5, test split). RTF token streams alternate predictable structural T:/R: tags with content tokens; overall top-1 accuracy mixes both position types.",
             ha="center", va="center", fontsize=9.8, color="#333333")
    handles = [
        Patch(facecolor="#D95F02", edgecolor="#222222", label="Structural T/R positions"),
        Patch(facecolor="#3B6FB6", edgecolor="#222222", label="Value-known content positions"),
        Patch(facecolor="#B8B8B8", edgecolor="#222222", label="Other (UNK / EOS / special)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.917), ncol=3, frameon=False, fontsize=8.8, columnspacing=2.2)
    for idx, ds in enumerate(["gsm8k_main", "cpython_stdlib"]):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[(df["panel"] == "position_composition") & (df["dataset"] == ds)].set_index("metric")
        segs = [
            ("structural_T_R_share_pct", "#D95F02", "Structural T/R"),
            ("value_known_share_pct", "#3B6FB6", "Value-known content"),
            ("other_unk_eos_share_pct", "#B8B8B8", "Other (UNK/EOS/special)"),
        ]
        left = 0.0
        for metric, col, lab in segs:
            v = float(sub.loc[metric, "value_pct"])
            ax.barh([0], [v], left=[left], height=0.42, color=col, edgecolor="white", linewidth=1.0)
            if v >= 10:
                ax.text(left + v / 2, 0.0, f"{v:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10.0)
            else:
                ax.text(min(left + v / 2 + 2, 96), 0.34, f"other {v:.2f}%", ha="center", va="bottom", color="#555555", fontsize=8.2)
            log_plot("Fig09", csv_name, {"panel": "position_composition", "dataset": ds, "arm": "RTF_FLAT", "metric": metric}, v, "value_pct")
            left += v
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, 0.75)
        ax.set_yticks([])
        ax.set_xlabel("% of scored test positions")
        panel = "A" if idx == 0 else "B"
        ax.set_title(f"{panel}. RTF_FLAT position composition - {DS_LABEL[ds]}\nn=5, test split, lossy RTF 0.2.1", fontsize=10.4)
        ax.grid(axis="x", alpha=0.25, linestyle="--"); ax.set_axisbelow(True)
        ax.text(0.5, 0.94, f"Structural share = {float(sub.loc['structural_T_R_share_pct','value_pct']):.2f}% of scored positions",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.4, color="#8B1A1A", fontweight="bold",
                bbox=dict(facecolor="#FFF4E8", edgecolor="#D99A5B", boxstyle="round,pad=0.3"))
    accuracy_order = ["RTF_FLAT", "RTF_FLAT", "RTF_FLAT", "BYTE_260", "BPE_2K"]
    accuracy_metrics = ["overall_top1_acc_pct", "structural_top1_acc_pct", "value_known_acc_pct", "value_known_acc_pct", "value_known_acc_pct"]
    accuracy_labels = ["RTF_FLAT\noverall top-1\n(INFLATED)", "RTF_FLAT\nstructural T/R\nacc", "RTF_FLAT\nvalue-known\ncontent acc", "BYTE_260\nvalue-known\ncontent acc", "BPE_2K\nvalue-known\ncontent acc"]
    accuracy_colors = ["#F2A65A", "#D95F02", "#B35806", "#6B7280", "#3B6FB6"]
    accuracy_hatches = ["//", "", "", "", ""]
    for idx, ds in enumerate(["gsm8k_main", "cpython_stdlib"]):
        ax = fig.add_subplot(gs[1, idx])
        subset = df[(df["panel"] == "accuracy") & (df["dataset"] == ds)]
        vals = []
        for arm, metric in zip(accuracy_order, accuracy_metrics):
            row = subset[(subset["arm"] == arm) & (subset["metric"] == metric)].iloc[0]
            v = float(row["value_pct"]); vals.append(v)
            log_plot("Fig09", csv_name, {"panel": "accuracy", "dataset": ds, "arm": arm, "metric": metric}, v, "value_pct")
        x = np.arange(5)
        bars = ax.bar(x, vals, width=0.64, color=accuracy_colors, edgecolor="#222222", linewidth=0.75)
        for b, h in zip(bars, accuracy_hatches):
            b.set_hatch(h)
        for i, v in enumerate(vals):
            ax.text(x[i], v + 1.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.7, fontweight="bold")
        overall = vals[0]; vk = vals[2]; gap = overall - vk
        ax.plot([-0.35, 2.15], [overall, overall], color="#8B1A1A", lw=1.0, ls="--")
        ax.annotate("", xy=(2.03, vk), xytext=(2.03, overall),
                    arrowprops=dict(arrowstyle="<->", color="#8B1A1A", lw=1.3))
        ax.text(2.24, overall + 3.5, f"structural\ninflation gap\n+{gap:.2f} pp", ha="left", va="bottom",
                fontsize=8.2, fontweight="bold", color="#8B1A1A")
        ax.set_xticks(x)
        ax.set_xticklabels(accuracy_labels, fontsize=7.5)
        ax.set_ylim(0, 106)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("Top-1 accuracy (%) - test split")
        panel = "C" if idx == 0 else "D"
        ax.set_title(f"{panel}. Accuracy decomposition - {DS_LABEL[ds]}", fontsize=10.4)
        ax.grid(axis="y", alpha=0.28, linestyle="--"); ax.set_axisbelow(True)
        ax.text(0.985, 0.965, "~50% of positions are structural T/R tags;\nstructural accuracy is high because tags are predictable.\nValue-known content accuracy is tokenization-dependent\n(descriptive content-position only; denominators differ).",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color="#333333",
                bbox=dict(facecolor="#F7F9FC", edgecolor="#B8C4D6", boxstyle="round,pad=0.35"))
    # V2 footnote values from source data
    v2 = df[df["panel"] == "v2_annotation"].set_index(["dataset", "metric"])
    def v2v(ds, m):
        val = float(v2.loc[(ds, m), "value_pct"])
        log_plot("Fig09", csv_name, {"panel": "v2_annotation", "dataset": ds, "arm": "RTF_FACTORED_V2", "metric": m}, val, "value_pct")
        return val
    fig.text(0.065, 0.117,
             f"V2 robustness check (RTF_FACTORED_V2, E1 n=3, chain-rule model-side factoring): the pattern persists - GSM8K overall {v2v('gsm8k_main','overall_top1_acc_pct'):.2f}% (structural {v2v('gsm8k_main','structural_top1_acc_pct'):.2f}%, value-known {v2v('gsm8k_main','value_known_acc_pct'):.2f}%); CPython Stdlib overall {v2v('cpython_stdlib','overall_top1_acc_pct'):.2f}% (structural {v2v('cpython_stdlib','structural_top1_acc_pct'):.2f}%, value-known {v2v('cpython_stdlib','value_known_acc_pct'):.2f}%).",
             fontsize=7.9, color="#444444")
    fig.text(0.065, 0.083,
             "Interpretation: RTF_FLAT overall top-1 accuracy (57.39% GSM8K; 55.67% CPython) is inflated by ~50% structural T/R positions answered at 83.00% / 74.13%. Value-known content accuracy is a tokenization-dependent descriptive content-position metric (excludes structural T/R and UNK/special positions), NOT a general fairness anchor: denominators and target counts differ across arms (GSM8K targets: RTF_FLAT 201,226 of 411,528 scored tokens; BYTE_260 727,372 of 728,686; BPE_2K 249,841 of 251,156).",
             fontsize=7.3, color="#444444")
    fig.text(0.065, 0.060,
             "CPython targets: RTF_FLAT 155,244 of 336,608 scored tokens; BYTE_260 1,296,026 of 1,296,203; BPE_2K 427,448 of 427,626. Descriptively (no tokenizer-family ranking): RTF_FLAT (31.91% / 40.10%) is below BYTE_260 (40.16% / 45.91%), near BPE_2K on GSM8K (28.84%) and above BPE_2K on CPython (26.11%). RTF_FLAT is lossy; no BPB exists.",
             fontsize=7.3, color="#444444")
    fig.text(0.065, 0.036,
             "Phase 10 source: Source_Data/Fig09_Structural_Tag_Inflation.csv | Evidence: TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (original RTF_FLAT/BYTE/BPE test split, n=5) and PHASE6_REMEDIATION_RESULTS.json (E1 V2, n=3).",
             fontsize=7.1, color="#555555")
    fig.text(0.065, 0.014,
             "Chart ID: Fig09 | Units: % of scored test positions; % top-1 accuracy | No values imputed. Split: test (report-matched).",
             fontsize=7.0, color="#555555")
    save_chart(fig, "Fig09_Structural_Tag_Inflation")


def render_fig10():
    csv_name = "Fig10_Tokenizer_Tradeoff_Dashboard.csv"
    df = pd.read_csv(SRC / csv_name)
    fig = plt.figure(figsize=(19.5, 12.0))
    fig.suptitle("Tokenizer Trade-off Dashboard: Evidence Across Efficiency, Losslessness, Throughput, LM BPB, Accuracy, Limits and Governance", y=0.986)
    fig.text(0.5, 0.950,
             "CPython Stdlib evidence unless noted. Read column-wise; cells show measured values with condition labels. P6 BYTE/BPE are reference baselines; P7/P8 RTF and NRTF* are separate phases/versions.",
             ha="center", va="center", fontsize=9.6, color="#333333")
    fig.text(0.5, 0.902,
             "NO COMBINED / COMPOSITE SCORE IS COMPUTED. Trade-offs are application-dependent; P6 reference throughput and P8 controlled throughput use different harnesses and must not be ranked against each other.",
             ha="center", va="center", fontsize=9.8, fontweight="bold", color="#8B1A1A",
             bbox=dict(facecolor="#FFF1E6", edgecolor="#B22222", boxstyle="round,pad=0.4", linewidth=1.1))
    ax = fig.add_axes([0.018, 0.135, 0.964, 0.695])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    cols = [
        ("arm", "Arm / version\n(phase)", 0.128),
        ("tok", "Tokens / UTF-8 byte\nCPython (lower better)", 0.102),
        ("loss", "Lossless\nreconstruction", 0.088),
        ("thr", "Throughput MB/s (higher better)\ncondition-labelled", 0.178),
        ("bpb", "LM BPB CPython\n(lower better)", 0.104),
        ("acc", "LM value-known acc CPython\n(higher better)", 0.112),
        ("lim", "Computational / LM limits\n(CPython unless noted)", 0.152),
        ("gov", "Governance status", 0.136),
    ]
    assert abs(sum(c[2] for c in cols) - 1.0) < 1e-6
    hh = 0.105
    nrows = len(df)
    rh = (1.0 - hh) / nrows
    header_colors = {
        "arm": "#1F3A5F", "tok": "#1F3A5F", "loss": "#1F3A5F", "thr": "#1F3A5F",
        "bpb": "#1F3A5F", "acc": "#1F3A5F", "lim": "#1F3A5F", "gov": "#4A2A2A",
    }
    x = 0.0
    for key, title, w in cols:
        ax.add_patch(Rectangle((x, 1 - hh), w, hh, facecolor=header_colors[key], edgecolor="white", linewidth=1.1))
        ax.text(x + w / 2, 1 - hh / 2, title, ha="center", va="center", fontsize=7.7, fontweight="bold", color="white", linespacing=1.15)
        x += w

    def fmt_thr(row):
        if pd.notna(row["encode_p8_controlled_mb_s"]) and pd.notna(row["decode_p8_controlled_mb_s"]):
            return (f"Enc {row['encode_p8_controlled_mb_s']:.2f} | Dec {row['decode_p8_controlled_mb_s']:.2f}\n"
                    f"P8 controlled (idle, repeat=5)")
        enc = float(row["encode_p6_ref_mb_s"]); dec = float(row["decode_p6_ref_mb_s"])
        base = f"Enc {enc:.2f} | Dec {dec:.2f}\nP6 ref (N=500 batch; other harness)"
        if str(row["arm_id"]) == "BPE_2K":
            base += "\nRust batch: Enc 10.01 | Dec 18.07"
        return base

    def fmt_limits(row):
        arm = str(row["arm_id"])
        if arm == "BYTE_260":
            return "LM: 3.29M params; 0.55 ep\nTrain 204s; peak ~155 MB"
        if arm == "BPE_2K":
            return "LM: 3.75M params; 1.62 ep\nTrain 162s; peak ~177 MB"
        if arm == "RTF_0_3_0_EXACT":
            return "LM: 10.81M params; 0.57 ep\nTrain 430s; peak VRAM n/r"
        if arm == "RTF_0_4_0_EXACT":
            return "LM: 13.08M params; 0.88 ep\nTrain 388s; peak ~1194 MB"
        if arm == "NRTF_0_2_0_EXACT":
            return "LM: 5.32M params; 1.14 ep\nTrain 194s; peak VRAM n/r"
        if arm == "NRTF_0_3_0_EXACT":
            return "LM: 5.32M params; 1.38 ep\nTrain 176s; peak ~337 MB"
        return ""

    def fmt_arm(row):
        stage = {
            "BYTE_260": "P6 reference baseline",
            "BPE_2K": "P6 reference baseline",
            "RTF_0_3_0_EXACT": "P7 exact candidate",
            "RTF_0_4_0_EXACT": "P8 current exact candidate",
            "NRTF_0_2_0_EXACT": "P7 exact prototype*",
            "NRTF_0_3_0_EXACT": "P8 current prototype*",
        }[str(row["arm_id"])]
        return f"{row['version_label']}\n({stage})"

    def fmt_gov(row):
        arm = str(row["arm_id"])
        if arm == "BYTE_260":
            return "P6 lossless ref baseline;\nP8: not re-run"
        if arm == "BPE_2K":
            return "P6 lossless ref baseline;\nP8: not re-run"
        if arm == "RTF_0_3_0_EXACT":
            return "P7 improved candidate\n(baseline path preserved)"
        if arm == "RTF_0_4_0_EXACT":
            return "P8 validated engineering\ncandidate; canonical RTF 0.2.1\npreserved untouched"
        if arm == "NRTF_0_2_0_EXACT":
            return "NON_CANONICAL_INTERNAL_\nPROTOTYPE_0_2_0; canonical\nrights NOT_VALIDATED; P7 raw\nJSON label mis-tag corrected\nin Phase 10 annotation only"
        return "NON_CANONICAL_INTERNAL_\nPROTOTYPE_0_3_0; canonical\nrights NOT_VALIDATED\n(G14 PARTIAL)"

    row_fills = {
        "BYTE_260": "#F1F3F5", "BPE_2K": "#EDF3FA",
        "RTF_0_3_0_EXACT": "#FFF6EB", "RTF_0_4_0_EXACT": "#FFF1E2",
        "NRTF_0_2_0_EXACT": "#EEF9F5", "NRTF_0_3_0_EXACT": "#E8F6F0",
    }
    stripe = {
        "BYTE_260": "#6B7280", "BPE_2K": "#3B6FB6",
        "RTF_0_3_0_EXACT": "#F2A65A", "RTF_0_4_0_EXACT": "#D95F02",
        "NRTF_0_2_0_EXACT": "#7CC9B8", "NRTF_0_3_0_EXACT": "#1B9E77",
    }
    gov_fill_override = {
        "RTF_0_4_0_EXACT": "#E6F3E8",
        "NRTF_0_3_0_EXACT": "#FBE4E4",
        "NRTF_0_2_0_EXACT": "#FCEFEF",
    }
    for ri, (_, row) in enumerate(df.iterrows()):
        arm = str(row["arm_id"])
        y = 1 - hh - (ri + 1) * rh
        base_fill = row_fills[arm]
        cells = {
            "arm": fmt_arm(row),
            "tok": f"{float(row['tokens_per_byte_cpython']):.3f}",
            "loss": f"{float(row['lossless_pct']):.0f}%\nbyte-exact\n(P8 SHA-256)" if arm not in ("BYTE_260", "BPE_2K") else "100%\n(P6 source\nround-trip)",
            "thr": fmt_thr(row),
            "bpb": f"{float(row['bpb_cpython_mean']):.4f}\n\u00b1 {float(row['bpb_cpython_sd']):.4f}",
            "acc": f"{float(row['value_known_acc_cpython_test_pct']):.2f}%\n\u00b1 {float(row['value_known_acc_sd_pct']):.2f} pp",
            "lim": fmt_limits(row),
            "gov": fmt_gov(row),
        }
        x = 0.0
        for key, title, w in cols:
            fill = base_fill
            if key == "gov" and arm in gov_fill_override:
                fill = gov_fill_override[arm]
            ax.add_patch(Rectangle((x, y), w, rh, facecolor=fill, edgecolor="#FFFFFF", linewidth=1.4))
            if key == "arm":
                ax.add_patch(Rectangle((x, y), 0.006, rh, facecolor=stripe[arm], edgecolor="none"))
            fs = 7.15 if key != "thr" else 7.0
            if key == "arm":
                fs = 7.45
            ax.text(x + 0.008 + (0.003 if key == "arm" else 0), y + rh / 2, cells[key],
                    ha="left", va="center", fontsize=fs, color="#111111", linespacing=1.22)
            x += w
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["tokens_per_byte_cpython"]), "tokens_per_byte_cpython")
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["lossless_pct"]), "lossless_pct")
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["bpb_cpython_mean"]), "bpb_cpython_mean")
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["bpb_cpython_sd"]), "bpb_cpython_sd")
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["value_known_acc_cpython_test_pct"]), "value_known_acc_cpython_test_pct")
        log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["value_known_acc_sd_pct"]), "value_known_acc_sd_pct")
        if pd.notna(row["encode_p8_controlled_mb_s"]):
            log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["encode_p8_controlled_mb_s"]), "encode_p8_controlled_mb_s")
            log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["decode_p8_controlled_mb_s"]), "decode_p8_controlled_mb_s")
        else:
            log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["encode_p6_ref_mb_s"]), "encode_p6_ref_mb_s")
            log_plot("Fig10", csv_name, {"arm_id": arm}, float(row["decode_p6_ref_mb_s"]), "decode_p6_ref_mb_s")
    # grid outer border
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#333333", linewidth=1.1))
    fig.text(0.025, 0.098,
             "No combined score: each column is a separate measurement dimension with its own direction and condition label. Tokens/byte, BPB and content accuracy are CPython Stdlib test-split values; BYTE/BPE throughput is a P6 reference harness (N=500 docs, different harness) and is NOT directly comparable with P7/P8 P8 controlled throughput (idle host, whole test split, repeat=5).",
             fontsize=7.35, color="#444444")
    fig.text(0.025, 0.066,
             "Coverage: P8 current RTF 0.4.0 / NRTF 0.3.0* LM runs cover CPython Stdlib only; P8 GSM8K/MBPP LM is NOT MEASURED. RTF lossy versions (0.2.1, 0.3.0 struct_bf) and NRTF lossy 0.1.0* are excluded because they are not lossless. P6 BYTE/BPE are references carried forward, not P8 joint re-runs.",
             fontsize=7.35, color="#444444")
    fig.text(0.025, 0.037,
             "Governance: NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE (0.2.0* P7; 0.3.0* P8); canonical rights/canonical acceptance NOT_VALIDATED (G14 PARTIAL). P7 raw JSON DEF-P7-01 mis-tag corrected only in Phase 10 presentation; original JSON untouched. P8 RTF 0.4.0 is an engineering candidate; canonical RTF 0.2.1 remains untouched.",
             fontsize=7.35, color="#444444")
    fig.text(0.025, 0.012,
             "Phase 10 source: Source_Data/Fig10_Tokenizer_Tradeoff_Dashboard.csv | Evidence: P6 Fig1/Fig2, remediated_50run_eval.json, remediated_cpu_scaling.csv; P7 intrinsic CSVs + phase7_lm_runs.json; P8 benchmark/reconstruction/OOV CSVs + phase8_lm_bounded_runs.json. Chart ID: Fig10.",
             fontsize=7.05, color="#555555")
    save_chart(fig, "Fig10_Tokenizer_Tradeoff_Dashboard")
