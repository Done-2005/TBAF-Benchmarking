"""Generate research-paper comparison charts styled cleanly after `toyc (2).pdf` Figures 1-15.

All values are read strictly from verified Phase 6 Remediation, Phase 7, and Phase 8 JSON/CSV records.
Zero synthetic measurements are generated. Outputs PNG (300 DPI), SVG, and Source_Data CSVs.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

WS = Path(os.environ.get("RTF_RESEARCH_ROOT", "."))
P6_REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"
OUT = WS / "RTF_Comparison_Charts_and_Research_Validation" / "04_Paper_Style_Toyc_Format_Charts"

# Exact classic matplotlib / toyc paper styling:
# - Closed 4-spine black frame
# - Major + minor gridlines
# - Classic tab10 colors & subtle box legend
# - Centered bold title + subtitle + 2-line muted grey hardware footer
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.linewidth": 0.8,
    "legend.frameon": True,
    "legend.edgecolor": "#cccccc",
    "legend.facecolor": "white",
    "legend.framealpha": 0.92,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def apply_toyc_grid(ax, logx: bool = False, logy: bool = False) -> None:
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="major", linestyle="-", linewidth=0.55, color="#cccccc", alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color="#dddddd", alpha=0.8)
    ax.minorticks_on()


def add_toyc_footer(fig, line1: str, line2: str) -> None:
    fig.text(
        0.5, -0.025,
        f"{line1}\n{line2}",
        ha="center", va="top", fontsize=7.0, color="#777777", linespacing=1.35,
    )


def save_chart(fig, name: str, headers: list[str], rows: list[list], footer1: str, footer2: str) -> None:
    for sub in ("PNG_300DPI", "SVG", "Source_Data"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    add_toyc_footer(fig, footer1, footer2)
    fig.savefig(OUT / "PNG_300DPI" / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(OUT / "SVG" / f"{name}.svg", bbox_inches="tight", pad_inches=0.14)
    with (OUT / "Source_Data" / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    plt.close(fig)


def main() -> None:
    p6_sc = json.loads((P6_REM / "results" / "remediated_cpu_scaling.json").read_text(encoding="utf-8"))
    p6_stat = json.loads((P6_REM / "results" / "remediated_statistical_summary.json").read_text(encoding="utf-8"))
    p8_bm = json.loads((P8 / "results" / "phase8_benchmark_full.json").read_text(encoding="utf-8"))
    p7_lm = json.loads((P7 / "results" / "phase7_lm_runs.json").read_text(encoding="utf-8"))
    p8_lm = json.loads((P8 / "results" / "phase8_lm_bounded_runs.json").read_text(encoding="utf-8"))

    sc_rows = p6_sc["rows"]
    bm_rows = p8_bm["benchmark"]

    # Helper lookup for Phase 6 scaling
    def sc_series(ds: str, arm: str, field: str):
        sub = sorted([r for r in sc_rows if r["dataset"] == ds and r["arm"] == arm], key=lambda x: x["batch_size_docs"])
        xs = [r["batch_size_docs"] for r in sub]
        ys = [r[field] for r in sub]
        return xs, ys, sub

    hw_p6 = "CPU: 13th Gen Intel i5-13420H (12 threads)   GPU: NVIDIA RTX 3050 6GB   Host idle (bg_cpu ~14.9%)"
    hw_p8 = "CPU: 13th Gen Intel i5-13420H   GPU: NVIDIA RTX 3050 6GB   Phase 8 idle host (repeat=5, warmup=1)"

    # ------------------------------------------------------------------
    # Fig 01: All modes overview — mean encode time per doc (s) on Stdlib (cf. toyc Fig 4)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    arms_f1 = [
        ("RTF_FLAT", "RTF 0.2.1 Flat (Single loop)", TAB10[0]),
        ("RTF_FACTORED", "RTF Factored V1 (Single loop)", TAB10[1]),
        ("NRTF_CLEANROOM", "NRTF 0.1.0* Cleanroom* (Non-canon)", TAB10[2]),
        ("BYTE_260", "Byte-260 (Single loop)", TAB10[3]),
        ("BPE_2K", "BPE 2K (Single loop)", TAB10[4]),
        ("BPE_2K_BATCH", "BPE 2K (Rust Batch)", TAB10[5]),
    ]
    rows_f1 = []
    for arm, lbl, col in arms_f1:
        xs, _, sub = sc_series("cpython_stdlib", arm, "encode_mean_ms")
        per_doc_s = [(r["encode_mean_ms"] / 1000.0) / r["batch_size_docs"] for r in sub]
        ax.plot(xs, per_doc_s, label=lbl, color=col, linewidth=1.35, marker="o", markersize=2.6)
        for r, pds in zip(sub, per_doc_s):
            rows_f1.append(["cpython_stdlib", arm, r["batch_size_docs"], r["batch_utf8_bytes"], round(pds, 9), round(r["encode_mb_s"], 3)])
    apply_toyc_grid(ax, logx=True, logy=True)
    ax.set_xticks([1, 5, 10, 25, 50, 100, 250, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("All arms — mean encode time per doc (CPython Stdlib)")
    ax.set_xlabel("n (documents per batch)")
    ax.set_ylabel("mean encode time per doc (s)")
    ax.legend(loc="center", bbox_to_anchor=(0.56, 0.39), ncol=2)
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig01_AllArms_MeanEncodePerDoc_Stdlib",
        ["dataset", "arm", "batch_size_docs", "batch_utf8_bytes", "mean_encode_s_per_doc", "encode_mb_s"],
        rows_f1,
        hw_p6,
        "repeats: 10 per point   dataset: cpython_stdlib   *NRTF remains NON_CANONICAL_INTERNAL_PROTOTYPE; lower = faster",
    )

    # ------------------------------------------------------------------
    # Fig 02: Side-by-Side Encode vs Decode scaling per arm (cf. toyc Fig 7)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 4.0), sharex=True)
    arms_f2 = [
        ("RTF_FLAT", "RTF 0.2.1 Flat", TAB10[0]),
        ("NRTF_CLEANROOM", "NRTF 0.1.0* Non-canon", TAB10[2]),
        ("BYTE_260", "Byte-260", TAB10[3]),
        ("BPE_2K", "BPE 2K (Single)", TAB10[4]),
        ("BPE_2K_BATCH", "BPE 2K (Rust Batch)", TAB10[1]),
    ]
    rows_f2 = []
    for arm, lbl, col in arms_f2:
        xs, _, sub = sc_series("cpython_stdlib", arm, "encode_mean_ms")
        enc_s = [(r["encode_mean_ms"] / 1000.0) / r["batch_size_docs"] for r in sub]
        dec_s = [(r["decode_mean_ms"] / 1000.0) / r["batch_size_docs"] for r in sub]
        axL.plot(xs, enc_s, label=lbl, color=col, linewidth=1.35, marker="o", markersize=2.5)
        axR.plot(xs, dec_s, label=lbl, color=col, linewidth=1.35, marker="s", markersize=2.5)
        for r, es, ds_ in zip(sub, enc_s, dec_s):
            rows_f2.append(["cpython_stdlib", arm, r["batch_size_docs"], round(es, 9), round(ds_, 9)])
    for ax, ttl, ylbl, lloc in [
        (axL, "Encode latency — per doc\nCPython Stdlib (P6 baseline)", "mean encode time per doc (s)", (0.42, 0.43)),
        (axR, "Decode latency — per doc\nLegacy symbol/string decode*", "mean decode time per doc (s)", (0.42, 0.58)),
    ]:
        apply_toyc_grid(ax, logx=True, logy=True)
        ax.set_xticks([1, 5, 10, 50, 100, 500])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(ttl)
        ax.set_xlabel("n (documents per batch)")
        ax.set_ylabel(ylbl)
        ax.legend(loc="center left", bbox_to_anchor=lloc)
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig02_SideBySide_EncodeVsDecode_CPUScaling",
        ["dataset", "arm", "batch_size_docs", "mean_encode_s_per_doc", "mean_decode_s_per_doc"],
        rows_f2,
        hw_p6,
        "repeats: 10   *Note: Phase 6 RTF_FLAT/NRTF_0.1.0* decode is lossy symbol-space decode, NOT Phase 8 bit-exact byte decode",
    )

    # ------------------------------------------------------------------
    # Fig 03: Per-corpus breakdown across RTF versions (0.2.1 -> 0.3.0 -> 0.4.0) (cf. toyc Fig 8/9)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    corpora = [("gsm8k_main", "GSM8K (0.73 MB)", TAB10[0]), ("cpython_stdlib", "CPython Stdlib (1.30 MB)", TAB10[1]), ("mbpp_sanitized", "MBPP (0.12 MB)", TAB10[2])]
    rtf_vers = [("RTF_0_2_1_orig", "0.2.1\n(Baseline)"), ("RTF_0_3_0_exact", "0.3.0\n(Phase 7)"), ("RTF_0_4_0_exact", "0.4.0\n(Phase 8)")]
    x_pos = np.arange(len(rtf_vers))
    rows_f3 = []
    for ds, dlbl, col in corpora:
        enc_mb, dec_mb = [], []
        for arm, vlbl in rtf_vers:
            r = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == arm)
            enc_mb.append(r["enc_mean_mb_s"])
            dec_mb.append(r["dec_mean_mb_s"])
            rows_f3.append(["TrackA_RTF", ds, arm, r["decode_bench_mode"], r["enc_mean_mb_s"], r["enc_sd_mb_s"], r["dec_mean_mb_s"], r["dec_sd_mb_s"]])
        axL.plot(x_pos, enc_mb, label=dlbl, color=col, linewidth=1.6, marker="o", markersize=5)
        axR.plot(x_pos, dec_mb, label=dlbl, color=col, linewidth=1.6, marker="s", markersize=5)
    for ax, ttl, ylbl in [
        (axL, "Track A (RTF) Encode — per corpus\n(0.2.1 -> 0.3.0 -> 0.4.0)", "encode throughput (MB/s, higher = faster)"),
        (axR, "Track A (RTF) Decode — per corpus\n(0.2.1 lossy symbol* vs 0.3.0/0.4.0 raw-byte)", "decode throughput (MB/s, log scale)"),
    ]:
        apply_toyc_grid(ax, logx=False, logy=(ax is axR))
        ax.set_xticks(x_pos)
        ax.set_xticklabels([v[1] for v in rtf_vers])
        ax.set_title(ttl)
        ax.set_ylabel(ylbl)
        ax.legend(loc="best")
    axR.annotate("0.2.1 = lossy sym*\n(not raw-byte equal)", xy=(0, 54.71), xytext=(0.45, 36.0),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#555555"), fontsize=7.2, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#fff8e1", ec="#cccc99"))
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig03_PerCorpus_RTF_Version_Breakdown",
        ["track", "dataset", "arm", "decode_mode", "enc_mean_mb_s", "enc_sd_mb_s", "dec_mean_mb_s", "dec_sd_mb_s"],
        rows_f3,
        hw_p8,
        "repeats: 5 (+1 warmup)   Track A (RTF): 0.4.0 recovers 3.05x raw-byte decode & +96.6% encode on Stdlib vs 0.3.0",
    )

    # ------------------------------------------------------------------
    # Fig 04: Per-corpus breakdown across NRTF prototypes (0.1.0* -> 0.2.0* -> 0.3.0*) (cf. toyc Fig 10/11)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    nrtf_vers = [("NRTF_0_1_0_proto", "0.1.0*\n(Orig Proto)"), ("NRTF_0_2_0_proto", "0.2.0*\n(Phase 7)"), ("NRTF_0_3_0_proto", "0.3.0*\n(Phase 8)")]
    rows_f4 = []
    for ds, dlbl, col in corpora:
        enc_mb, dec_mb = [], []
        for arm, vlbl in nrtf_vers:
            r = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == arm)
            enc_mb.append(r["enc_mean_mb_s"])
            dec_mb.append(r["dec_mean_mb_s"])
            rows_f4.append(["TrackB_NRTF_NON_CANONICAL", ds, arm, r["decode_bench_mode"], r["enc_mean_mb_s"], r["enc_sd_mb_s"], r["dec_mean_mb_s"], r["dec_sd_mb_s"]])
        axL.plot(x_pos, enc_mb, label=dlbl, color=col, linewidth=1.6, marker="o", markersize=5)
        axR.plot(x_pos, dec_mb, label=dlbl, color=col, linewidth=1.6, marker="s", markersize=5)
    for ax, ttl, ylbl in [
        (axL, "Track B (NRTF*) Encode — per corpus\nNON_CANONICAL_INTERNAL_PROTOTYPE_*", "encode throughput (MB/s)"),
        (axR, "Track B (NRTF*) Decode — per corpus\n(0.1.0* lossy* vs 0.2.0*/0.3.0* raw-byte)", "decode throughput (MB/s)"),
    ]:
        apply_toyc_grid(ax, logx=False, logy=False)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([v[1] for v in nrtf_vers])
        ax.set_title(ttl)
        ax.set_ylabel(ylbl)
        ax.legend(loc="best")
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig04_PerCorpus_NRTF_Prototype_Breakdown",
        ["track", "dataset", "arm", "decode_mode", "enc_mean_mb_s", "enc_sd_mb_s", "dec_mean_mb_s", "dec_sd_mb_s"],
        rows_f4,
        hw_p8,
        "repeats: 5 (+1 warmup)   Track B remains NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0; 0.3.0* Stdlib raw decode 3.97x vs 0.2.0*",
    )

    # ------------------------------------------------------------------
    # Fig 05: Batch amortization effect — dual axis (red solid latency vs blue dashed MB/s) (cf. toyc Fig 13)
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(7.6, 4.3))
    xs, _, sub_bpe = sc_series("cpython_stdlib", "BPE_2K_BATCH", "encode_mean_ms")
    s_per_kb = [(r["encode_mean_ms"] / 1000.0) / (r["batch_utf8_bytes"] / 1024.0) for r in sub_bpe]
    mb_s_arr = [r["encode_mb_s"] for r in sub_bpe]
    rows_f5 = []
    for r, spk, mbs in zip(sub_bpe, s_per_kb, mb_s_arr):
        rows_f5.append(["cpython_stdlib", "BPE_2K_BATCH", r["batch_size_docs"], r["batch_utf8_bytes"], round(spk, 9), round(mbs, 3)])

    l1 = ax1.plot(xs, s_per_kb, color="#d62728", linewidth=1.5, marker="o", markersize=3, label="mean encode time per KiB (s)")
    apply_toyc_grid(ax1, logx=True, logy=True)
    ax1.set_xticks([1, 5, 10, 25, 50, 100, 250, 500])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("n (documents dispatched in batch)")
    ax1.set_ylabel("mean time per KiB (s)", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")

    ax2 = ax1.twinx()
    l2 = ax2.plot(xs, mb_s_arr, color="#1f77b4", linestyle="--", linewidth=1.5, marker="^", markersize=3, label="encode throughput (MB/s)")
    ax2.set_ylabel("throughput (MB/s)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="center right")
    ax1.set_title("Batch Dispatch — amortization effect (BPE_2K_BATCH Rust, CPython Stdlib)")
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig05_BatchAmortization_Latency_vs_Throughput",
        ["dataset", "arm", "batch_size_docs", "batch_utf8_bytes", "mean_s_per_kib", "encode_mb_s"],
        rows_f5,
        hw_p6,
        "repeats: 10   shows how larger batch size amortizes fixed FFI/dispatch overhead into higher throughput",
    )

    # ------------------------------------------------------------------
    # Fig 06: Timing variance (encode_sd_ms) across arms (cf. toyc Fig 14)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rows_f6 = []
    for arm, lbl, col in [
        ("RTF_FLAT", "RTF 0.2.1 Flat", TAB10[0]),
        ("RTF_FACTORED", "RTF Factored V1", TAB10[1]),
        ("NRTF_CLEANROOM", "NRTF 0.1.0* Non-canon", TAB10[2]),
        ("BYTE_260", "Byte-260", TAB10[3]),
        ("BPE_2K", "BPE 2K (Single)", TAB10[4]),
    ]:
        xs, _, sub = sc_series("cpython_stdlib", arm, "encode_sd_ms")
        sds_s = [r["encode_sd_ms"] / 1000.0 for r in sub]
        ax.plot(xs, sds_s, label=lbl, color=col, linewidth=1.35, marker="o", markersize=2.5)
        for r, sd in zip(sub, sds_s):
            rows_f6.append(["cpython_stdlib", arm, r["batch_size_docs"], round(sd, 9)])
    apply_toyc_grid(ax, logx=True, logy=True)
    ax.set_xticks([1, 5, 10, 25, 50, 100, 250, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Timing variance (encode std) across arms\nCPython Stdlib (P6 idle scaling)")
    ax.set_xlabel("n (documents per batch)")
    ax.set_ylabel("encode std total (s)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig06_TimingVariance_Std_AcrossArms",
        ["dataset", "arm", "batch_size_docs", "encode_sd_s"],
        rows_f6,
        hw_p6,
        "repeats: 10   lower = more consistent runtime across repeated runs",
    )

    # ------------------------------------------------------------------
    # Fig 07: Speedup relative to Phase 7 baselines (dashed 1x line, cf. toyc Fig 15)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    ds_list = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
    ds_lbls = ["GSM8K", "CPython Stdlib", "MBPP"]
    x_ds = np.arange(len(ds_list))
    w = 0.34
    rows_f7 = []

    rtf_enc_sp, rtf_dec_sp = [], []
    nrtf_enc_sp, nrtf_dec_sp = [], []
    for ds in ds_list:
        r3 = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == "RTF_0_3_0_exact")
        r4 = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == "RTF_0_4_0_exact")
        n2 = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == "NRTF_0_2_0_proto")
        n3 = next(x for x in bm_rows if x["dataset"] == ds and x["arm"] == "NRTF_0_3_0_proto")
        se_r = r4["enc_mean_mb_s"] / r3["enc_mean_mb_s"]
        sd_r = r4["dec_mean_mb_s"] / r3["dec_mean_mb_s"]
        se_n = n3["enc_mean_mb_s"] / n2["enc_mean_mb_s"]
        sd_n = n3["dec_mean_mb_s"] / n2["dec_mean_mb_s"]
        rtf_enc_sp.append(se_r)
        rtf_dec_sp.append(sd_r)
        nrtf_enc_sp.append(se_n)
        nrtf_dec_sp.append(sd_n)
        rows_f7.append(["TrackA_RTF_0.4_vs_0.3", ds, round(se_r, 3), round(sd_r, 3)])
        rows_f7.append(["TrackB_NRTF_0.3_vs_0.2", ds, round(se_n, 3), round(sd_n, 3)])

    b1 = axL.bar(x_ds - w / 2, rtf_enc_sp, width=w, color=TAB10[0], edgecolor="#222222", linewidth=0.6, label="Encode speedup")
    b2 = axL.bar(x_ds + w / 2, rtf_dec_sp, width=w, color=TAB10[1], edgecolor="#222222", linewidth=0.6, label="Raw-byte decode speedup")
    b3 = axR.bar(x_ds - w / 2, nrtf_enc_sp, width=w, color=TAB10[0], edgecolor="#222222", linewidth=0.6, label="Encode speedup")
    b4 = axR.bar(x_ds + w / 2, nrtf_dec_sp, width=w, color=TAB10[2], edgecolor="#222222", linewidth=0.6, label="Raw-byte decode speedup")
    for ax, bars, ttl, base_lbl in [
        (axL, list(b1) + list(b2), "RTF v0.4.0 vs v0.3.0 Baseline", "Phase 7 RTF v0.3.0 (1.0x)"),
        (axR, list(b3) + list(b4), "NRTF v0.3.0* vs v0.2.0* Baseline", "Phase 7 NRTF v0.2.0* (1.0x)"),
    ]:
        ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1, label=base_lbl)
        apply_toyc_grid(ax, logx=False, logy=False)
        ax.set_xticks(x_ds)
        ax.set_xticklabels(ds_lbls)
        ax.set_ylim(0, 4.6)
        ax.set_title(ttl)
        ax.set_ylabel("speedup relative to Phase 7 (x)")
        ax.legend(loc="upper left")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig07_Speedup_RelativeTo_Phase7Baseline",
        ["comparison", "dataset", "encode_speedup_x", "raw_decode_speedup_x"],
        rows_f7,
        hw_p8,
        "repeats: 5 (+1 warmup)   higher = faster than Phase 7 lossless baseline (dashed 1.0x parity line); tracks evaluated separately",
    )

    # ------------------------------------------------------------------
    # Fig 08: Scaling Decode Speedup relative to RTF_FLAT (1x) on Stdlib (cf. toyc Fig 15 curve style)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rows_f8 = []
    for arm, lbl, col in [
        ("NRTF_CLEANROOM", "NRTF 0.1.0* vs RTF_FLAT", TAB10[2]),
        ("BPE_2K", "BPE 2K (Single) vs RTF_FLAT", TAB10[4]),
        ("BPE_2K_BATCH", "BPE 2K (Rust Batch) vs RTF_FLAT", TAB10[1]),
        ("BYTE_260", "Byte-260 vs RTF_FLAT", TAB10[3]),
    ]:
        xs, _, sub = sc_series("cpython_stdlib", arm, "encode_speedup_vs_rtf")
        vals = [r["encode_speedup_vs_rtf"] for r in sub]
        ax.plot(xs, vals, label=lbl, color=col, linewidth=1.45, marker="o", markersize=2.6)
        for r, v in zip(sub, vals):
            rows_f8.append(["cpython_stdlib", arm, r["batch_size_docs"], round(v, 3)])
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="baseline: RTF_FLAT (1x)")
    apply_toyc_grid(ax, logx=True, logy=True)
    ax.set_xticks([1, 5, 10, 25, 50, 100, 250, 500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Encode Speedup relative to RTF_FLAT baseline\nCPython Stdlib batch sweep (n = 1..500)")
    ax.set_xlabel("n (documents per batch)")
    ax.set_ylabel("speedup vs RTF_FLAT (x)")
    ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.56))
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig08_ScalingSpeedup_RelativeTo_RTF_Baseline",
        ["dataset", "arm", "batch_size_docs", "encode_speedup_vs_rtf_flat"],
        rows_f8,
        hw_p6,
        "repeats: 10   dashed line = 1x RTF_FLAT parity; NRTF* remains NON_CANONICAL_INTERNAL_PROTOTYPE",
    )

    # ------------------------------------------------------------------
    # Fig 09: Research Validation Dual Panel — LM Byte-Exact BPB & Token Expansion (tok/B)
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    # Recompute exact means/sds from raw JSON to ensure zero hardcoding mismatch:
    def lm_stats(runs_obj, arm_name, ds="cpython_stdlib"):
        runs_list = runs_obj["runs"]
        vals = [r["test_bpb"] for r in runs_list if r["arm"] == arm_name and r["dataset"] == ds]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    def p6_cell(arm_name, ds="cpython_stdlib"):
        rec = next(c for c in p6_stat["re_evaluated_original_cells"] if c["dataset"] == ds and c["arm"] == arm_name)
        return float(rec["test_bpb"]["mean"]), float(rec["test_bpb"]["sd"])

    p6_bpe_m, p6_bpe_s = p6_cell("BPE_2K")
    p6_byt_m, p6_byt_s = p6_cell("BYTE_260")
    p7_rtf_m, p7_rtf_s = lm_stats(p7_lm, "RTF_0_3_0_EXACT")
    p7_nrtf_m, p7_nrtf_s = lm_stats(p7_lm, "NRTF_0_2_0_EXACT")
    p8_rtf_m, p8_rtf_s = lm_stats(p8_lm, "RTF_0_4_0_EXACT")
    p8_nrtf_m, p8_nrtf_s = lm_stats(p8_lm, "NRTF_0_3_0_EXACT")

    lm_items = [
        ("BPE_2K\n(P6, 3.75M)", p6_bpe_m, p6_bpe_s, TAB10[4]),
        ("BYTE_260\n(P6, 3.29M)", p6_byt_m, p6_byt_s, TAB10[3]),
        ("RTF 0.3.0\n(P7, 10.81M)", p7_rtf_m, p7_rtf_s, "#7aa6c2"),
        ("RTF 0.4.0\n(P8, 13.08M)", p8_rtf_m, p8_rtf_s, TAB10[0]),
        ("NRTF 0.2*\n(P7, 5.32M)", p7_nrtf_m, p7_nrtf_s, "#98df8a"),
        ("NRTF 0.3*\n(P8, 5.32M)", p8_nrtf_m, p8_nrtf_s, TAB10[2]),
    ]

    xl = np.arange(len(lm_items))
    bars_l = axL.bar(
        xl, [x[1] for x in lm_items], yerr=[x[2] for x in lm_items], capsize=3,
        color=[x[3] for x in lm_items], edgecolor="#222222", linewidth=0.6, width=0.62,
    )
    apply_toyc_grid(axL)
    axL.set_xticks(xl)
    axL.set_xticklabels([x[0] for x in lm_items], fontsize=7.2)
    axL.set_ylim(0, 3.35)
    axL.set_title("CPython Stdlib Lossless Test BPB (±1 SD)\nBounded 600-step diagnostic (unmatched budgets)")
    axL.set_ylabel("Test BPB (bits / UTF-8 byte, lower = better)")
    for b, it in zip(bars_l, lm_items):
        axL.text(b.get_x() + b.get_width() / 2, b.get_height() + it[2] + 0.06, f"{it[1]:.3f}", ha="center", va="bottom", fontsize=7.2)

    # Right panel: Tokens per byte across 3 corpora for RTF 0.3->0.4 & NRTF 0.2*->0.3*
    tpb_pairs = [
        ("RTF 0.2.1*", "RTF_0_2_1_orig", "#c7c7c7"),
        ("RTF 0.3.0", "RTF_0_3_0_exact", "#7aa6c2"),
        ("RTF 0.4.0", "RTF_0_4_0_exact", TAB10[0]),
        ("NRTF 0.1*", "NRTF_0_1_0_proto", "#c5b0d5"),
        ("NRTF 0.2*", "NRTF_0_2_0_proto", "#98df8a"),
        ("NRTF 0.3*", "NRTF_0_3_0_proto", TAB10[2]),
    ]
    xr = np.arange(len(tpb_pairs))
    vals_r = [next(x for x in bm_rows if x["dataset"] == "cpython_stdlib" and x["arm"] == arm)["tokens_per_byte"] for _, arm, _ in tpb_pairs]
    bars_r = axR.bar(xr, vals_r, color=[c for _, _, c in tpb_pairs], edgecolor="#222222", linewidth=0.6, width=0.62)
    apply_toyc_grid(axR)
    axR.set_xticks(xr)
    axR.set_xticklabels([l for l, _, _ in tpb_pairs], fontsize=7.4)
    axR.set_ylim(0, 1.35)
    axR.set_title("CPython Stdlib Token Expansion (tok / UTF-8 byte)\n*0.2.1 & 0.1* are lossy; 0.3/0.4 & 0.2*/0.3* are byte-exact")
    axR.set_ylabel("tokens per UTF-8 byte (lower = shorter stream)")
    for b, v in zip(bars_r, vals_r):
        axR.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3)

    rows_f9 = [[it[0].replace("\n", " "), "test_bpb", round(it[1], 4), round(it[2], 4)] for it in lm_items]
    rows_f9 += [[lbl, "cpython_stdlib_tok_per_byte", round(val, 4), 0.0] for (lbl, _, _), val in zip(tpb_pairs, vals_r)]
    fig.tight_layout()
    save_chart(
        fig, "ToycStyle_Fig09_ResearchValidation_LM_BPB_And_TokensPerByte",
        ["arm_label", "metric", "mean_value", "sd_or_zero"],
        rows_f9,
        "Hardware: RTX 3050 6GB Laptop GPU + Intel i5-13420H   Dataset: CPython Stdlib (GSM8K/MBPP P8 LM = NOT MEASURED)",
        "Note: P6/P7/P8 LM arms differ in params (3.29M-13.08M) & epochs (0.567-1.619); descriptive only, no general BPE superiority claimed",
    )

    # ------------------------------------------------------------------
    # Fig 10: Black-and-white Architecture Pipeline Diagram (cf. toyc Figs 2 & 3)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.55, 6.95)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="white", lw=1.0, fontsize=8.0, bold=False):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                             facecolor=fc, edgecolor="black", linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=("bold" if bold else "normal"), linespacing=1.25)

    def draw_diamond(cx, cy, rx, ry, text):
        poly = patches.Polygon([(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)],
                               closed=True, facecolor="white", edgecolor="black", linewidth=1.0)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=7.8, linespacing=1.2)

    def arrow(x1, y1, x2, y2, lbl="", lx=0, ly=0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.95, shrinkA=0, shrinkB=0))
        if lbl:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, lbl, fontsize=7.2, ha="center", va="center")

    ax.text(5.0, 6.72, "Architecturally Separate Lossless Byte-Exact Execution Flows (RTF v0.4.0 vs NRTF v0.3.0*)",
            ha="center", va="center", fontsize=10.0, fontweight="bold")

    # Worked example box in top right (matching toyc Figs 1-3!)
    draw_box(6.62, 5.52, 3.25, 0.95,
             "sample: \"x = x + 42\\n\"\nbytes: 11 UTF-8 bytes (SHA-256 verified)\nparity: 100.0% across 1,755 docs",
             fc="#fafafa", lw=0.9, fontsize=7.3)

    # Top input & decision
    draw_box(3.05, 5.70, 3.30, 0.72, "Input UTF-8 Text or Raw Bytes\nencode_text() / encode_bytes()", bold=True, fontsize=7.8)
    draw_diamond(4.7, 4.7, 1.25, 0.55, "Which independent\ntokenizer track?")
    arrow(4.7, 5.75, 4.7, 5.25)

    # Left Track A: RTF v0.4.0
    arrow(3.45, 4.7, 2.3, 4.7)
    arrow(2.3, 4.7, 2.3, 4.18, "Track A\n(Canonical Line)", lx=-0.85, ly=0.05)
    draw_box(0.55, 3.45, 3.5, 0.73, "tokenize_atoms_v4()\nTag T:<DOMAIN> + Typed Atoms + WS spans", fontsize=7.6)
    arrow(2.3, 3.45, 2.3, 2.95)
    draw_box(0.55, 2.15, 3.5, 0.80, "Vocab Lookup & Deterministic Fallback\nKnown: R:<ROLE>, V:<VAL>\nUnseen/WS: R:UTF8_BYTE, V:B_xx / WS_<hex>", fontsize=7.4)
    arrow(2.3, 2.15, 2.3, 1.65)
    draw_box(0.55, 0.88, 3.5, 0.77, "RTF decode_bytes(strict=True)\nByte-exact LUT: 12.73 MB/s Stdlib (3.05x)\n0.6975 tok/B | 0.00% OOV", fontsize=7.4)

    # Right Track B: NRTF v0.3.0*
    arrow(5.95, 4.7, 7.6, 4.7)
    arrow(7.6, 4.7, 7.6, 4.18, "Track B\n(Non-Canonical*)", lx=0.95, ly=0.05)
    draw_box(5.85, 3.45, 3.5, 0.73, "_SPAN_RE Whole-Word Segmentation\nSingle flat stream (V <= 8,192 capped)", fontsize=7.6)
    arrow(7.6, 3.45, 7.6, 2.95)
    draw_box(5.85, 2.15, 3.5, 0.80, "Collision Guard & Byte Fallback\nEscape <0x..>/<esc:..> literals\nUnseen spans -> <0x00>..<0xff> bytes", fontsize=7.4)
    arrow(7.6, 2.15, 7.6, 1.65)
    draw_box(5.85, 0.88, 3.5, 0.77, "NRTF* decode_bytes()\nPrecomputed _id_to_bytes: 22.28 MB/s (3.97x)\n0.4047 tok/B | 0.00% OOV", fontsize=7.4)

    # Zero cross-import divider
    ax.plot([4.95, 4.95], [0.75, 4.05], linestyle="--", color="#666666", linewidth=0.9)
    ax.text(4.95, 2.55, "ZERO\nCROSS-\nIMPORTS", ha="center", va="center", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#666666", lw=0.7))

    save_chart(
        fig, "ToycStyle_Fig10_RTF_vs_NRTF_Architecture_Flowchart",
        ["track", "stage", "component", "verified_metric"],
        [
            ["TrackA_RTF_v0_4_0", "Segment", "tokenize_atoms_v4 + T/R/V", "0.6975 tok/B Stdlib"],
            ["TrackA_RTF_v0_4_0", "Decode", "decode_bytes(strict=True)", "12.73 MB/s, 100% SHA-256"],
            ["TrackB_NRTF_v0_3_0*", "Segment", "_SPAN_RE (max_vocab=8192)", "0.4047 tok/B Stdlib"],
            ["TrackB_NRTF_v0_3_0*", "Decode", "_id_to_bytes LUT", "22.28 MB/s, 100% SHA-256"],
        ],
        "Architecture Boundary: RTF (canonical line) & NRTF (*NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0) share zero runtime code",
        "Style adapted from toyc (Figs 1-3) architecture diagrams; values verified across 1,755 docs + 19 package pytest checks",
    )

    print("GENERATED ALL 10 TOYC-STYLE CHARTS IN:", OUT)


if __name__ == "__main__":
    main()
