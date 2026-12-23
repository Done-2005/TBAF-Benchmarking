import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P8 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE8_FINAL_CLOSURE_001")
P7 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001")
REM = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, name: str, headers: list[str], rows: list[list], footer: str) -> None:
    fdir = P8 / "figures"
    for sub in ("SVG", "PNG_300DPI", "Source_Data"):
        (fdir / sub).mkdir(parents=True, exist_ok=True)
    fig.text(0.5, -0.02, footer, ha="center", va="top", fontsize=7.5, color="#555555", style="italic")
    fig.savefig(fdir / "SVG" / f"{name}.svg", bbox_inches="tight")
    fig.savefig(fdir / "PNG_300DPI" / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (fdir / "Source_Data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def main() -> None:
    bdata = json.loads((P8 / "results/phase8_benchmark_full.json").read_text(encoding="utf-8"))
    bench = bdata["benchmark"]
    oov = {(r["dataset"], r["arm"]): r for r in bdata["oov"]}
    hs = bdata["host_start"]
    footer = (
        f"Idle Host — CPU cores(logical): {hs['cores_logical']} | RAM: {hs['ram_total_gb']} GB | "
        f"Init BG CPU: {hs['bg_cpu_pct']}% | GPU: 0% | TBAF Phase 8 Final Closure"
    )

    # P8Fig1: Encode & Decode Speed Across Exact Byte-Reversible Evolution vs Original Lossy Baseline
    datasets = [("gsm8k_main", "GSM8K"), ("cpython_stdlib", "CPython Stdlib"), ("mbpp_sanitized", "MBPP")]
    arms = [
        ("RTF_0_2_1_orig", "RTF 0.2.1\n(lossy*)", "#9CA3AF"),
        ("RTF_0_3_0_exact", "RTF 0.3.0\n(exact)", "#F59E0B"),
        ("RTF_0_4_0_exact", "RTF 0.4.0\n(exact)", "#0D9488"),
        ("NRTF_0_1_0_proto", "NRTF 0.1.0\n(lossy*)", "#CBD5E1"),
        ("NRTF_0_2_0_proto", "NRTF 0.2.0\n(exact*)", "#6366F1"),
        ("NRTF_0_3_0_proto", "NRTF 0.3.0\n(exact*)", "#2563EB"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    src1 = []
    x = np.arange(len(datasets))
    w = 0.13
    for ai, (arm_id, lbl, col) in enumerate(arms):
        enc_m, enc_s, dec_m, dec_s = [], [], [], []
        for ds, _ in datasets:
            r = next(z for z in bench if z["dataset"] == ds and z["arm"] == arm_id)
            enc_m.append(r["enc_mean_mb_s"]); enc_s.append(r["enc_sd_mb_s"])
            dec_m.append(r["dec_mean_mb_s"]); dec_s.append(r["dec_sd_mb_s"])
            src1.append([ds, arm_id, r["version"], r["enc_mean_mb_s"], r["enc_sd_mb_s"], r["dec_mean_mb_s"], r["dec_sd_mb_s"], r["decode_bench_mode"]])
        off = (ai - (len(arms) - 1) / 2) * w
        b1 = axes[0].bar(x + off, enc_m, yerr=enc_s, capsize=2, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        b2 = axes[1].bar(x + off, dec_m, yerr=dec_s, capsize=2, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    for ax, ttl in [(axes[0], "A. CPU Encode Throughput (MB/s, repeat=5)"), (axes[1], "B. CPU Decode Throughput (MB/s; exact = SHA-256 verified)")]:
        ax.set_xticks(x); ax.set_xticklabels([d[1] for d in datasets])
        ax.set_ylabel("Throughput (MB/s)")
        ax.set_title(ttl)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    axes[0].legend(loc="upper left", ncol=2, fontsize=7.5)
    fig.suptitle("Phase 8 Optimization: Recovering CPU Encode/Decode Speed While Keeping 100% Byte-Exact Reconstruction", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "P8Fig1_CPU_Encode_Decode_Evolution", ["dataset", "arm", "version", "enc_mean_mb_s", "enc_sd_mb_s", "dec_mean_mb_s", "dec_sd_mb_s", "decode_bench_mode"], src1, footer)

    # P8Fig2: Tokens/Byte, Fallback Byte %, Snapshot Disk KB on CPython Stdlib & GSM8K
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    src2 = []
    comp_arms = [
        ("RTF_0_2_1_orig", "RTF 0.2.1*", "#9CA3AF"),
        ("RTF_0_3_0_exact", "RTF 0.3.0", "#F59E0B"),
        ("RTF_0_4_0_exact", "RTF 0.4.0", "#0D9488"),
        ("NRTF_0_1_0_proto", "NRTF 0.1.0*", "#CBD5E1"),
        ("NRTF_0_2_0_proto", "NRTF 0.2.0*", "#6366F1"),
        ("NRTF_0_3_0_proto", "NRTF 0.3.0*", "#2563EB"),
    ]
    xc = np.arange(len(comp_arms))
    w2 = 0.36
    for di, (ds, ttl, hatch) in enumerate([("gsm8k_main", "GSM8K", None), ("cpython_stdlib", "CPython Stdlib", "//")]):
        tb, fb, sk = [], [], []
        for aid, _, _ in comp_arms:
            r = next(z for z in bench if z["dataset"] == ds and z["arm"] == aid)
            o = oov[(ds, aid)]
            tb.append(r["tokens_per_byte"])
            fb.append(o["fallback_pct"])
            sk.append(r["snapshot_json_bytes"] / 1024.0)
            src2.append([ds, aid, r["tokens_per_byte"], o["oov_pct"], o["fallback_pct"], r["snapshot_json_bytes"], r["encoded_stream_u32_bytes"]])
        off = (di - 0.5) * w2
        cols = [c[2] for c in comp_arms]
        b1 = axes[0].bar(xc + off, tb, width=w2, color=cols, hatch=hatch, edgecolor="black", linewidth=0.5, label=ttl)
        b2 = axes[1].bar(xc + off, fb, width=w2, color=cols, hatch=hatch, edgecolor="black", linewidth=0.5, label=ttl)
        b3 = axes[2].bar(xc + off, sk, width=w2, color=cols, hatch=hatch, edgecolor="black", linewidth=0.5, label=ttl)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        for rect in b2:
            if rect.get_height() > 0:
                axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.6, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=6.5, rotation=90)
        for rect in b3:
            axes[2].text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.08, f"{int(round(rect.get_height()))}K", ha="center", va="bottom", fontsize=6.5, rotation=90)

    axes[0].set_ylabel("Tokens per UTF-8 Byte"); axes[0].set_title("A. Token Expansion (lower = shorter)"); axes[0].set_ylim(0, 1.45)
    axes[1].set_ylabel("Byte Fallback Token Share (%)"); axes[1].set_title("B. Byte-Fallback Overhead"); axes[1].set_ylim(0, 42)
    axes[2].set_yscale("log"); axes[2].set_ylabel("Snapshot JSON Size (KB, log)"); axes[2].set_title("C. Tokenizer Snapshot Size on Disk"); axes[2].set_ylim(10, 25000)
    for ax in axes:
        ax.set_xticks(xc); ax.set_xticklabels([c[1] for c in comp_arms], fontsize=7.5, rotation=20, ha="right")
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[0].legend(loc="upper right")
    fig.suptitle("Phase 8 Tokenization Efficiency, Byte-Fallback Reduction, and Storage Footprint", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "P8Fig2_Efficiency_Fallback_Footprint", ["dataset", "arm", "tokens_per_byte", "oov_pct", "fallback_pct", "snapshot_json_bytes", "encoded_stream_u32_bytes"], src2, footer)

    # P8Fig3: CPython Stdlib Lossless Byte-Exact LM BPB & Value-Known Content Acc Across Baselines, P7 & P8
    p6_sum = json.loads((REM / "results/remediated_statistical_summary.json").read_text(encoding="utf-8"))["re_evaluated_original_cells"]
    p7_lm = json.loads((P7 / "results/phase7_lm_runs.json").read_text(encoding="utf-8"))["runs"]
    p8_lm = json.loads((P8 / "results/phase8_lm_bounded_runs.json").read_text(encoding="utf-8"))["runs"]

    lm_items = [
        ("BYTE_260\n(P6)", "P6", "BYTE_260", "#4B5563"),
        ("BPE_2K\n(P6)", "P6", "BPE_2K", "#1D4ED8"),
        ("RTF 0.3.0\n(P7)", "P7", "RTF_0_3_0_EXACT", "#F59E0B"),
        ("RTF 0.4.0\n(P8)", "P8", "RTF_0_4_0_EXACT", "#0D9488"),
        ("NRTF 0.2.0*\n(P7)", "P7", "NRTF_0_2_0_EXACT", "#818CF8"),
        ("NRTF 0.3.0*\n(P8)", "P8", "NRTF_0_3_0_EXACT", "#2563EB"),
    ]
    bpbs, bpb_s, vks, vk_s, cols3, src3 = [], [], [], [], [], []
    for lbl, src_tag, aid, col in lm_items:
        cols3.append(col)
        if src_tag == "P6":
            row = next(c for c in p6_sum if c["dataset"] == "cpython_stdlib" and c["arm"] == aid)
            bm, bs = row["test_bpb"]["mean"], row["test_bpb"]["sd"]
            vm, vs = row["value_known_acc"]["mean"] * 100.0, row["value_known_acc"]["sd"] * 100.0
            ep = row["train_corpus_epochs_mean"]
            vs_voc = row["params"].get("total_trainable_params", row["params"].get("total_params"))
        else:
            pool = p7_lm if src_tag == "P7" else p8_lm
            sub = [r for r in pool if r["dataset"] == "cpython_stdlib" and r["arm"] == aid]
            bm, bs = statistics.mean(r["test_bpb"] for r in sub), statistics.stdev(r["test_bpb"] for r in sub)
            vm, vs = statistics.mean(r["test"]["value_known_acc"] for r in sub) * 100.0, statistics.stdev(r["test"]["value_known_acc"] for r in sub) * 100.0
            ep = statistics.mean(r["train_corpus_epochs"] for r in sub)
            vs_voc = sub[0]["params"]["total_params"]
        bpbs.append(bm); bpb_s.append(bs); vks.append(vm); vk_s.append(vs)
        src3.append([lbl.replace("\n", " "), aid, src_tag, round(ep, 3), vs_voc, round(bm, 4), round(bs, 4), round(vm, 2), round(vs, 2)])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))
    x3 = np.arange(len(lm_items))
    b1 = axes[0].bar(x3, bpbs, yerr=bpb_s, capsize=3, color=cols3, edgecolor="black", linewidth=0.6)
    b2 = axes[1].bar(x3, vks, yerr=vk_s, capsize=3, color=cols3, edgecolor="black", linewidth=0.6)
    for rect in b1:
        axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.05, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for rect in b2:
        axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.7, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_ylabel("Measured Byte-Exact Test BPB (lower = better)"); axes[0].set_title("A. CPython Stdlib Lossless Test BPB (600 steps)"); axes[0].set_ylim(0, 3.25)
    axes[1].set_ylabel("Value-Known Content Accuracy (%)"); axes[1].set_title("B. CPython Stdlib Value-Known Content Acc"); axes[1].set_ylim(0, 54)
    for ax in axes:
        ax.set_xticks(x3); ax.set_xticklabels([x[0] for x in lm_items], fontsize=8)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    fig.suptitle("Phase 8 Bounded GPU Check (CPython Stdlib): Stream Optimization Directly Improves Lossless Test BPB", fontsize=11.5, fontweight="bold", y=1.02)
    save_fig(fig, "P8Fig3_CPython_ByteExact_BPB_Progress", ["label", "arm", "phase", "epochs_mean", "total_params", "test_bpb_mean", "test_bpb_sd", "value_known_acc_pct_mean", "value_known_acc_pct_sd"], src3, footer)
    print("GENERATED 3 PHASE 8 FIGURES OK; rows:", len(src1), len(src2), len(src3))
    print("LM SUMMARY ROWS:", src3)


if __name__ == "__main__":
    main()
