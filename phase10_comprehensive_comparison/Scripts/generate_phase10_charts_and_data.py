"""Phase 10 comprehensive comparison: deterministic Source_Data and chart generator.

All measurements are read from existing Phase 6/7/8 evidence. No model training,
benchmarking, inference, or modification of historical evidence occurs here.
New outputs are written only under PHASE10_COMPREHENSIVE_COMPARISON/.
"""
from __future__ import annotations

import json
import math
import statistics
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

WS = Path(r"<workspace>")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P6R = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"
CHARTS = WS / "RTF_Comparison_Charts_and_Research_Validation"
OUT = CHARTS / "PHASE10_COMPREHENSIVE_COMPARISON"
SRC = OUT / "Source_Data"
PNG = OUT / "PNG_300DPI"
SVG = OUT / "SVG"
VAL = OUT / "Validation"
for d in (SRC, PNG, SVG, VAL):
    d.mkdir(parents=True, exist_ok=True)

DS_ORDER = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
DS_LABEL = {
    "gsm8k_main": "GSM8K (main)",
    "cpython_stdlib": "CPython Stdlib",
    "mbpp_sanitized": "MBPP (sanitized)",
}
DS_SHORT = {
    "gsm8k_main": "GSM8K",
    "cpython_stdlib": "CPython Stdlib",
    "mbpp_sanitized": "MBPP",
}
ARM_ORDER = [
    "BYTE_260",
    "BPE_2K",
    "RTF_0_3_0_EXACT",
    "RTF_0_4_0_EXACT",
    "NRTF_0_2_0_EXACT",
    "NRTF_0_3_0_EXACT",
]
ARM_STYLE = {
    "BYTE_260": dict(label="BYTE_260\n(P6 ref)", short="BYTE_260", color="#6B7280", hatch="///", phase="P6", phase_tag="P6 ref"),
    "BPE_2K": dict(label="BPE_2K\n(P6 ref)", short="BPE_2K", color="#3B6FB6", hatch="\\\\\\", phase="P6", phase_tag="P6 ref"),
    "RTF_0_3_0_EXACT": dict(label="RTF 0.3.0\n(P7)", short="RTF 0.3.0", color="#F2A65A", hatch="", phase="P7", phase_tag="P7 meas."),
    "RTF_0_4_0_EXACT": dict(label="RTF 0.4.0\n(P8 current)", short="RTF 0.4.0", color="#D95F02", hatch="", phase="P8", phase_tag="P8 meas."),
    "NRTF_0_2_0_EXACT": dict(label="NRTF 0.2.0*\n(P7)", short="NRTF 0.2.0*", color="#7CC9B8", hatch="", phase="P7", phase_tag="P7 meas."),
    "NRTF_0_3_0_EXACT": dict(label="NRTF 0.3.0*\n(P8 current)", short="NRTF 0.3.0*", color="#1B9E77", hatch="", phase="P8", phase_tag="P8 meas."),
}
NONCANON_NOTE = "NRTF* = NON_CANONICAL_INTERNAL_PROTOTYPE (not canonical; rights/canonical acceptance NOT_VALIDATED)."
P6_REF_NOTE = "P6 BYTE_260 / BPE_2K values are lossless reference baselines carried forward from Phase 6; they are NOT Phase 8 joint re-runs."

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelweight": "normal",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
    "figure.titlesize": 16.0,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

FOOTER_COLOR = "#555555"


def mean_sd(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return (None, None)
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return (m, sd)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Evidence loading
# ---------------------------------------------------------------------------
def load_p6():
    runs = load_json(P6R / "results" / "remediated_50run_eval.json")["runs"]
    orig = {}
    for ds in DS_ORDER:
        for arm in ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]:
            rs = [r for r in runs if r["dataset"] == ds and r["arm"] == arm]
            if not rs:
                continue
            test_acc = mean_sd([r["test"].get("value_known_acc") for r in rs])
            test_struct = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
            test_overall = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
            test_ss = mean_sd([r["test"].get("structural_share") for r in rs])
            test_vs = mean_sd([r["test"].get("value_known_share") for r in rs])
            bpb = mean_sd([r.get("test_bpb") for r in rs])
            orig[(ds, arm)] = dict(
                n=len(rs),
                params=rs[0]["params"]["total_trainable_params"],
                epochs=mean_sd([r["train_corpus_epochs"] for r in rs])[0],
                epochs_sd=mean_sd([r["train_corpus_epochs"] for r in rs])[1],
                peak_mb=mean_sd([r["peak_alloc_bytes"] / (1024 * 1024) for r in rs])[0],
                train_seconds=mean_sd([r["train_seconds"] for r in rs])[0],
                test_bpb=bpb[0],
                test_bpb_sd=bpb[1],
                value_known_acc=test_acc[0],
                value_known_acc_sd=test_acc[1],
                structural_top1_acc=test_struct[0],
                structural_top1_acc_sd=test_struct[1],
                overall_top1_acc=test_overall[0],
                overall_top1_acc_sd=test_overall[1],
                structural_share=test_ss[0],
                value_known_share=test_vs[0],
                bpt=mean_sd([r["test"].get("overall_bpt") for r in rs])[0],
            )
    stats = load_json(P6R / "PHASE6_REMEDIATION_RESULTS.json")
    rem_groups = {}
    for g in stats["statistical_summary"]["new_remediation_gpu_groups"]:
        rem_groups[(g.get("track"), g["dataset"], g["arm"], g.get("max_steps"))] = g
    fig1 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig1_Tokenizer_Compression_and_Vocab.csv")
    fig2 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig2_OOV_and_Roundtrip_Contracts.csv")
    cpu = pd.read_csv(P6R / "results" / "remediated_cpu_scaling.csv")
    return dict(orig=orig, rem_groups=rem_groups, fig1=fig1, fig2=fig2, cpu=cpu)


def load_p7():
    d = load_json(P7 / "results" / "phase7_lm_runs.json")
    runs = d["runs"]
    groups = {}
    for arm in ["RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"]:
        for ds in ["gsm8k_main", "cpython_stdlib"]:
            rs = [r for r in runs if r["arm"] == arm and r["dataset"] == ds]
            if not rs:
                continue
            bpb = mean_sd([r["test_bpb"] for r in rs])
            vk = mean_sd([r["test"].get("value_known_acc") for r in rs])
            vk_val = mean_sd([r["validation"].get("value_known_acc") for r in rs])
            ov = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
            st = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
            ss = mean_sd([r["test"].get("structural_share") for r in rs])
            bpt = mean_sd([r["test"].get("overall_bpt") for r in rs])
            ep = mean_sd([r["train_corpus_epochs"] for r in rs])
            ts = mean_sd([r["train_seconds"] for r in rs])
            groups[(ds, arm)] = dict(
                n=len(rs),
                params=rs[0]["params"]["total_params"],
                embedding_params=rs[0]["params"].get("embedding_params"),
                vocab_size=rs[0]["vocab_size"],
                epochs=ep[0], epochs_sd=ep[1],
                train_seconds=ts[0],
                test_bpb=bpb[0], test_bpb_sd=bpb[1],
                value_known_acc=vk[0], value_known_acc_sd=vk[1],
                validation_value_known_acc=vk_val[0],
                overall_top1_acc=ov[0], overall_top1_acc_sd=ov[1],
                structural_top1_acc=st[0], structural_top1_acc_sd=st[1],
                structural_share=ss[0],
                test_bpt=bpt[0], test_bpt_sd=bpt[1],
                canonical_status=rs[0].get("canonical_status"),
            )
    rtf_int = pd.read_csv(P7 / "PHASE7_RTF_BASELINE_VS_IMPROVED.csv")
    nrtf_int = pd.read_csv(P7 / "PHASE7_NRTF_BASELINE_VS_IMPROVED.csv")
    return dict(groups=groups, rtf_int=rtf_int, nrtf_int=nrtf_int)


def load_p8():
    bench = pd.read_csv(P8 / "PHASE8_BENCHMARK_RESULTS.csv")
    recon = pd.read_csv(P8 / "PHASE8_RECONSTRUCTION_RESULTS.csv")
    oov = pd.read_csv(P8 / "PHASE8_OOV_RESULTS.csv")
    lm = load_json(P8 / "results" / "phase8_lm_bounded_runs.json")["runs"]
    groups = {}
    for arm in ["RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"]:
        rs = [r for r in lm if r["arm"] == arm]
        bpb = mean_sd([r["test_bpb"] for r in rs])
        vk = mean_sd([r["test"].get("value_known_acc") for r in rs])
        vk_val = mean_sd([r["validation"].get("value_known_acc") for r in rs])
        ov = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
        st = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
        ss = mean_sd([r["test"].get("structural_share") for r in rs])
        bpt = mean_sd([r["test"].get("overall_bpt") for r in rs])
        ep = mean_sd([r["train_corpus_epochs"] for r in rs])
        ts = mean_sd([r["train_seconds"] for r in rs])
        pk = mean_sd([r.get("peak_alloc_mb") for r in rs])
        groups[(rs[0]["dataset"], arm)] = dict(
            n=len(rs),
            params=rs[0]["params"]["total_params"],
            embedding_params=rs[0]["params"].get("embedding_params"),
            vocab_size=rs[0]["vocab_size"],
            epochs=ep[0], epochs_sd=ep[1],
            train_seconds=ts[0],
            peak_mb=pk[0],
            test_bpb=bpb[0], test_bpb_sd=bpb[1],
            value_known_acc=vk[0], value_known_acc_sd=vk[1],
            validation_value_known_acc=vk_val[0],
            overall_top1_acc=ov[0], overall_top1_acc_sd=ov[1],
            structural_top1_acc=st[0], structural_top1_acc_sd=st[1],
            structural_share=ss[0],
            test_bpt=bpt[0], test_bpt_sd=bpt[1],
            canonical_status=rs[0].get("canonical_status"),
        )
    return dict(bench=bench, recon=recon, oov=oov, groups=groups)


P6D = load_p6()
P7D = load_p7()
P8D = load_p8()


# ---------------------------------------------------------------------------
# Source_Data builders (all values derived from existing evidence files)
# ---------------------------------------------------------------------------
def build_fig01():
    rows = []
    # BYTE / BPE P6 tokenizer reference
    for _, r in P6D["fig1"].iterrows():
        if r["arm"] not in ("BYTE_260", "BPE_2K"):
            continue
        rows.append(dict(
            chart_id="Fig01", dataset=r["dataset"], dataset_label=DS_LABEL[r["dataset"]],
            arm_id=r["arm"], architecture=r["arm"].split("_")[0], version_label=r["arm"],
            phase="P6", provenance_status="P6 lossless reference baseline carried forward",
            lossless_status="lossless (P6 baseline; source roundtrip 100%)",
            vocab_size=int(r["vocab_size"]), tokens_per_byte=float(r["tokens_per_utf8_byte"]),
            unit="tokens per UTF-8 byte", source_ref="TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/figures/Source_Data/Fig1_Tokenizer_Compression_and_Vocab.csv (test split)",
            notes="P6 reference baseline; not re-run in P8 benchmark.",
        ))
    # RTF / NRTF P7 intrinsic exact
    rtf_map = {
        "gsm8k_main": ("RTF_0_3_0_exact_ws", "gsm8k_main"),
        "cpython_stdlib": ("RTF_0_3_0_exact_ws", "cpython_stdlib"),
        "mbpp_sanitized": ("RTF_0_3_0_exact_ws", "mbpp_sanitized"),
    }
    for ds in DS_ORDER:
        r = P7D["rtf_int"][(P7D["rtf_int"]["dataset"] == ds) & (P7D["rtf_int"]["variant"] == "RTF_0_3_0_exact_ws")].iloc[0]
        rows.append(dict(
            chart_id="Fig01", dataset=ds, dataset_label=DS_LABEL[ds],
            arm_id="RTF_0_3_0_EXACT", architecture="RTF", version_label="RTF 0.3.0 exact",
            phase="P7", provenance_status="P7 measured exact lossless (P8 re-bench rounded 0.9753/1.1268/1.2585)",
            lossless_status="lossless byte-exact (100%)",
            vocab_size=int(r["vocab_size"]), tokens_per_byte=float(r["tokens_per_utf8_byte"]),
            unit="tokens per UTF-8 byte", source_ref="TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/PHASE7_RTF_BASELINE_VS_IMPROVED.csv (test split, RTF_0_3_0_exact_ws)",
            notes="P7 RTF 0.3.0 exact whitespace-preserving lossless tokenizer.",
        ))
        r = P7D["nrtf_int"][(P7D["nrtf_int"]["dataset"] == ds) & (P7D["nrtf_int"]["variant"] == "NRTF_0_2_0_exact_proto")].iloc[0]
        rows.append(dict(
            chart_id="Fig01", dataset=ds, dataset_label=DS_LABEL[ds],
            arm_id="NRTF_0_2_0_EXACT", architecture="NRTF", version_label="NRTF 0.2.0* exact",
            phase="P7", provenance_status="P7 measured exact prototype (P8 re-bench rounded 0.5098/0.5108/0.7032)",
            lossless_status="lossless byte-exact (100%)",
            vocab_size=int(r["vocab_size"]), tokens_per_byte=float(r["tokens_per_utf8_byte"]),
            unit="tokens per UTF-8 byte", source_ref="TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/PHASE7_NRTF_BASELINE_VS_IMPROVED.csv (test split, NRTF_0_2_0_exact_proto)",
            notes="NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0; lossless exact prototype.",
        ))
    # P8 current exact arms
    for ds in DS_ORDER:
        for arm, arch, ver, canon in [
            ("RTF_0_4_0_exact", "RTF", "RTF 0.4.0 exact", "P8 validated engineering candidate"),
            ("NRTF_0_3_0_proto", "NRTF", "NRTF 0.3.0* exact", "NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0"),
        ]:
            r = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == arm)].iloc[0]
            arm_id = "RTF_0_4_0_EXACT" if arch == "RTF" else "NRTF_0_3_0_EXACT"
            rows.append(dict(
                chart_id="Fig01", dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm_id, architecture=arch, version_label=ver,
                phase="P8", provenance_status=f"P8 measured exact lossless ({canon})",
                lossless_status="lossless byte-exact (100% SHA-256 parity in P8; NRTF non-canonical)" if arch == "NRTF" else "lossless byte-exact (100% SHA-256 parity in P8)",
                vocab_size=int(r["vocab_size"]), tokens_per_byte=float(r["tokens_per_byte"]),
                unit="tokens per UTF-8 byte", source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv (test split, repeat=5)",
                notes="P8 current exact tokenizer." if arch == "RTF" else "NRTF non-canonical internal prototype; canonical rights NOT_VALIDATED.",
            ))
    df = pd.DataFrame(rows)
    order_key = {a: i for i, a in enumerate(ARM_ORDER)}
    df["_o"] = df["arm_id"].map(order_key)
    df["_d"] = df["dataset"].map({d: i for i, d in enumerate(DS_ORDER)})
    df = df.sort_values(["_d", "_o"]).drop(columns=["_o", "_d"]).reset_index(drop=True)
    df.to_csv(SRC / "Fig01_Master_Tokens_Per_Byte.csv", index=False)
    return df


def build_fig02():
    rows = []
    # P6 BYTE/BPE reference
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm, ref, phase_ref in [
            ("BYTE_260", "BYTE_260", "P6 BYTE_260 lossless reference baseline carried forward (n=5; 600 steps)"),
            ("BPE_2K", "BPE_2K", "P6 BPE_2K lossless reference baseline carried forward (n=5; 600 steps)"),
        ]:
            g = P6D["orig"][(ds, arm)]
            rows.append(dict(
                chart_id="Fig02", dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm, architecture=arm.split("_")[0], version_label=arm,
                phase="P6", provenance_type="P6_reference_hatched",
                phase_provenance=phase_ref,
                n_seeds=g["n"], bpb_mean=g["test_bpb"], bpb_sd=g["test_bpb_sd"],
                bpb_status="MEASURED (lossless reference)",
                total_params=g["params"], train_corpus_epochs=g["epochs"],
                value_known_acc_test_pct=g["value_known_acc"] * 100.0,
                value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
                source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (re-evaluated original 5 seeds/cell)",
                notes="P6 reference carried into Phase 10; NOT a Phase 8 joint re-run.",
            ))
    # P7 measured (GSM8K + Stdlib)
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm, arch, ver, canon_note in [
            ("RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P7 candidate"),
            ("NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0"),
        ]:
            g = P7D["groups"][(ds, arm)]
            rows.append(dict(
                chart_id="Fig02", dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm, architecture=arch, version_label=ver,
                phase="P7", provenance_type="P7_P8_measured_solid",
                phase_provenance=f"P7 measured {ver} ({canon_note}; n=3; 600 steps; raw JSON test split)",
                n_seeds=g["n"], bpb_mean=g["test_bpb"], bpb_sd=g["test_bpb_sd"],
                bpb_status="MEASURED (byte-exact 100%)",
                total_params=g["params"], train_corpus_epochs=g["epochs"],
                value_known_acc_test_pct=g["value_known_acc"] * 100.0,
                value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
                source_ref="TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/results/phase7_lm_runs.json (test split; n=3)",
                notes="Values are test-split means used in P7 reports; validation vs test split differs slightly."
                      + (" NRTF non-canonical (DEF-P7-01 label fixed in Phase 10 presentation)." if arch == "NRTF" else ""),
            ))
    # P8 measured (Stdlib only)
    for arm, arch, ver in [
        ("RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact"),
        ("NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact"),
    ]:
        g = P8D["groups"][("cpython_stdlib", arm)]
        rows.append(dict(
            chart_id="Fig02", dataset="cpython_stdlib", dataset_label=DS_LABEL["cpython_stdlib"],
            arm_id=arm, architecture=arch, version_label=ver,
            phase="P8", provenance_type="P7_P8_measured_solid",
            phase_provenance=f"P8 measured {ver} ({g['canonical_status']}; n=3; 600 steps; CPython Stdlib only)",
            n_seeds=g["n"], bpb_mean=g["test_bpb"], bpb_sd=g["test_bpb_sd"],
            bpb_status="MEASURED (byte-exact 100%)",
            total_params=g["params"], train_corpus_epochs=g["epochs"],
            value_known_acc_test_pct=g["value_known_acc"] * 100.0,
            value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
            source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/results/phase8_lm_bounded_runs.json (test split; n=3)",
            notes="NRTF non-canonical internal prototype; canonical rights NOT_VALIDATED." if arch == "NRTF" else "P8 current exact engineering candidate.",
        ))
    # explicit NOT MEASURED cells
    measured = {(r["dataset"], r["arm_id"]) for r in rows}
    for ds in DS_ORDER:
        for arm in ARM_ORDER:
            if (ds, arm) in measured:
                continue
            st = ARM_STYLE[arm]
            rows.append(dict(
                chart_id="Fig02", dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm, architecture="NRTF" if arm.startswith("NRTF") else ("RTF" if arm.startswith("RTF") else arm.split("_")[0]),
                version_label=st["short"], phase=st["phase"],
                provenance_type="P6_reference_hatched" if st["phase"] == "P6" else "P7_P8_measured_solid",
                phase_provenance=f"{st['phase']} {st['short']} - NOT MEASURED on {DS_SHORT[ds]}",
                n_seeds=None, bpb_mean=None, bpb_sd=None,
                bpb_status="NOT_MEASURED", total_params=None, train_corpus_epochs=None,
                value_known_acc_test_pct=None, value_known_acc_sd_pct=None,
                source_ref="No LM run exists for this (dataset, arm, phase) combination in P6/P7/P8 evidence.",
                notes="Explicit NOT MEASURED cell; do not impute or carry over from another dataset.",
            ))
    df = pd.DataFrame(rows)
    # ensure deterministic order: dataset, arm
    df["_d"] = df["dataset"].map({d: i for i, d in enumerate(DS_ORDER)})
    df["_a"] = df["arm_id"].map({a: i for i, a in enumerate(ARM_ORDER)})
    df = df.sort_values(["_d", "_a"]).drop(columns=["_d", "_a"]).reset_index(drop=True)
    df.to_csv(SRC / "Fig02_Master_BPB_Comparison.csv", index=False)
    return df


def build_fig03():
    rows = []
    p8_arm_map = [
        ("RTF_0_3_0_exact", "RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P7 version re-benchmarked in P8"),
        ("RTF_0_4_0_exact", "RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8 current exact candidate"),
        ("NRTF_0_2_0_proto", "NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "P7 prototype re-benchmarked in P8; NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0"),
        ("NRTF_0_3_0_proto", "NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8 current prototype; NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0"),
    ]
    for ds in DS_ORDER:
        for p8arm, arm_id, arch, ver, note in p8_arm_map:
            r = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == p8arm)].iloc[0]
            rows.append(dict(
                chart_id="Fig03", panel="A_P8_controlled_lossless",
                condition="P8 idle-host whole-test-split, repeat=5, raw encode; lossless exact only",
                dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm_id, architecture=arch, version_label=ver,
                phase="P8 measurement (P7 version)" if arm_id in ("RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT") else "P8 measurement (P8 version)",
                lossless_status="lossless exact (100% byte-exact)", decode_mode="raw_byte_decode",
                metric="encode_throughput", value=float(r["enc_mean_mb_s"]), sd_value=float(r["enc_sd_mb_s"]),
                unit="MB/s (higher is better)", n_docs=int(r["docs"]), repeats=5,
                source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv (idle host, repeat=5)",
                notes=note,
            ))
    # P6 lossless baseline reference, CPython Stdlib, N=500 docs batch
    cpu = P6D["cpu"]
    p6_sel = [
        ("BYTE_260", "single_loop", "BYTE_260", "BYTE", "BYTE_260 (single loop)"),
        ("BPE_2K", "single_loop", "BPE_2K", "BPE", "BPE_2K (single loop)"),
        ("BPE_2K_BATCH", "rust_batch", "BPE_2K_BATCH", "BPE", "BPE_2K (Rust batch)"),
    ]
    for cpu_arm, mode, arm_id, arch, ver in p6_sel:
        r = cpu[(cpu["dataset"] == "cpython_stdlib") & (cpu["batch_size_docs"] == 500) &
                (cpu["arm"] == cpu_arm) & (cpu["mode"] == mode)].iloc[0]
        rows.append(dict(
            chart_id="Fig03", panel="B_P6_lossless_reference",
            condition="P6 idle-host N=500-doc batch (3,637,924 UTF-8 bytes), repeat=10; different harness/corpus slice from P8",
            dataset="cpython_stdlib", dataset_label=DS_LABEL["cpython_stdlib"],
            arm_id=arm_id, architecture=arch, version_label=ver,
            phase="P6 reference", lossless_status="lossless baseline (P6 source roundtrip 100%)",
            decode_mode="n/a (encode)",
            metric="encode_throughput", value=float(r["encode_mb_s"]), sd_value=None,
            unit="MB/s (higher is better)", n_docs=500, repeats=int(r["repeats"]),
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_cpu_scaling.csv (N=500, cpython_stdlib)",
            notes="P6 reference condition only; do NOT rank directly against P8 whole-test-split panel.",
        ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig03_Encode_Throughput_Comparison.csv", index=False)
    return df


def build_fig04():
    rows = []
    p8_arm_map = [
        ("RTF_0_3_0_exact", "RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P7 version re-benchmarked in P8"),
        ("RTF_0_4_0_exact", "RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8 current exact candidate"),
        ("NRTF_0_2_0_proto", "NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "P7 prototype re-benchmarked in P8; NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0"),
        ("NRTF_0_3_0_proto", "NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8 current prototype; NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0"),
    ]
    for ds in DS_ORDER:
        for p8arm, arm_id, arch, ver, note in p8_arm_map:
            r = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == p8arm)].iloc[0]
            rows.append(dict(
                chart_id="Fig04", panel="A_P8_controlled_lossless",
                condition="P8 idle-host whole-test-split, repeat=5, raw_byte_decode; lossless primary panel",
                dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm_id, architecture=arch, version_label=ver,
                phase="P8 measurement (P7 version)" if arm_id in ("RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT") else "P8 measurement (P8 version)",
                lossless_status="lossless exact (100% byte-exact)", decode_mode="raw_byte_decode",
                metric="decode_throughput", value=float(r["dec_mean_mb_s"]), sd_value=float(r["dec_sd_mb_s"]),
                unit="MB/s (higher is better)", n_docs=int(r["docs"]), repeats=5,
                source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv (idle host, repeat=5)",
                notes=note,
            ))
    cpu = P6D["cpu"]
    p6_sel = [
        ("BYTE_260", "single_loop", "BYTE_260", "BYTE", "BYTE_260 (single loop)"),
        ("BPE_2K", "single_loop", "BPE_2K", "BPE", "BPE_2K (single loop)"),
        ("BPE_2K_BATCH", "rust_batch", "BPE_2K_BATCH", "BPE", "BPE_2K (Rust batch)"),
    ]
    for cpu_arm, mode, arm_id, arch, ver in p6_sel:
        r = cpu[(cpu["dataset"] == "cpython_stdlib") & (cpu["batch_size_docs"] == 500) &
                (cpu["arm"] == cpu_arm) & (cpu["mode"] == mode)].iloc[0]
        rows.append(dict(
            chart_id="Fig04", panel="B_P6_lossless_reference",
            condition="P6 idle-host N=500-doc batch (3,637,924 UTF-8 bytes), repeat=10; different harness/corpus slice from P8",
            dataset="cpython_stdlib", dataset_label=DS_LABEL["cpython_stdlib"],
            arm_id=arm_id, architecture=arch, version_label=ver,
            phase="P6 reference", lossless_status="lossless baseline (P6 source roundtrip 100%)",
            decode_mode="lossless decode (P6 benchmark)",
            metric="decode_throughput", value=float(r["decode_mb_s"]), sd_value=None,
            unit="MB/s (higher is better)", n_docs=500, repeats=int(r["repeats"]),
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_cpu_scaling.csv (N=500, cpython_stdlib)",
            notes="P6 reference condition only; do NOT rank directly against P8 whole-test-split panel.",
        ))
    # Panel C historical lossy legacy arms from P8 benchmark
    for ds in DS_ORDER:
        for p8arm, arm_id, arch, ver, status in [
            ("RTF_0_2_1_orig", "RTF_0_2_1_ORIG", "RTF", "RTF 0.2.1 (legacy lossy)", "lossy legacy canonical (0% byte-exact; UNK on unseen words)"),
            ("NRTF_0_1_0_proto", "NRTF_0_1_0_PROTO", "NRTF", "NRTF 0.1.0* (legacy lossy)", "lossy legacy prototype (0% byte-exact; NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0)"),
        ]:
            r = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == p8arm)].iloc[0]
            rows.append(dict(
                chart_id="Fig04", panel="C_P8_historical_lossy_legacy",
                condition="P8 idle-host repeat=5 legacy_string_or_sym_decode; LOSSY LEGACY, 0% byte-exact; NOT comparable to raw_byte_decode",
                dataset=ds, dataset_label=DS_LABEL[ds],
                arm_id=arm_id, architecture=arch, version_label=ver,
                phase="P8 re-benchmark of legacy version", lossless_status=status,
                decode_mode=str(r["decode_bench_mode"]),
                metric="decode_throughput", value=float(r["dec_mean_mb_s"]), sd_value=float(r["dec_sd_mb_s"]),
                unit="MB/s (historical lossy reference only)", n_docs=int(r["docs"]), repeats=5,
                source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv + PHASE8_RECONSTRUCTION_RESULTS.csv",
                notes="Historical lossy panel: faster symbol/string dump does NOT represent lossless reconstruction.",
            ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig04_Decode_Throughput_Comparison.csv", index=False)
    return df


def build_fig05():
    recon = P8D["recon"].copy()
    oov = P8D["oov"].copy()
    df = recon.merge(
        oov[["dataset", "arm", "oov_unk_count", "oov_pct", "fallback_token_count", "fallback_pct"]],
        on=["dataset", "arm"], how="left", validate="one_to_one",
    )
    arm_meta = {
        "RTF_0_2_1_orig": ("RTF_0_2_1_ORIG", "RTF", "RTF 0.2.1", "legacy lossy canonical"),
        "RTF_0_3_0_exact": ("RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P8 re-benchmark of P7 exact version"),
        "RTF_0_4_0_exact": ("RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8 current exact candidate"),
        "RTF_0_4_0_struct_bf": ("RTF_0_4_0_STRUCT_BF", "RTF", "RTF 0.4.0 struct_bf", "lossy structural-backoff diagnostic"),
        "NRTF_0_1_0_proto": ("NRTF_0_1_0_PROTO", "NRTF", "NRTF 0.1.0*", "legacy lossy prototype; NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0"),
        "NRTF_0_2_0_proto": ("NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "P8 re-benchmark of P7 exact prototype; NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0"),
        "NRTF_0_3_0_proto": ("NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8 current prototype; NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0"),
    }
    rows = []
    for _, r in df.iterrows():
        arm_id, arch, ver, note = arm_meta[r["arm"]]
        rows.append(dict(
            chart_id="Fig05", dataset=r["dataset"], dataset_label=DS_LABEL[r["dataset"]],
            track=r["track"], arm_id=arm_id, p8_arm=r["arm"], architecture=arch,
            version_label=ver,
            phase="P8 benchmark",
            lossless_status=note + "; exact=" + ("100%" if float(r["exact_byte_pct"]) == 100.0 else "0%"),
            docs_tested=int(r["docs_tested"]),
            exact_byte_sha256_hits=int(r["exact_byte_sha256_hits"]),
            exact_byte_pct=float(r["exact_byte_pct"]),
            oov_unk_count=int(r["oov_unk_count"]),
            oov_pct=float(r["oov_pct"]),
            fallback_token_count=int(r["fallback_token_count"]),
            fallback_pct=float(r["fallback_pct"]),
            decode_mode=r["decode_mode"],
            source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_RECONSTRUCTION_RESULTS.csv + PHASE8_OOV_RESULTS.csv",
            notes="Exact arms: 0% OOV via UTF-8 byte fallback; fallback share shown in fallback_pct. Legacy lossy arms and struct_bf: 0% byte-exact.",
        ))
    out = pd.DataFrame(rows)
    out.to_csv(SRC / "Fig05_Losslessness_OOV_Comparison.csv", index=False)
    return out


def build_fig06():
    e3 = P6D["rem_groups"][("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)]
    e3_484 = P6D["rem_groups"][("E3", "gsm8k_main", "BPE_2K_CAP_7M", 484)]
    e2_rtf = P6D["rem_groups"][("E2", "gsm8k_main", "RTF_FLAT", 701)]
    orig_rtf = P6D["orig"][("gsm8k_main", "RTF_FLAT")]
    rows = [
        dict(
            chart_id="Fig06", panel="matched_600_step_primary", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"],
            arm_id="BPE_2K_CAP_7M", architecture="BPE", version_label="BPE_2K_CAP_7M (600 steps)",
            phase="P6 Track E3", steps=600, n_seeds=e3["overall_top1_acc"]["n"],
            total_params=e3["params"]["total_params"],
            train_corpus_epochs=e3["train_corpus_epochs_mean"],
            value_known_acc_pct=e3["value_known_acc"]["mean"] * 100.0,
            value_known_acc_sd_pct=e3["value_known_acc"]["sd"] * 100.0,
            bpb_mean=e3["test_bpb"]["mean"], bpb_sd=e3["test_bpb"]["sd"], bpb_status="MEASURED (lossless BPE)",
            overall_top1_acc_pct=e3["overall_top1_acc"]["mean"] * 100.0,
            structural_top1_acc_pct=None,
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (new_remediation_gpu_groups E3, 600 steps, n=3)",
            matched_budget_qualifier="Steps matched (600); total parameters ~7.1M matched (7,107,840 vs 7,092,736) but ARCHITECTURE IS NOT MATCHED (E3 d_model=320, n_layers=5, ffn=1344; shared core 6,452,480 vs baseline 3,225,088) and exposure/n differ (2.463 vs 1.702 epochs; n=3 vs n=5); no equivalence test.",
            notes="Total-parameter-matched BPE control (~7.11M total params; architecture NOT matched) at nominal 600 steps; exposure 2.463 epochs, n=3; near tie with RTF_FLAT (0.0435 pp) cannot be attributed to tokenizer family and is not a capacity-matched tokenizer win.",
        ),
        dict(
            chart_id="Fig06", panel="matched_600_step_primary", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"],
            arm_id="RTF_FLAT", architecture="RTF", version_label="RTF_FLAT 0.2.1 (600 steps, original)",
            phase="P6 original checkpoint (re-evaluated)", steps=600, n_seeds=orig_rtf["n"],
            total_params=orig_rtf["params"],
            train_corpus_epochs=orig_rtf["epochs"],
            value_known_acc_pct=orig_rtf["value_known_acc"] * 100.0,
            value_known_acc_sd_pct=orig_rtf["value_known_acc_sd"] * 100.0,
            bpb_mean=None, bpb_sd=None, bpb_status="NOT COMPARABLE (lossy RTF 0.2.1; no byte-exact BPB)",
            overall_top1_acc_pct=orig_rtf["overall_top1_acc"] * 100.0,
            structural_top1_acc_pct=orig_rtf["structural_top1_acc"] * 100.0,
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (original RTF_FLAT 600 steps, n=5; re-evaluated)",
            matched_budget_qualifier="Steps matched (600); total parameters ~7.1M matched (7,092,736 vs 7,107,840) but ARCHITECTURE IS NOT MATCHED and exposure/n differ (1.702 vs 2.463 epochs; n=5 vs n=3); lossy RTF_FLAT 0.2.1 has NO comparable BPB; no equivalence test.",
            notes="Total-parameter-matched (~7.09M) only at nominal 600 steps; architecture not matched; original exposure 1.702 epochs; original overall acc is structurally inflated (~50% T/R tags).",
        ),
        dict(
            chart_id="Fig06", panel="equal_epoch_context_annotation", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"],
            arm_id="BPE_2K_CAP_7M", architecture="BPE", version_label="BPE_2K_CAP_7M (484 steps, ~2.0 ep)",
            phase="P6 Track E3", steps=484, n_seeds=e3_484["overall_top1_acc"]["n"],
            total_params=e3_484["params"]["total_params"],
            train_corpus_epochs=e3_484["train_corpus_epochs_mean"],
            value_known_acc_pct=e3_484["value_known_acc"]["mean"] * 100.0,
            value_known_acc_sd_pct=e3_484["value_known_acc"]["sd"] * 100.0,
            bpb_mean=e3_484["test_bpb"]["mean"], bpb_sd=e3_484["test_bpb"]["sd"], bpb_status="MEASURED (lossless BPE)",
            overall_top1_acc_pct=e3_484["overall_top1_acc"]["mean"] * 100.0,
            structural_top1_acc_pct=None,
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (new_remediation_gpu_groups E3, 484 steps, n=3)",
            matched_budget_qualifier="Equal-epoch context only (1.988 vs 1.989 epochs) - NOT the primary 600-step bars; steps differ (484 vs 701), total params ~7.1M matched but ARCHITECTURE IS NOT MATCHED; no equivalence test.",
            notes="Equal-epoch context only (not the primary 600-step bars): 1.988 epochs; architecture not matched.",
        ),
        dict(
            chart_id="Fig06", panel="equal_epoch_context_annotation", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"],
            arm_id="RTF_FLAT", architecture="RTF", version_label="RTF_FLAT 0.2.1 (E2 701 steps, ~2.0 ep)",
            phase="P6 Track E2", steps=701, n_seeds=e2_rtf["overall_top1_acc"]["n"],
            total_params=e2_rtf["params"]["total_params"],
            train_corpus_epochs=e2_rtf["train_corpus_epochs_mean"],
            value_known_acc_pct=e2_rtf["value_known_acc"]["mean"] * 100.0,
            value_known_acc_sd_pct=e2_rtf["value_known_acc"]["sd"] * 100.0,
            bpb_mean=None, bpb_sd=None, bpb_status="NOT COMPARABLE (lossy RTF 0.2.1; no byte-exact BPB)",
            overall_top1_acc_pct=e2_rtf["overall_top1_acc"]["mean"] * 100.0,
            structural_top1_acc_pct=e2_rtf["structural_top1_acc"]["mean"] * 100.0,
            source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (new_remediation_gpu_groups E2 RTF_FLAT, 701 steps, n=3)",
            matched_budget_qualifier="Equal-epoch context only (1.989 vs 1.988 epochs) - NOT the primary 600-step bars; steps differ (701 vs 484), total params ~7.1M matched but ARCHITECTURE IS NOT MATCHED; E2 schedule differs (warmup 70 vs 48); no equivalence test.",
            notes="Equal-epoch context only (not the primary 600-step bars): 1.989 epochs; E2 schedule confound (max_steps 701, warmup 70); architecture not matched.",
        ),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig06_Phase6_Matched_Budget_Comparison.csv", index=False)
    return df


def build_fig07():
    rows = []
    specs = [
        ("RTF", "RTF_0_3_0_exact", "RTF_0_4_0_exact", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "RTF 0.3.0 exact", "RTF 0.4.0 exact"),
        ("NRTF", "NRTF_0_2_0_proto", "NRTF_0_3_0_proto", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT", "NRTF 0.2.0* exact", "NRTF 0.3.0* exact"),
    ]
    for arch, p8_old, p8_new, old_id, new_id, old_ver, new_ver in specs:
        for ds in DS_ORDER:
            b_old = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == p8_old)].iloc[0]
            b_new = P8D["bench"][(P8D["bench"]["dataset"] == ds) & (P8D["bench"]["arm"] == p8_new)].iloc[0]
            r_old = P8D["recon"][(P8D["recon"]["dataset"] == ds) & (P8D["recon"]["arm"] == p8_old)].iloc[0]
            r_new = P8D["recon"][(P8D["recon"]["dataset"] == ds) & (P8D["recon"]["arm"] == p8_new)].iloc[0]
            o_old = P8D["oov"][(P8D["oov"]["dataset"] == ds) & (P8D["oov"]["arm"] == p8_old)].iloc[0]
            o_new = P8D["oov"][(P8D["oov"]["dataset"] == ds) & (P8D["oov"]["arm"] == p8_new)].iloc[0]
            metrics = [
                ("tokens_per_byte", "tokens/UTF-8 byte", float(b_old["tokens_per_byte"]), float(b_new["tokens_per_byte"]), "lower_is_better", None, None),
                ("encode_mb_s", "MB/s", float(b_old["enc_mean_mb_s"]), float(b_new["enc_mean_mb_s"]), "higher_is_better", float(b_old["enc_sd_mb_s"]), float(b_new["enc_sd_mb_s"])),
                ("decode_mb_s", "MB/s", float(b_old["dec_mean_mb_s"]), float(b_new["dec_mean_mb_s"]), "higher_is_better", float(b_old["dec_sd_mb_s"]), float(b_new["dec_sd_mb_s"])),
                ("exact_byte_pct", "% docs SHA-256 parity", float(r_old["exact_byte_pct"]), float(r_new["exact_byte_pct"]), "higher_is_better", None, None),
                ("oov_pct", "% test tokens UNK", float(o_old["oov_pct"]), float(o_new["oov_pct"]), "lower_is_better", None, None),
            ]
            for metric, unit, v_old, v_new, direction, sd_old, sd_new in metrics:
                delta = v_new - v_old
                pct = (delta / v_old * 100.0) if v_old != 0 else None
                rows.append(dict(
                    chart_id="Fig07", architecture=arch, dataset=ds, dataset_label=DS_LABEL[ds],
                    metric=metric, unit=unit, direction_better=direction,
                    phase7_arm_id=old_id, phase7_version_label=old_ver,
                    phase8_arm_id=new_id, phase8_version_label=new_ver,
                    phase7_value=v_old, phase8_value=v_new, delta_abs=delta, pct_change=pct,
                    phase7_sd=sd_old, phase8_sd=sd_new,
                    condition="P8 idle-host benchmark (repeat=5) for both versions; exact lossless arms only",
                    source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv, PHASE8_RECONSTRUCTION_RESULTS.csv, PHASE8_OOV_RESULTS.csv",
                    notes=("NRTF exact prototypes are NON_CANONICAL_INTERNAL_PROTOTYPE; canonical rights NOT_VALIDATED." if arch == "NRTF" else "RTF exact lossless arms."),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig07_Phase7_to_Phase8_Improvements.csv", index=False)
    return df


def build_fig08():
    rows = []
    # P6 GSM8K + Stdlib BYTE/BPE
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm, ver in [("BYTE_260", "BYTE_260"), ("BPE_2K", "BPE_2K")]:
            g = P6D["orig"][(ds, arm)]
            rows.append(dict(
                chart_id="Fig08", dataset=ds, dataset_label=DS_LABEL[ds], arm_id=arm,
                architecture=arm.split("_")[0], version_label=ver, phase="P6", phase_role="reference baseline",
                n_seeds=g["n"], status="MEASURED", test_bpb_mean=g["test_bpb"], test_bpb_sd=g["test_bpb_sd"],
                total_params=g["params"], train_corpus_epochs=g["epochs"],
                value_known_acc_test_pct=g["value_known_acc"] * 100.0,
                value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
                overall_top1_acc_pct=g["overall_top1_acc"] * 100.0,
                source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (n=5; test split)",
                notes="P6 reference baseline carried forward; not a P8 joint re-run.",
            ))
    # P6 E3 CAP control GSM8K
    e3 = P6D["rem_groups"][("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)]
    rows.append(dict(
        chart_id="Fig08", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"], arm_id="BPE_2K_CAP_7M",
        architecture="BPE", version_label="BPE_2K_CAP_7M", phase="P6", phase_role="total-parameter-matched control arm (E3); architecture not matched",
        n_seeds=e3["overall_top1_acc"]["n"], status="MEASURED",
        test_bpb_mean=e3["test_bpb"]["mean"], test_bpb_sd=e3["test_bpb"]["sd"],
        total_params=e3["params"]["total_params"], train_corpus_epochs=e3["train_corpus_epochs_mean"],
        value_known_acc_test_pct=e3["value_known_acc"]["mean"] * 100.0,
        value_known_acc_sd_pct=e3["value_known_acc"]["sd"] * 100.0,
        overall_top1_acc_pct=e3["overall_top1_acc"]["mean"] * 100.0,
        source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (E3 600 steps, n=3)",
        notes="P6 total-parameter-matched BPE control (~7.11M total params; architecture NOT matched: d_model=320, n_layers=5, ffn=1344; shared core 6,452,480 vs baseline 3,225,088; embedding/head 655,360 vs 3,867,648; total delta +15,104); GSM8K only, 600 steps, n=3. Not a capacity-matched tokenizer win.",
    ))
    # P7 GSM8K + Stdlib RTF/NRTF
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm, arch, ver, role in [
            ("RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P7 exact candidate"),
            ("NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "P7 exact prototype (non-canonical)"),
        ]:
            g = P7D["groups"][(ds, arm)]
            rows.append(dict(
                chart_id="Fig08", dataset=ds, dataset_label=DS_LABEL[ds], arm_id=arm,
                architecture=arch, version_label=ver, phase="P7", phase_role=role,
                n_seeds=g["n"], status="MEASURED", test_bpb_mean=g["test_bpb"], test_bpb_sd=g["test_bpb_sd"],
                total_params=g["params"], train_corpus_epochs=g["epochs"],
                value_known_acc_test_pct=g["value_known_acc"] * 100.0,
                value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
                overall_top1_acc_pct=g["overall_top1_acc"] * 100.0,
                source_ref="TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/results/phase7_lm_runs.json (n=3; test split)",
                notes=(
                    "NRTF non-canonical; DEF-P7-01 label corrected in Phase 10 presentation."
                    if arch == "NRTF"
                    else "P7 RTF exact. AUDIT FINDING: P7 RTF LM tokenizer fit used split_subwords=False (vocab 11,996 GSM8K / 29,629 CPython), distinct from the P7 intrinsic / P8 benchmark RTF_0_3_0_exact_ws fit (split_subwords=True; vocab 12,002 / 21,706); P7 LM scored tokens (708,120 GSM8K; 1,547,892 CPython) differ from P8 benchmark encoding (711,514; 1,466,002). Token-stream/vocab mismatch disclosed; no rescoring in Phase 10."
                ),
            ))
    # P8 Stdlib
    for arm, arch, ver, role in [
        ("RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8 current exact candidate"),
        ("NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8 current exact prototype (non-canonical)"),
    ]:
        g = P8D["groups"][("cpython_stdlib", arm)]
        rows.append(dict(
            chart_id="Fig08", dataset="cpython_stdlib", dataset_label=DS_LABEL["cpython_stdlib"], arm_id=arm,
            architecture=arch, version_label=ver, phase="P8", phase_role=role,
            n_seeds=g["n"], status="MEASURED", test_bpb_mean=g["test_bpb"], test_bpb_sd=g["test_bpb_sd"],
            total_params=g["params"], train_corpus_epochs=g["epochs"],
            value_known_acc_test_pct=g["value_known_acc"] * 100.0,
            value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
            overall_top1_acc_pct=g["overall_top1_acc"] * 100.0,
            source_ref="TBAF_PHASE8_FINAL_CLOSURE_001/results/phase8_lm_bounded_runs.json (n=3; test split)",
            notes="NRTF non-canonical; canonical rights NOT_VALIDATED." if arch == "NRTF" else "P8 RTF exact current.",
        ))
    # explicit NOT MEASURED P8 GSM8K rows
    for arm, arch, ver, role in [
        ("RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8 current exact candidate"),
        ("NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8 current exact prototype (non-canonical)"),
    ]:
        rows.append(dict(
            chart_id="Fig08", dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"], arm_id=arm,
            architecture=arch, version_label=ver, phase="P8", phase_role=role,
            n_seeds=None, status="NOT_MEASURED", test_bpb_mean=None, test_bpb_sd=None,
            total_params=None, train_corpus_epochs=None,
            value_known_acc_test_pct=None, value_known_acc_sd_pct=None, overall_top1_acc_pct=None,
            source_ref="No P8 GSM8K LM run exists (P8 bounded LM check was CPython Stdlib only).",
            notes="Explicit NOT MEASURED row; not imputed.",
        ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig08_LM_BPB_and_Parameter_Budget.csv", index=False)
    return df


def build_fig09():
    rows = []
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        r = P6D["orig"][(ds, "RTF_FLAT")]
        ss = r["structural_share"] * 100.0
        vs = r["value_known_share"] * 100.0
        other = 100.0 - ss - vs
        for metric, val, definition in [
            ("structural_T_R_share_pct", ss, "Share of scored test positions that are structural T/R tags"),
            ("value_known_share_pct", vs, "Share of scored test positions that are known content tokens"),
            ("other_unk_eos_share_pct", other, "Remainder: UNK + EOS/special positions"),
        ]:
            rows.append(dict(
                chart_id="Fig09", panel="position_composition", dataset=ds, dataset_label=DS_LABEL[ds],
                arm="RTF_FLAT", metric=metric, value_pct=val, unit="% of scored test positions",
                definition=definition,
                source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (original RTF_FLAT test split, n=5)",
                notes="RTF 0.2.1 lossy; token stream contains alternating structural T:/R: tags.",
            ))
        # accuracy bars
        rtf = P6D["orig"][(ds, "RTF_FLAT")]
        byte = P6D["orig"][(ds, "BYTE_260")]
        bpe = P6D["orig"][(ds, "BPE_2K")]
        for arm, metric, val, src in [
            ("RTF_FLAT", "overall_top1_acc_pct", rtf["overall_top1_acc"] * 100.0, "RTF_FLAT overall top-1 (structurally influenced)"),
            ("RTF_FLAT", "structural_top1_acc_pct", rtf["structural_top1_acc"] * 100.0, "RTF_FLAT structural T/R tag acc"),
            ("RTF_FLAT", "value_known_acc_pct", rtf["value_known_acc"] * 100.0, "RTF_FLAT value-known content accuracy (tokenization-dependent descriptive content-position accuracy; excludes structural T/R and UNK/special positions; denominators and target counts differ across arms)"),
            ("BYTE_260", "value_known_acc_pct", byte["value_known_acc"] * 100.0, "BYTE_260 value-known content accuracy reference (tokenization-dependent; different denominator)"),
            ("BPE_2K", "value_known_acc_pct", bpe["value_known_acc"] * 100.0, "BPE_2K value-known content accuracy reference (tokenization-dependent; different denominator)"),
        ]:
            vk_note = (
                "Value-known accuracy is a tokenization-dependent descriptive content-position accuracy, NOT a general fairness anchor: denominators and target counts differ across arms. "
                + (
                    "GSM8K value-known targets: BYTE_260 727,372 of 728,686 scored tokens; BPE_2K 249,841 of 251,156; RTF_FLAT 201,226 of 411,528; NRTF_CLEANROOM 123,936 of 133,264. "
                    if ds == "gsm8k_main"
                    else "CPython value-known targets: BYTE_260 1,296,026 of 1,296,203 scored tokens; BPE_2K 427,448 of 427,626; RTF_FLAT 155,244 of 336,608; NRTF_CLEANROOM 117,726 of 141,454. "
                )
                + "Structural tag accuracy is high because tags are predictable; overall accuracy mixes ~50% structural positions with content positions."
            )
            rows.append(dict(
                chart_id="Fig09", panel="accuracy", dataset=ds, dataset_label=DS_LABEL[ds],
                arm=arm, metric=metric, value_pct=val, unit="Accuracy (%)",
                definition=src,
                source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json (test split, n=5)",
                notes=vk_note,
            ))
        # V2 footnote annotation values
        e1 = P6D["rem_groups"][("E1", ds, "RTF_FACTORED_V2", 600)]
        for metric, val in [
            ("overall_top1_acc_pct", e1["overall_top1_acc"]["mean"] * 100.0),
            ("structural_top1_acc_pct", e1["structural_top1_acc"]["mean"] * 100.0),
            ("value_known_acc_pct", e1["value_known_acc"]["mean"] * 100.0),
        ]:
            rows.append(dict(
                chart_id="Fig09", panel="v2_annotation", dataset=ds, dataset_label=DS_LABEL[ds],
                arm="RTF_FACTORED_V2", metric=metric, value_pct=val, unit="Accuracy (%)",
                definition=f"P6 E1 RTF_FACTORED_V2 {metric}",
                source_ref="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (E1 RTF_FACTORED_V2, n=3)",
                notes="V2 annotation only: pattern persists under chain-rule model-side factoring.",
            ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig09_Structural_Tag_Inflation.csv", index=False)
    return df


def build_fig10():
    # Curated dashboard rows; numeric evidence values only, explicit cells for P6 reference conditions.
    def p6_cpu(arm, mode, metric):
        r = P6D["cpu"][(P6D["cpu"]["dataset"] == "cpython_stdlib") & (P6D["cpu"]["batch_size_docs"] == 500) &
                       (P6D["cpu"]["arm"] == arm) & (P6D["cpu"]["mode"] == mode)].iloc[0]
        return float(r[metric])

    rows = []
    # BYTE_260
    g = P6D["orig"][("cpython_stdlib", "BYTE_260")]
    rows.append(dict(
        chart_id="Fig10", arm_id="BYTE_260", architecture="BYTE", version_label="BYTE_260",
        phase="P6", governance_status="P6 lossless reference baseline (not RTF/NRTF)",
        tokens_per_byte_cpython=1.0002751649067898, lossless_pct=100.0,
        encode_p8_controlled_mb_s=None, encode_p8_note="NOT MEASURED in P8",
        encode_p6_ref_mb_s=p6_cpu("BYTE_260", "single_loop", "encode_mb_s"), encode_p6_ref_note="P6 ref: 46.50 MB/s (N=500 docs, repeat=10; different harness)",
        decode_p8_controlled_mb_s=None, decode_p8_note="NOT MEASURED in P8",
        decode_p6_ref_mb_s=p6_cpu("BYTE_260", "single_loop", "decode_mb_s"), decode_p6_ref_note="P6 ref: 21.68 MB/s (N=500 docs, repeat=10; different harness)",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note=f"P6 peak ~{g['peak_mb']:.1f} MB",
        source_refs="P6 Fig1, Fig2, remediated_50run_eval, remediated_cpu_scaling",
        notes="BYTE lossless baseline; P6 source roundtrip 100%; P6 BPB 2.8794; CPython content acc 45.91%.",
    ))
    # BPE_2K
    g = P6D["orig"][("cpython_stdlib", "BPE_2K")]
    bpe_single_enc = p6_cpu("BPE_2K", "single_loop", "encode_mb_s")
    bpe_batch_enc = p6_cpu("BPE_2K_BATCH", "rust_batch", "encode_mb_s")
    bpe_single_dec = p6_cpu("BPE_2K", "single_loop", "decode_mb_s")
    bpe_batch_dec = p6_cpu("BPE_2K_BATCH", "rust_batch", "decode_mb_s")
    rows.append(dict(
        chart_id="Fig10", arm_id="BPE_2K", architecture="BPE", version_label="BPE_2K",
        phase="P6", governance_status="P6 lossless reference baseline (not RTF/NRTF)",
        tokens_per_byte_cpython=0.33003724718263416, lossless_pct=100.0,
        encode_p8_controlled_mb_s=None, encode_p8_note="NOT MEASURED in P8",
        encode_p6_ref_mb_s=bpe_single_enc,
        encode_p6_ref_note=f"P6 ref single-loop: {bpe_single_enc:.2f} MB/s (Rust batch {bpe_batch_enc:.2f} MB/s); different harness",
        decode_p8_controlled_mb_s=None, decode_p8_note="NOT MEASURED in P8",
        decode_p6_ref_mb_s=bpe_single_dec,
        decode_p6_ref_note=f"P6 ref single-loop: {bpe_single_dec:.2f} MB/s (Rust batch {bpe_batch_dec:.2f} MB/s); different harness",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note=f"P6 peak ~{g['peak_mb']:.1f} MB",
        source_refs="P6 Fig1, Fig2, remediated_50run_eval, remediated_cpu_scaling",
        notes="Lowest CPython tokens/byte among the six dashboard arms (0.330) and smallest LM in this table (3.75M params); P6 BPB 1.9255; P6 source roundtrip 100%.",
    ))
    # P7 RTF
    g = P7D["groups"][("cpython_stdlib", "RTF_0_3_0_EXACT")]
    r = P7D["rtf_int"][(P7D["rtf_int"]["dataset"] == "cpython_stdlib") & (P7D["rtf_int"]["variant"] == "RTF_0_3_0_exact_ws")].iloc[0]
    rb = P8D["bench"][(P8D["bench"]["dataset"] == "cpython_stdlib") & (P8D["bench"]["arm"] == "RTF_0_3_0_exact")].iloc[0]
    rows.append(dict(
        chart_id="Fig10", arm_id="RTF_0_3_0_EXACT", architecture="RTF", version_label="RTF 0.3.0 exact",
        phase="P7", governance_status="P7 improved candidate (baseline path preserved)",
        tokens_per_byte_cpython=float(r["tokens_per_utf8_byte"]), lossless_pct=float(P8D["recon"][(P8D["recon"]["dataset"]=="cpython_stdlib") & (P8D["recon"]["arm"]=="RTF_0_3_0_exact")].iloc[0]["exact_byte_pct"]),
        encode_p8_controlled_mb_s=float(rb["enc_mean_mb_s"]), encode_p8_note="P8 re-benchmark of P7 version (repeat=5)",
        encode_p6_ref_mb_s=None, encode_p6_ref_note="not in P6 lossless panel",
        decode_p8_controlled_mb_s=float(rb["dec_mean_mb_s"]), decode_p8_note="P8 re-benchmark raw_byte_decode (repeat=5)",
        decode_p6_ref_mb_s=None, decode_p6_ref_note="not in P6 lossless panel",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note="P7 peak VRAM not recorded in run JSON",
        source_refs="P7 baseline-vs-improved CSV, phase7_lm_runs, P8 benchmark/reconstruction",
        notes="P7 exact lossless; lossy 0.2.1 excluded from lossless comparison; BPB 2.7592. AUDIT FINDING: the P7 RTF LM run fit RTFTokenizerV3(split_subwords=False) (vocab 11,996 GSM8K / 29,629 CPython), distinct from the intrinsic/P8 RTF_0_3_0_exact_ws fit (split_subwords=True; vocab 12,002 / 21,706); P7 LM CPython scored tokens 1,547,892 vs P8 benchmark encoding 1,466,002. Token-stream/vocab mismatch; no rescoring performed.",
    ))
    # P8 RTF
    g = P8D["groups"][("cpython_stdlib", "RTF_0_4_0_EXACT")]
    rb = P8D["bench"][(P8D["bench"]["dataset"] == "cpython_stdlib") & (P8D["bench"]["arm"] == "RTF_0_4_0_exact")].iloc[0]
    rows.append(dict(
        chart_id="Fig10", arm_id="RTF_0_4_0_EXACT", architecture="RTF", version_label="RTF 0.4.0 exact",
        phase="P8", governance_status="P8 validated engineering candidate; canonical RTF 0.2.1 preserved untouched",
        tokens_per_byte_cpython=float(rb["tokens_per_byte"]), lossless_pct=float(P8D["recon"][(P8D["recon"]["dataset"]=="cpython_stdlib") & (P8D["recon"]["arm"]=="RTF_0_4_0_exact")].iloc[0]["exact_byte_pct"]),
        encode_p8_controlled_mb_s=float(rb["enc_mean_mb_s"]), encode_p8_note="P8 controlled (idle host, repeat=5)",
        encode_p6_ref_mb_s=None, encode_p6_ref_note="P6 lossless RTF not available (P6 RTF_FLAT lossy)",
        decode_p8_controlled_mb_s=float(rb["dec_mean_mb_s"]), decode_p8_note="P8 controlled raw_byte_decode (repeat=5)",
        decode_p6_ref_mb_s=None, decode_p6_ref_note="P6 lossless RTF not available (P6 RTF_FLAT lossy)",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note=f"P8 peak VRAM ~{g['peak_mb']:.1f} MB",
        source_refs="P8 benchmark/reconstruction/OOV, phase8_lm_bounded_runs",
        notes="P8 current exact lossless candidate; fallback 4.73% Stdlib; BPB 2.0193; still above BPE tok/B and P6 BPE BPB.",
    ))
    # P7 NRTF
    g = P7D["groups"][("cpython_stdlib", "NRTF_0_2_0_EXACT")]
    r = P7D["nrtf_int"][(P7D["nrtf_int"]["dataset"] == "cpython_stdlib") & (P7D["nrtf_int"]["variant"] == "NRTF_0_2_0_exact_proto")].iloc[0]
    rb = P8D["bench"][(P8D["bench"]["dataset"] == "cpython_stdlib") & (P8D["bench"]["arm"] == "NRTF_0_2_0_proto")].iloc[0]
    rows.append(dict(
        chart_id="Fig10", arm_id="NRTF_0_2_0_EXACT", architecture="NRTF", version_label="NRTF 0.2.0* exact",
        phase="P7", governance_status="NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0; canonical rights NOT_VALIDATED (DEF-P7-01 label corrected in Phase 10 presentation)",
        tokens_per_byte_cpython=float(r["tokens_per_utf8_byte"]), lossless_pct=float(P8D["recon"][(P8D["recon"]["dataset"]=="cpython_stdlib") & (P8D["recon"]["arm"]=="NRTF_0_2_0_proto")].iloc[0]["exact_byte_pct"]),
        encode_p8_controlled_mb_s=float(rb["enc_mean_mb_s"]), encode_p8_note="P8 re-benchmark of P7 prototype (repeat=5)",
        encode_p6_ref_mb_s=None, encode_p6_ref_note="P6 NRTF_CLEANROOM was lossy (excluded)",
        decode_p8_controlled_mb_s=float(rb["dec_mean_mb_s"]), decode_p8_note="P8 re-benchmark raw_byte_decode (repeat=5)",
        decode_p6_ref_mb_s=None, decode_p6_ref_note="P6 NRTF_CLEANROOM was lossy (excluded)",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note="P7 peak VRAM not recorded in run JSON",
        source_refs="P7 baseline-vs-improved CSV, phase7_lm_runs, P8 benchmark/reconstruction",
        notes="Non-canonical exact prototype; fallback 29.98% Stdlib; BPB 1.9898; P7 raw JSON label mis-tag fixed by Phase 10 annotation only.",
    ))
    # P8 NRTF
    g = P8D["groups"][("cpython_stdlib", "NRTF_0_3_0_EXACT")]
    rb = P8D["bench"][(P8D["bench"]["dataset"] == "cpython_stdlib") & (P8D["bench"]["arm"] == "NRTF_0_3_0_proto")].iloc[0]
    rows.append(dict(
        chart_id="Fig10", arm_id="NRTF_0_3_0_EXACT", architecture="NRTF", version_label="NRTF 0.3.0* exact",
        phase="P8", governance_status="NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0; canonical rights NOT_VALIDATED (G14 PARTIAL)",
        tokens_per_byte_cpython=float(rb["tokens_per_byte"]), lossless_pct=float(P8D["recon"][(P8D["recon"]["dataset"]=="cpython_stdlib") & (P8D["recon"]["arm"]=="NRTF_0_3_0_proto")].iloc[0]["exact_byte_pct"]),
        encode_p8_controlled_mb_s=float(rb["enc_mean_mb_s"]), encode_p8_note="P8 controlled (idle host, repeat=5)",
        encode_p6_ref_mb_s=None, encode_p6_ref_note="P6 NRTF_CLEANROOM was lossy (excluded)",
        decode_p8_controlled_mb_s=float(rb["dec_mean_mb_s"]), decode_p8_note="P8 controlled raw_byte_decode (repeat=5)",
        decode_p6_ref_mb_s=None, decode_p6_ref_note="P6 NRTF_CLEANROOM was lossy (excluded)",
        bpb_cpython_mean=g["test_bpb"], bpb_cpython_sd=g["test_bpb_sd"],
        value_known_acc_cpython_test_pct=g["value_known_acc"] * 100.0,
        value_known_acc_sd_pct=g["value_known_acc_sd"] * 100.0,
        lm_params_total=g["params"], lm_epochs_cpython=g["epochs"], lm_train_seconds_cpython=g["train_seconds"],
        peak_vram_mb_note=f"P8 peak VRAM ~{g['peak_mb']:.1f} MB",
        source_refs="P8 benchmark/reconstruction/OOV, phase8_lm_bounded_runs",
        notes="Fastest lossless P8 Stdlib encode/decode; records the lowest observed CPython BPB (1.8010) under unmatched conditions (different params/epochs/n), not a controlled tokenizer win; NON_CANONICAL, fallback 17.09% Stdlib, value-known acc 41.13%.",
    ))
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "Fig10_Tokenizer_Tradeoff_Dashboard.csv", index=False)
    return df


def build_all_source_data():
    builders = [build_fig01, build_fig02, build_fig03, build_fig04, build_fig05, build_fig06, build_fig07, build_fig08, build_fig09, build_fig10]
    for b in builders:
        df = b()
        print(f"BUILT {b.__name__}: {len(df)} rows")
