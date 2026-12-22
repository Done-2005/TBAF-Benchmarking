"""Independent validation of Phase 10 Source_Data, charts, and plotted values.

This script reads ORIGINAL Phase 6/7/8 evidence directly (it does not import the
Phase 10 generator) and checks every Source_Data CSV value against the original
evidence, then checks PLOT_LOG against the CSVs, PNG/SVG existence + DPI
metadata, labels, units, provenance, missing-value handling, and required text.
"""
from __future__ import annotations

import html
import json
import math
import re
import statistics
import struct
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

WS = Path(r"<workspace>")
OUT = WS / "RTF_Comparison_Charts_and_Research_Validation" / "PHASE10_COMPREHENSIVE_COMPARISON"
SRC = OUT / "Source_Data"
PNG = OUT / "PNG_300DPI"
SVG = OUT / "SVG"
VAL = OUT / "Validation"
VAL.mkdir(parents=True, exist_ok=True)

P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P6R = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"

DS = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
DS_LABEL = {"gsm8k_main": "GSM8K (main)", "cpython_stdlib": "CPython Stdlib", "mbpp_sanitized": "MBPP (sanitized)"}
P8_ARM_MAP = {
    "RTF_0_3_0_EXACT": "RTF_0_3_0_exact",
    "RTF_0_4_0_EXACT": "RTF_0_4_0_exact",
    "NRTF_0_2_0_EXACT": "NRTF_0_2_0_proto",
    "NRTF_0_3_0_EXACT": "NRTF_0_3_0_proto",
}
FIG05_MAP = {
    "RTF_0_2_1_ORIG": "RTF_0_2_1_orig",
    "RTF_0_3_0_EXACT": "RTF_0_3_0_exact",
    "RTF_0_4_0_EXACT": "RTF_0_4_0_exact",
    "RTF_0_4_0_STRUCT_BF": "RTF_0_4_0_struct_bf",
    "NRTF_0_1_0_PROTO": "NRTF_0_1_0_proto",
    "NRTF_0_2_0_EXACT": "NRTF_0_2_0_proto",
    "NRTF_0_3_0_EXACT": "NRTF_0_3_0_proto",
}
CHART_FILES = {
    "Fig01": "Fig01_Master_Tokens_Per_Byte.csv",
    "Fig02": "Fig02_Master_BPB_Comparison.csv",
    "Fig03": "Fig03_Encode_Throughput_Comparison.csv",
    "Fig04": "Fig04_Decode_Throughput_Comparison.csv",
    "Fig05": "Fig05_Losslessness_OOV_Comparison.csv",
    "Fig06": "Fig06_Phase6_Matched_Budget_Comparison.csv",
    "Fig07": "Fig07_Phase7_to_Phase8_Improvements.csv",
    "Fig08": "Fig08_LM_BPB_and_Parameter_Budget.csv",
    "Fig09": "Fig09_Structural_Tag_Inflation.csv",
    "Fig10": "Fig10_Tokenizer_Tradeoff_Dashboard.csv",
}
CHART_STEMS = {
    "Fig01": "Fig01_Master_Tokens_Per_Byte",
    "Fig02": "Fig02_Master_BPB_Comparison",
    "Fig03": "Fig03_Encode_Throughput_Comparison",
    "Fig04": "Fig04_Decode_Throughput_Comparison",
    "Fig05": "Fig05_Losslessness_And_OOV_Comparison",
    "Fig06": "Fig06_Phase6_Matched_Budget_Comparison",
    "Fig07": "Fig07_Phase7_To_Phase8_Improvements",
    "Fig08": "Fig08_LM_BPB_And_Parameter_Budget",
    "Fig09": "Fig09_Structural_Tag_Inflation",
    "Fig10": "Fig10_Tokenizer_Tradeoff_Dashboard",
}
EXPECTED_LOG_COUNTS = {
    "Fig01": 18, "Fig02": 20, "Fig03": 27, "Fig04": 33, "Fig05": 105,
    "Fig06": 10, "Fig07": 60, "Fig08": 33, "Fig09": 22, "Fig10": 48,
}

all_checks = []
evidence_records = []
chart_ids = [f"Fig{i:02d}" for i in range(1, 11)]


def add_check(chart, category, name, passed, detail=""):
    all_checks.append(dict(chart_id=chart, category=category, name=name, passed=bool(passed), detail=str(detail)))
    return bool(passed)


def add_evidence(chart, item, csv_value, evidence_value, tol=1e-6, category="value_vs_evidence"):
    try:
        cv = float(csv_value)
    except (TypeError, ValueError):
        cv = float("nan")
    try:
        ev = float(evidence_value)
    except (TypeError, ValueError):
        ev = float("nan")
    if math.isnan(cv) and math.isnan(ev):
        ok = True
        diff = 0.0
    elif math.isnan(cv) or math.isnan(ev):
        ok = False
        diff = float("nan")
    else:
        diff = abs(cv - ev)
        ok = diff <= tol * max(1.0, abs(ev))
    evidence_records.append(dict(
        chart_id=chart, category=category, item=item,
        csv_value=cv, evidence_value=ev, abs_diff=diff, tolerance=tol, passed=ok,
    ))
    add_check(chart, category, item, ok, f"csv={cv!r} evidence={ev!r} diff={diff!r}")
    return ok


def mean_sd(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return (float("nan"), float("nan"))
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Independent evidence loaders
# ---------------------------------------------------------------------------
def load_evidence():
    ev = {}
    # --- P6 original 50-run re-evaluation ---
    p6_runs = read_json(P6R / "results" / "remediated_50run_eval.json")["runs"]
    p6 = {}
    for ds in DS:
        for arm in ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]:
            rs = [r for r in p6_runs if r["dataset"] == ds and r["arm"] == arm]
            if not rs:
                continue
            vk_m, vk_s = mean_sd([r["test"].get("value_known_acc") for r in rs])
            bpb_m, bpb_s = mean_sd([r.get("test_bpb") for r in rs])
            ov_m, ov_s = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
            st_m, st_s = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
            ss_m, ss_s = mean_sd([r["test"].get("structural_share") for r in rs])
            vs_m, vs_s = mean_sd([r["test"].get("value_known_share") for r in rs])
            ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
            p6[(ds, arm)] = dict(
                n=len(rs), bpb_mean=bpb_m, bpb_sd=bpb_s, vk_mean=vk_m, vk_sd=vk_s,
                overall_mean=ov_m, structural_mean=st_m, structural_share=ss_m,
                value_known_share=vs_m, params=rs[0]["params"]["total_trainable_params"],
                epochs_mean=ep_m, epochs_sd=ep_s,
                peak_mb=statistics.mean([r["peak_alloc_bytes"] / (1024 * 1024) for r in rs]),
                train_seconds=statistics.mean([r["train_seconds"] for r in rs]),
            )
    ev["p6"] = p6
    stats = read_json(P6R / "PHASE6_REMEDIATION_RESULTS.json")
    groups = {}
    for g in stats["statistical_summary"]["new_remediation_gpu_groups"]:
        groups[(g.get("track"), g["dataset"], g["arm"], g.get("max_steps"))] = g
    ev["p6_groups"] = groups
    ev["p6_fig1"] = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig1_Tokenizer_Compression_and_Vocab.csv")
    ev["p6_fig2"] = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig2_OOV_and_Roundtrip_Contracts.csv")
    ev["p6_cpu"] = pd.read_csv(P6R / "results" / "remediated_cpu_scaling.csv")

    # --- P7 LM + intrinsic ---
    p7_runs = read_json(P7 / "results" / "phase7_lm_runs.json")["runs"]
    p7 = {}
    for arm in ["RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"]:
        for ds in ["gsm8k_main", "cpython_stdlib"]:
            rs = [r for r in p7_runs if r["arm"] == arm and r["dataset"] == ds]
            bpb_m, bpb_s = mean_sd([r["test_bpb"] for r in rs])
            vk_m, vk_s = mean_sd([r["test"].get("value_known_acc") for r in rs])
            ov_m, ov_s = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
            ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
            p7[(ds, arm)] = dict(
                n=len(rs), bpb_mean=bpb_m, bpb_sd=bpb_s, vk_mean=vk_m, vk_sd=vk_s,
                overall_mean=ov_m, params=rs[0]["params"]["total_params"],
                epochs_mean=ep_m, epochs_sd=ep_s,
                train_seconds=statistics.mean([r["train_seconds"] for r in rs]),
            )
    ev["p7"] = p7
    ev["p7_runs"] = p7_runs
    ev["p7_rtf_int"] = pd.read_csv(P7 / "PHASE7_RTF_BASELINE_VS_IMPROVED.csv")
    ev["p7_nrtf_int"] = pd.read_csv(P7 / "PHASE7_NRTF_BASELINE_VS_IMPROVED.csv")

    # --- P8 benchmark/recon/oov/LM ---
    bench = pd.read_csv(P8 / "PHASE8_BENCHMARK_RESULTS.csv")
    recon = pd.read_csv(P8 / "PHASE8_RECONSTRUCTION_RESULTS.csv")
    oov = pd.read_csv(P8 / "PHASE8_OOV_RESULTS.csv")
    ev["p8_bench"] = bench
    ev["p8_recon"] = recon
    ev["p8_oov"] = oov
    ev["p8_bench_map"] = {(r["dataset"], r["arm"]): r for _, r in bench.iterrows()}
    ev["p8_recon_map"] = {(r["dataset"], r["arm"]): r for _, r in recon.iterrows()}
    ev["p8_oov_map"] = {(r["dataset"], r["arm"]): r for _, r in oov.iterrows()}
    p8_runs = read_json(P8 / "results" / "phase8_lm_bounded_runs.json")["runs"]
    p8 = {}
    for arm in ["RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"]:
        rs = [r for r in p8_runs if r["arm"] == arm]
        bpb_m, bpb_s = mean_sd([r["test_bpb"] for r in rs])
        vk_m, vk_s = mean_sd([r["test"].get("value_known_acc") for r in rs])
        ov_m, ov_s = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
        ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
        p8[(rs[0]["dataset"], arm)] = dict(
            n=len(rs), bpb_mean=bpb_m, bpb_sd=bpb_s, vk_mean=vk_m, vk_sd=vk_s,
            overall_mean=ov_m, params=rs[0]["params"]["total_params"],
            epochs_mean=ep_m, epochs_sd=ep_s,
            train_seconds=statistics.mean([r["train_seconds"] for r in rs]),
            peak_mb=statistics.mean([r["peak_alloc_mb"] for r in rs]),
            canonical_status=rs[0].get("canonical_status"),
        )
    ev["p8"] = p8
    ev["p8_runs"] = p8_runs
    return ev


E = load_evidence()


def p7_int(df, ds, variant, col):
    row = df[(df["dataset"] == ds) & (df["variant"] == variant)].iloc[0]
    return float(row[col])


def p6_group(track, ds, arm, steps):
    return E["p6_groups"][(track, ds, arm, steps)]


def p8_recon_val(ds, arm, col):
    return float(E["p8_recon_map"][(ds, FIG05_MAP[arm] if arm in FIG05_MAP else arm)][col])


# ---------------------------------------------------------------------------
# Read Phase 10 CSV + SVG/PNG
# ---------------------------------------------------------------------------
def flatten_svg(path: Path):
    t = path.read_text(encoding="utf-8")
    flat = re.sub(r"<[^>]+>", " ", t)
    flat = html.unescape(flat)
    return re.sub(r"\s+", " ", flat)


def png_info(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    width = height = None
    dpi = None
    while pos < len(data):
        (ln,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", chunk[:8])
        elif ctype == b"pHYs":
            xppm, yppm, unit = struct.unpack(">IIB", chunk)
            if unit == 1:
                dpi = (xppm * 0.0254, yppm * 0.0254)
        pos += 12 + ln
    return dict(width=width, height=height, dpi_x=dpi[0] if dpi else None, dpi_y=dpi[1] if dpi else None)


dfs, svg_text, png_meta = {}, {}, {}
for cid, fname in CHART_FILES.items():
    dfs[cid] = pd.read_csv(SRC / fname)
    svg_path = SVG / (CHART_STEMS[cid] + ".svg")
    png_path = PNG / (CHART_STEMS[cid] + ".png")
    svg_text[cid] = flatten_svg(svg_path) if svg_path.exists() else ""
    png_meta[cid] = png_info(png_path) if png_path.exists() else dict(width=None, height=None, dpi_x=None, dpi_y=None)


# ---------------------------------------------------------------------------
# 1. Source CSV vs original evidence
# ---------------------------------------------------------------------------
# Fig01
df = dfs["Fig01"]
add_check("Fig01", "source_csv", "row_count_18", len(df) == 18, len(df))
keys = set(zip(df["dataset"], df["arm_id"]))
exp_keys = {(ds, arm) for ds in DS for arm in [
    "BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"]}
add_check("Fig01", "source_csv", "expected_dataset_arm_keys", keys == exp_keys, sorted(keys - exp_keys))
for _, r in df.iterrows():
    ds, arm = r["dataset"], r["arm_id"]
    if arm in ("BYTE_260", "BPE_2K"):
        f1 = E["p6_fig1"]
        row = f1[(f1["dataset"] == ds) & (f1["arm"] == arm)].iloc[0]
        exp_tpb, exp_vocab = float(row["tokens_per_utf8_byte"]), int(row["vocab_size"])
    elif arm == "RTF_0_3_0_EXACT":
        exp_tpb = p7_int(E["p7_rtf_int"], ds, "RTF_0_3_0_exact_ws", "tokens_per_utf8_byte")
        exp_vocab = int(E["p7_rtf_int"][(E["p7_rtf_int"]["dataset"] == ds) & (E["p7_rtf_int"]["variant"] == "RTF_0_3_0_exact_ws")].iloc[0]["vocab_size"])
    elif arm == "NRTF_0_2_0_EXACT":
        exp_tpb = p7_int(E["p7_nrtf_int"], ds, "NRTF_0_2_0_exact_proto", "tokens_per_utf8_byte")
        exp_vocab = int(E["p7_nrtf_int"][(E["p7_nrtf_int"]["dataset"] == ds) & (E["p7_nrtf_int"]["variant"] == "NRTF_0_2_0_exact_proto")].iloc[0]["vocab_size"])
    elif arm == "RTF_0_4_0_EXACT":
        b = E["p8_bench_map"][(ds, "RTF_0_4_0_exact")]
        exp_tpb, exp_vocab = float(b["tokens_per_byte"]), int(b["vocab_size"])
    else:
        b = E["p8_bench_map"][(ds, "NRTF_0_3_0_proto")]
        exp_tpb, exp_vocab = float(b["tokens_per_byte"]), int(b["vocab_size"])
    add_evidence("Fig01", f"{ds}|{arm}|tokens_per_byte", r["tokens_per_byte"], exp_tpb)
    add_evidence("Fig01", f"{ds}|{arm}|vocab_size", r["vocab_size"], exp_vocab)

# Fig02
df = dfs["Fig02"]
add_check("Fig02", "source_csv", "row_count_18", len(df) == 18, len(df))
measured = df[df["bpb_status"] != "NOT_MEASURED"]
not_measured = df[df["bpb_status"] == "NOT_MEASURED"]
add_check("Fig02", "missing_values", "measured_count_10", len(measured) == 10, len(measured))
add_check("Fig02", "missing_values", "not_measured_count_8", len(not_measured) == 8, len(not_measured))
exp_nm = {
    ("gsm8k_main", "RTF_0_4_0_EXACT"), ("gsm8k_main", "NRTF_0_3_0_EXACT"),
} | {(ds, arm) for ds in ["mbpp_sanitized"] for arm in
     ["BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"]}
add_check("Fig02", "missing_values", "not_measured_cells_expected",
          set(zip(not_measured["dataset"], not_measured["arm_id"])) == exp_nm,
          sorted(zip(not_measured["dataset"], not_measured["arm_id"])))
for _, r in not_measured.iterrows():
    ok = all(pd.isna(r[c]) for c in ["bpb_mean", "bpb_sd", "total_params", "train_corpus_epochs",
                                     "value_known_acc_test_pct", "value_known_acc_sd_pct", "n_seeds"])
    add_check("Fig02", "missing_values", f"no_imputation|{r['dataset']}|{r['arm_id']}", ok, "")
for _, r in measured.iterrows():
    ds, arm = r["dataset"], r["arm_id"]
    if r["phase"] == "P6":
        g = E["p6"][(ds, arm)]
        exp = dict(n=g["n"], bpb_mean=g["bpb_mean"], bpb_sd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100)
    elif r["phase"] == "P7":
        g = E["p7"][(ds, arm)]
        exp = dict(n=g["n"], bpb_mean=g["bpb_mean"], bpb_sd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100)
    else:
        g = E["p8"][(ds, arm)]
        exp = dict(n=g["n"], bpb_mean=g["bpb_mean"], bpb_sd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100)
    tag = f"{ds}|{arm}"
    for col, evk in [("n_seeds", "n"), ("bpb_mean", "bpb_mean"), ("bpb_sd", "bpb_sd"),
                     ("total_params", "params"), ("train_corpus_epochs", "epochs"),
                     ("value_known_acc_test_pct", "vk"), ("value_known_acc_sd_pct", "vksd")]:
        add_evidence("Fig02", f"{tag}|{col}", r[col], exp[evk])
add_check("Fig02", "phase_provenance", "P6_rows_hatched_reference",
          set(measured[measured["phase"] == "P6"]["provenance_type"]) == {"P6_reference_hatched"}, "")
add_check("Fig02", "phase_provenance", "P7_P8_rows_solid_measured",
          set(measured[measured["phase"] != "P6"]["provenance_type"]) == {"P7_P8_measured_solid"}, "")

# Fig03
df = dfs["Fig03"]
add_check("Fig03", "source_csv", "row_count_15", len(df) == 15, len(df))
for _, r in df.iterrows():
    ds, arm, panel = r["dataset"], r["arm_id"], r["panel"]
    if panel == "A_P8_controlled_lossless":
        b = E["p8_bench_map"][(ds, P8_ARM_MAP[arm])]
        add_evidence("Fig03", f"A|{ds}|{arm}|enc_mean", r["value"], b["enc_mean_mb_s"])
        add_evidence("Fig03", f"A|{ds}|{arm}|enc_sd", r["sd_value"], b["enc_sd_mb_s"])
        exp_phase = "P8 measurement (P7 version)" if arm.startswith(("RTF_0_3", "NRTF_0_2")) else "P8 measurement (P8 version)"
        add_check("Fig03", "phase_provenance", f"A|{ds}|{arm}|phase", r["phase"] == exp_phase, f"{r['phase']} vs {exp_phase}")
    elif panel == "B_P6_lossless_reference":
        cpu_arm = {"BYTE_260": ("BYTE_260", "single_loop"), "BPE_2K": ("BPE_2K", "single_loop"),
                   "BPE_2K_BATCH": ("BPE_2K_BATCH", "rust_batch")}[arm]
        c = E["p6_cpu"]
        row = c[(c["dataset"] == ds) & (c["batch_size_docs"] == 500) & (c["arm"] == cpu_arm[0]) & (c["mode"] == cpu_arm[1])].iloc[0]
        add_evidence("Fig03", f"B|{ds}|{arm}|enc", r["value"], row["encode_mb_s"])
        add_check("Fig03", "missing_values", f"B|{arm}|sd_nan", pd.isna(r["sd_value"]), r["sd_value"])
    else:
        add_check("Fig03", "source_csv", f"unexpected_panel|{panel}", False, "")

# Fig04
df = dfs["Fig04"]
add_check("Fig04", "source_csv", "row_count_21", len(df) == 21, len(df))
for _, r in df.iterrows():
    ds, arm, panel = r["dataset"], r["arm_id"], r["panel"]
    if panel == "A_P8_controlled_lossless":
        b = E["p8_bench_map"][(ds, P8_ARM_MAP[arm])]
        add_evidence("Fig04", f"A|{ds}|{arm}|dec_mean", r["value"], b["dec_mean_mb_s"])
        add_evidence("Fig04", f"A|{ds}|{arm}|dec_sd", r["sd_value"], b["dec_sd_mb_s"])
        add_check("Fig04", "version_labels", f"A|{arm}|raw_byte_decode", r["decode_mode"] == "raw_byte_decode" and "lossless exact" in r["lossless_status"], "")
    elif panel == "B_P6_lossless_reference":
        cpu_arm = {"BYTE_260": ("BYTE_260", "single_loop"), "BPE_2K": ("BPE_2K", "single_loop"),
                   "BPE_2K_BATCH": ("BPE_2K_BATCH", "rust_batch")}[arm]
        c = E["p6_cpu"]
        row = c[(c["dataset"] == ds) & (c["batch_size_docs"] == 500) & (c["arm"] == cpu_arm[0]) & (c["mode"] == cpu_arm[1])].iloc[0]
        add_evidence("Fig04", f"B|{ds}|{arm}|dec", r["value"], row["decode_mb_s"])
        add_check("Fig04", "missing_values", f"B|{arm}|sd_nan", pd.isna(r["sd_value"]), r["sd_value"])
    elif panel == "C_P8_historical_lossy_legacy":
        p8arm = "RTF_0_2_1_orig" if arm == "RTF_0_2_1_ORIG" else "NRTF_0_1_0_proto"
        b = E["p8_bench_map"][(ds, p8arm)]
        add_evidence("Fig04", f"C|{ds}|{arm}|dec_mean", r["value"], b["dec_mean_mb_s"])
        add_evidence("Fig04", f"C|{ds}|{arm}|dec_sd", r["sd_value"], b["dec_sd_mb_s"])
        add_check("Fig04", "version_labels", f"C|{arm}|lossy_label",
                  "lossy" in r["lossless_status"].lower() and str(r["decode_mode"]) == str(b["decode_bench_mode"]) and "legacy" in str(r["decode_mode"]),
                  r["decode_mode"])
    else:
        add_check("Fig04", "source_csv", f"unexpected_panel|{panel}", False, "")

# Fig05
df = dfs["Fig05"]
add_check("Fig05", "source_csv", "row_count_21", len(df) == 21, len(df))
add_check("Fig05", "source_csv", "arms_expected", set(df["arm_id"]) == set(FIG05_MAP), sorted(set(df["arm_id"])))
for _, r in df.iterrows():
    ds, arm, p8arm = r["dataset"], r["arm_id"], r["p8_arm"]
    add_check("Fig05", "version_labels", f"{ds}|{arm}|arm_mapping", p8arm == FIG05_MAP[arm], f"{p8arm} vs {FIG05_MAP[arm]}")
    rec = E["p8_recon_map"][(ds, p8arm)]
    oov = E["p8_oov_map"][(ds, p8arm)]
    tag = f"{ds}|{arm}"
    for col in ["docs_tested", "exact_byte_sha256_hits", "exact_byte_pct"]:
        add_evidence("Fig05", f"{tag}|{col}", r[col], rec[col])
    for col in ["oov_unk_count", "oov_pct", "fallback_token_count", "fallback_pct"]:
        add_evidence("Fig05", f"{tag}|{col}", r[col], oov[col])
for ds in DS:
    sub = df[df["dataset"] == ds]
    exp_docs = int(E["p8_recon_map"][(ds, "RTF_0_4_0_exact")]["docs_tested"])
    add_check("Fig05", "value_vs_evidence", f"{ds}|docs_tested_constant", (sub["docs_tested"] == exp_docs).all(), exp_docs)
ev_docs = {ds: int(df[df["dataset"] == ds]["docs_tested"].iloc[0]) for ds in DS}
add_evidence("Fig05", "derived|total_docs_3datasets", sum(ev_docs.values()), 1755)
exact_rows = df[df["arm_id"].isin(["RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"])]
add_check("Fig05", "derived_consistency", "exact_arms_100pct_0oov",
          (exact_rows["exact_byte_pct"] == 100.0).all() and (exact_rows["oov_pct"] == 0.0).all(), len(exact_rows))
add_check("Fig05", "missing_values", "no_nan_numeric", not df[["docs_tested", "exact_byte_sha256_hits", "exact_byte_pct", "oov_unk_count", "oov_pct", "fallback_token_count", "fallback_pct"]].isna().any().any(), "")

# Fig06
df = dfs["Fig06"]
add_check("Fig06", "source_csv", "row_count_4", len(df) == 4, len(df))
add_check("Fig06", "source_csv", "panels_expected",
          set(zip(df["panel"], df["arm_id"])) == {
              ("matched_600_step_primary", "BPE_2K_CAP_7M"), ("matched_600_step_primary", "RTF_FLAT"),
              ("equal_epoch_context_annotation", "BPE_2K_CAP_7M"), ("equal_epoch_context_annotation", "RTF_FLAT")},
          sorted(zip(df["panel"], df["arm_id"])))
for _, r in df.iterrows():
    tag = f"{r['panel']}|{r['arm_id']}"
    if r["panel"] == "matched_600_step_primary" and r["arm_id"] == "BPE_2K_CAP_7M":
        g = p6_group("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)
        add_evidence("Fig06", f"{tag}|vk", r["value_known_acc_pct"], g["value_known_acc"]["mean"] * 100)
        add_evidence("Fig06", f"{tag}|vksd", r["value_known_acc_sd_pct"], g["value_known_acc"]["sd"] * 100)
        add_evidence("Fig06", f"{tag}|params", r["total_params"], g["params"]["total_params"])
        add_evidence("Fig06", f"{tag}|epochs", r["train_corpus_epochs"], g["train_corpus_epochs_mean"])
        add_evidence("Fig06", f"{tag}|bpb", r["bpb_mean"], g["test_bpb"]["mean"])
        add_evidence("Fig06", f"{tag}|bpbsd", r["bpb_sd"], g["test_bpb"]["sd"])
        add_evidence("Fig06", f"{tag}|n", r["n_seeds"], g["overall_top1_acc"]["n"])
        add_check("Fig06", "version_labels", f"{tag}|steps_600", int(r["steps"]) == 600, r["steps"])
    elif r["panel"] == "matched_600_step_primary" and r["arm_id"] == "RTF_FLAT":
        g = E["p6"][("gsm8k_main", "RTF_FLAT")]
        add_evidence("Fig06", f"{tag}|vk", r["value_known_acc_pct"], g["vk_mean"] * 100)
        add_evidence("Fig06", f"{tag}|vksd", r["value_known_acc_sd_pct"], g["vk_sd"] * 100)
        add_evidence("Fig06", f"{tag}|params", r["total_params"], g["params"])
        add_evidence("Fig06", f"{tag}|epochs", r["train_corpus_epochs"], g["epochs_mean"])
        add_evidence("Fig06", f"{tag}|n", r["n_seeds"], g["n"])
        add_check("Fig06", "version_labels", f"{tag}|steps_600", int(r["steps"]) == 600, r["steps"])
        add_check("Fig06", "missing_values", f"{tag}|bpb_nan_nc",
                  pd.isna(r["bpb_mean"]) and pd.isna(r["bpb_sd"]) and "NOT COMPARABLE" in str(r["bpb_status"]), r["bpb_status"])
    elif r["panel"] == "equal_epoch_context_annotation" and r["arm_id"] == "BPE_2K_CAP_7M":
        g = p6_group("E3", "gsm8k_main", "BPE_2K_CAP_7M", 484)
        add_evidence("Fig06", f"{tag}|vk", r["value_known_acc_pct"], g["value_known_acc"]["mean"] * 100)
        add_evidence("Fig06", f"{tag}|vksd", r["value_known_acc_sd_pct"], g["value_known_acc"]["sd"] * 100)
        add_evidence("Fig06", f"{tag}|params", r["total_params"], g["params"]["total_params"])
        add_evidence("Fig06", f"{tag}|epochs", r["train_corpus_epochs"], g["train_corpus_epochs_mean"])
        add_evidence("Fig06", f"{tag}|bpb", r["bpb_mean"], g["test_bpb"]["mean"])
        add_evidence("Fig06", f"{tag}|n", r["n_seeds"], g["overall_top1_acc"]["n"])
        add_check("Fig06", "version_labels", f"{tag}|steps_484", int(r["steps"]) == 484, r["steps"])
    else:
        g = p6_group("E2", "gsm8k_main", "RTF_FLAT", 701)
        add_evidence("Fig06", f"{tag}|vk", r["value_known_acc_pct"], g["value_known_acc"]["mean"] * 100)
        add_evidence("Fig06", f"{tag}|vksd", r["value_known_acc_sd_pct"], g["value_known_acc"]["sd"] * 100)
        add_evidence("Fig06", f"{tag}|params", r["total_params"], g["params"]["total_params"])
        add_evidence("Fig06", f"{tag}|epochs", r["train_corpus_epochs"], g["train_corpus_epochs_mean"])
        add_evidence("Fig06", f"{tag}|n", r["n_seeds"], g["overall_top1_acc"]["n"])
        add_check("Fig06", "version_labels", f"{tag}|steps_701", int(r["steps"]) == 701, r["steps"])
        add_check("Fig06", "missing_values", f"{tag}|bpb_nan_nc",
                  pd.isna(r["bpb_mean"]) and pd.isna(r["bpb_sd"]) and "NOT COMPARABLE" in str(r["bpb_status"]), r["bpb_status"])
# explicit guard against substituting E2 RTF_FLAT into primary 600-step contrast
prim_rtf = df[(df["panel"] == "matched_600_step_primary") & (df["arm_id"] == "RTF_FLAT")].iloc[0]
e2_rtf = df[(df["panel"] == "equal_epoch_context_annotation") & (df["arm_id"] == "RTF_FLAT")].iloc[0]
add_check("Fig06", "derived_consistency", "primary_600step_RTF_not_E2_701step",
          int(prim_rtf["steps"]) == 600 and int(prim_rtf["n_seeds"]) == 5 and int(e2_rtf["steps"]) == 701
          and abs(float(prim_rtf["value_known_acc_pct"]) - float(e2_rtf["value_known_acc_pct"])) > 0.5,
          f"primary={prim_rtf['value_known_acc_pct']:.4f} n={prim_rtf['n_seeds']}, E2={e2_rtf['value_known_acc_pct']:.4f} n={e2_rtf['n_seeds']}")

# Fig07
df = dfs["Fig07"]
add_check("Fig07", "source_csv", "row_count_30", len(df) == 30, len(df))
METRIC_EXP = {
    "RTF": ("RTF_0_3_0_exact", "RTF_0_4_0_exact", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT"),
    "NRTF": ("NRTF_0_2_0_proto", "NRTF_0_3_0_proto", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"),
}
for _, r in df.iterrows():
    arch, ds, metric = r["architecture"], r["dataset"], r["metric"]
    p8old, p8new, oldid, newid = METRIC_EXP[arch]
    tag = f"{arch}|{ds}|{metric}"
    add_check("Fig07", "version_labels", f"{tag}|arm_ids", r["phase7_arm_id"] == oldid and r["phase8_arm_id"] == newid, f"{r['phase7_arm_id']}->{r['phase8_arm_id']}")
    if metric == "tokens_per_byte":
        bo = E["p8_bench_map"][(ds, p8old)]; bn = E["p8_bench_map"][(ds, p8new)]
        ev_old, ev_new, sdo, sdn = float(bo["tokens_per_byte"]), float(bn["tokens_per_byte"]), None, None
    elif metric == "encode_mb_s":
        bo = E["p8_bench_map"][(ds, p8old)]; bn = E["p8_bench_map"][(ds, p8new)]
        ev_old, ev_new = float(bo["enc_mean_mb_s"]), float(bn["enc_mean_mb_s"])
        sdo, sdn = float(bo["enc_sd_mb_s"]), float(bn["enc_sd_mb_s"])
    elif metric == "decode_mb_s":
        bo = E["p8_bench_map"][(ds, p8old)]; bn = E["p8_bench_map"][(ds, p8new)]
        ev_old, ev_new = float(bo["dec_mean_mb_s"]), float(bn["dec_mean_mb_s"])
        sdo, sdn = float(bo["dec_sd_mb_s"]), float(bn["dec_sd_mb_s"])
    elif metric == "exact_byte_pct":
        ro = E["p8_recon_map"][(ds, p8old)]; rn = E["p8_recon_map"][(ds, p8new)]
        ev_old, ev_new, sdo, sdn = float(ro["exact_byte_pct"]), float(rn["exact_byte_pct"]), None, None
    else:
        oo = E["p8_oov_map"][(ds, p8old)]; on = E["p8_oov_map"][(ds, p8new)]
        ev_old, ev_new, sdo, sdn = float(oo["oov_pct"]), float(on["oov_pct"]), None, None
    add_evidence("Fig07", f"{tag}|phase7_value", r["phase7_value"], ev_old)
    add_evidence("Fig07", f"{tag}|phase8_value", r["phase8_value"], ev_new)
    if sdo is not None:
        add_evidence("Fig07", f"{tag}|phase7_sd", r["phase7_sd"], sdo)
        add_evidence("Fig07", f"{tag}|phase8_sd", r["phase8_sd"], sdn)
    else:
        add_check("Fig07", "missing_values", f"{tag}|no_sd_expected", pd.isna(r["phase7_sd"]) and pd.isna(r["phase8_sd"]), "")
    # derived arithmetic
    d_ok = abs(float(r["delta_abs"]) - (ev_new - ev_old)) <= 1e-9 * max(1.0, abs(ev_old), abs(ev_new))
    add_evidence("Fig07", f"{tag}|delta_abs", r["delta_abs"], ev_new - ev_old, tol=1e-9, category="derived_consistency")
    if ev_old == 0:
        add_check("Fig07", "missing_values", f"{tag}|pct_change_nan_when_old_zero", pd.isna(r["pct_change"]), r["pct_change"])
    else:
        add_evidence("Fig07", f"{tag}|pct_change", r["pct_change"], (ev_new - ev_old) / ev_old * 100.0, tol=1e-9, category="derived_consistency")

# Fig08
df = dfs["Fig08"]
add_check("Fig08", "source_csv", "row_count_13", len(df) == 13, len(df))
meas = df[df["status"] == "MEASURED"]; nm = df[df["status"] == "NOT_MEASURED"]
add_check("Fig08", "missing_values", "measured_11_not_measured_2", len(meas) == 11 and len(nm) == 2, f"{len(meas)}/{len(nm)}")
add_check("Fig08", "missing_values", "not_measured_exact_cells",
          set(zip(nm["dataset"], nm["arm_id"])) == {("gsm8k_main", "RTF_0_4_0_EXACT"), ("gsm8k_main", "NRTF_0_3_0_EXACT")},
          sorted(zip(nm["dataset"], nm["arm_id"])))
for _, r in nm.iterrows():
    ok = all(pd.isna(r[c]) for c in ["test_bpb_mean", "test_bpb_sd", "total_params", "train_corpus_epochs",
                                     "value_known_acc_test_pct", "value_known_acc_sd_pct", "overall_top1_acc_pct"])
    add_check("Fig08", "missing_values", f"{r['dataset']}|{r['arm_id']}|no_imputation", ok, "")
for _, r in meas.iterrows():
    ds, arm = r["dataset"], r["arm_id"]
    if r["phase"] == "P6" and arm in ("BYTE_260", "BPE_2K"):
        g = E["p6"][(ds, arm)]
        exp = dict(n=g["n"], bpb=g["bpb_mean"], bpbsd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100, ov=g["overall_mean"] * 100)
    elif r["phase"] == "P6" and arm == "BPE_2K_CAP_7M":
        g = p6_group("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)
        exp = dict(n=g["overall_top1_acc"]["n"], bpb=g["test_bpb"]["mean"], bpbsd=g["test_bpb"]["sd"],
                   params=g["params"]["total_params"], epochs=g["train_corpus_epochs_mean"],
                   vk=g["value_known_acc"]["mean"] * 100, vksd=g["value_known_acc"]["sd"] * 100, ov=g["overall_top1_acc"]["mean"] * 100)
    elif r["phase"] == "P7":
        g = E["p7"][(ds, arm)]
        exp = dict(n=g["n"], bpb=g["bpb_mean"], bpbsd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100, ov=g["overall_mean"] * 100)
    elif r["phase"] == "P8":
        g = E["p8"][(ds, arm)]
        exp = dict(n=g["n"], bpb=g["bpb_mean"], bpbsd=g["bpb_sd"], params=g["params"],
                   epochs=g["epochs_mean"], vk=g["vk_mean"] * 100, vksd=g["vk_sd"] * 100, ov=g["overall_mean"] * 100)
    else:
        add_check("Fig08", "version_labels", f"unexpected_row|{ds}|{arm}|{r['phase']}", False, "")
        continue
    tag = f"{ds}|{arm}"
    for col, evk in [("n_seeds", "n"), ("test_bpb_mean", "bpb"), ("test_bpb_sd", "bpbsd"), ("total_params", "params"),
                     ("train_corpus_epochs", "epochs"), ("value_known_acc_test_pct", "vk"),
                     ("value_known_acc_sd_pct", "vksd"), ("overall_top1_acc_pct", "ov")]:
        add_evidence("Fig08", f"{tag}|{col}", r[col], exp[evk])

# Fig09
df = dfs["Fig09"]
add_check("Fig09", "source_csv", "row_count_22", len(df) == 22, len(df))
comp = df[df["panel"] == "position_composition"]
acc = df[df["panel"] == "accuracy"]
v2 = df[df["panel"] == "v2_annotation"]
add_check("Fig09", "source_csv", "panel_row_counts_6_10_6", len(comp) == 6 and len(acc) == 10 and len(v2) == 6, f"{len(comp)}/{len(acc)}/{len(v2)}")
for ds in ["gsm8k_main", "cpython_stdlib"]:
    g = E["p6"][(ds, "RTF_FLAT")]
    exp_comp = {"structural_T_R_share_pct": g["structural_share"] * 100,
                "value_known_share_pct": g["value_known_share"] * 100,
                "other_unk_eos_share_pct": 100.0 - (g["structural_share"] + g["value_known_share"]) * 100}
    subc = comp[comp["dataset"] == ds]
    for _, r in subc.iterrows():
        add_evidence("Fig09", f"comp|{ds}|{r['metric']}", r["value_pct"], exp_comp[r["metric"]])
    add_evidence("Fig09", f"derived|{ds}|composition_sum", float(subc["value_pct"].sum()), 100.0, tol=1e-9, category="derived_consistency")
    exp_acc = {
        ("RTF_FLAT", "overall_top1_acc_pct"): g["overall_mean"] * 100,
        ("RTF_FLAT", "structural_top1_acc_pct"): g["structural_mean"] * 100,
        ("RTF_FLAT", "value_known_acc_pct"): g["vk_mean"] * 100,
        ("BYTE_260", "value_known_acc_pct"): E["p6"][(ds, "BYTE_260")]["vk_mean"] * 100,
        ("BPE_2K", "value_known_acc_pct"): E["p6"][(ds, "BPE_2K")]["vk_mean"] * 100,
    }
    suba = acc[acc["dataset"] == ds]
    for _, r in suba.iterrows():
        add_evidence("Fig09", f"acc|{ds}|{r['arm']}|{r['metric']}", r["value_pct"], exp_acc[(r["arm"], r["metric"])])
    e1 = p6_group("E1", ds, "RTF_FACTORED_V2", 600)
    exp_v2 = {"overall_top1_acc_pct": e1["overall_top1_acc"]["mean"] * 100,
              "structural_top1_acc_pct": e1["structural_top1_acc"]["mean"] * 100,
              "value_known_acc_pct": e1["value_known_acc"]["mean"] * 100}
    subv = v2[v2["dataset"] == ds]
    for _, r in subv.iterrows():
        add_evidence("Fig09", f"v2|{ds}|{r['metric']}", r["value_pct"], exp_v2[r["metric"]])

# Fig10
df = dfs["Fig10"]
add_check("Fig10", "source_csv", "row_count_6", len(df) == 6, len(df))
add_check("Fig10", "source_csv", "arms_expected",
          list(df["arm_id"]) == ["BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"],
          list(df["arm_id"]))
for _, r in df.iterrows():
    arm = r["arm_id"]
    if arm in ("BYTE_260", "BPE_2K"):
        f1 = E["p6_fig1"]; f2 = E["p6_fig2"]
        row1 = f1[(f1["dataset"] == "cpython_stdlib") & (f1["arm"] == arm)].iloc[0]
        row2 = f2[(f2["dataset"] == "cpython_stdlib") & (f2["arm"] == arm)].iloc[0]
        mode = "single_loop" if arm == "BYTE_260" else "single_loop"
        c = E["p6_cpu"]
        crow = c[(c["dataset"] == "cpython_stdlib") & (c["batch_size_docs"] == 500) & (c["arm"] == arm) & (c["mode"] == mode)].iloc[0]
        g = E["p6"][("cpython_stdlib", arm)]
        add_evidence("Fig10", f"{arm}|tokens_per_byte", r["tokens_per_byte_cpython"], row1["tokens_per_utf8_byte"])
        add_evidence("Fig10", f"{arm}|lossless_pct", r["lossless_pct"], row2["exact_source_roundtrip_pct"])
        add_evidence("Fig10", f"{arm}|enc_p6", r["encode_p6_ref_mb_s"], crow["encode_mb_s"])
        add_evidence("Fig10", f"{arm}|dec_p6", r["decode_p6_ref_mb_s"], crow["decode_mb_s"])
        add_check("Fig10", "missing_values", f"{arm}|p8_enc_dec_nan",
                  pd.isna(r["encode_p8_controlled_mb_s"]) and pd.isna(r["decode_p8_controlled_mb_s"]), "")
    elif arm in ("RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"):
        variant = "RTF_0_3_0_exact_ws" if arm.startswith("RTF") else "NRTF_0_2_0_exact_proto"
        intr = E["p7_rtf_int"] if arm.startswith("RTF") else E["p7_nrtf_int"]
        p8arm = "RTF_0_3_0_exact" if arm.startswith("RTF") else "NRTF_0_2_0_proto"
        rb = E["p8_bench_map"][("cpython_stdlib", p8arm)]
        rr = E["p8_recon_map"][("cpython_stdlib", p8arm)]
        g = E["p7"][("cpython_stdlib", arm)]
        add_evidence("Fig10", f"{arm}|tokens_per_byte", r["tokens_per_byte_cpython"], p7_int(intr, "cpython_stdlib", variant, "tokens_per_utf8_byte"))
        add_evidence("Fig10", f"{arm}|lossless_pct", r["lossless_pct"], rr["exact_byte_pct"])
        add_evidence("Fig10", f"{arm}|enc_p8", r["encode_p8_controlled_mb_s"], rb["enc_mean_mb_s"])
        add_evidence("Fig10", f"{arm}|dec_p8", r["decode_p8_controlled_mb_s"], rb["dec_mean_mb_s"])
        add_check("Fig10", "missing_values", f"{arm}|p6_enc_dec_nan",
                  pd.isna(r["encode_p6_ref_mb_s"]) and pd.isna(r["decode_p6_ref_mb_s"]), "")
        add_check("Fig10", "phase_provenance", f"{arm}|peak_vram_not_recorded",
                  "not recorded" in str(r["peak_vram_mb_note"]).lower(), r["peak_vram_mb_note"])
    elif arm in ("RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"):
        p8arm = "RTF_0_4_0_exact" if arm.startswith("RTF") else "NRTF_0_3_0_proto"
        rb = E["p8_bench_map"][("cpython_stdlib", p8arm)]
        rr = E["p8_recon_map"][("cpython_stdlib", p8arm)]
        g = E["p8"][("cpython_stdlib", arm)]
        add_evidence("Fig10", f"{arm}|tokens_per_byte", r["tokens_per_byte_cpython"], rb["tokens_per_byte"])
        add_evidence("Fig10", f"{arm}|lossless_pct", r["lossless_pct"], rr["exact_byte_pct"])
        add_evidence("Fig10", f"{arm}|enc_p8", r["encode_p8_controlled_mb_s"], rb["enc_mean_mb_s"])
        add_evidence("Fig10", f"{arm}|dec_p8", r["decode_p8_controlled_mb_s"], rb["dec_mean_mb_s"])
        add_check("Fig10", "missing_values", f"{arm}|p6_enc_dec_nan",
                  pd.isna(r["encode_p6_ref_mb_s"]) and pd.isna(r["decode_p6_ref_mb_s"]), "")
        add_check("Fig10", "phase_provenance", f"{arm}|peak_vram_note_matches",
                  f"~{g['peak_mb']:.1f} MB" in str(r["peak_vram_mb_note"]), r["peak_vram_mb_note"])
    else:
        add_check("Fig10", "source_csv", f"unexpected_arm|{arm}", False, "")
        continue
    # common LM columns
    tag = arm
    for col, evk in [("bpb_cpython_mean", "bpb_mean"), ("bpb_cpython_sd", "bpb_sd"),
                     ("value_known_acc_cpython_test_pct", "vk_mean"), ("value_known_acc_sd_pct", "vk_sd"),
                     ("lm_params_total", "params"), ("lm_epochs_cpython", "epochs_mean"),
                     ("lm_train_seconds_cpython", "train_seconds")]:
        val = g[evk] * 100.0 if evk in ("vk_mean", "vk_sd") else g[evk]
        add_evidence("Fig10", f"{tag}|{col}", r[col], val)
    if arm.startswith("NRTF"):
        add_check("Fig10", "version_labels", f"{tag}|noncanonical_governance",
                  "NON_CANONICAL_INTERNAL_PROTOTYPE" in str(r["governance_status"]) and "NOT_VALIDATED" in str(r["governance_status"]),
                  r["governance_status"])
    else:
        add_check("Fig10", "version_labels", f"{tag}|not_marked_noncanonical",
                  "NON_CANONICAL" not in str(r["governance_status"]), r["governance_status"])
add_check("Fig10", "derived_consistency", "all_lossless_100pct", (df["lossless_pct"] == 100.0).all(), list(df["lossless_pct"]))


# ---------------------------------------------------------------------------
# 2. Plotted values vs Source_Data CSV (PLOT_LOG)
# ---------------------------------------------------------------------------
PLOT_LOG = json.loads((VAL / "plotted_values.json").read_text(encoding="utf-8"))
UNIT_TO_COL = {
    "Fig01": {"tokens_per_byte": "tokens_per_byte"},
    "Fig02": {"BPB mean": "bpb_mean", "BPB SD": "bpb_sd"},
    "Fig03": {"encode MB/s": "value", "encode SD MB/s": "sd_value"},
    "Fig04": {"decode MB/s": "value", "decode SD MB/s": "sd_value", "legacy lossy decode MB/s": "value"},
    "Fig05": {"exact byte pct": "exact_byte_pct", "exact hits": "exact_byte_sha256_hits", "docs tested": "docs_tested",
              "OOV pct": "oov_pct", "fallback pct": "fallback_pct"},
    "Fig06": {"value-known acc %": "value_known_acc_pct", "value-known acc SD pp": "value_known_acc_sd_pct",
              "BPB mean": "bpb_mean", "BPB SD": "bpb_sd"},
    "Fig07": {"phase7_value": "phase7_value", "phase8_value": "phase8_value"},
    "Fig08": {"test_bpb_mean": "test_bpb_mean", "test_bpb_sd": "test_bpb_sd"},
    "Fig09": {"value_pct": "value_pct"},
    "Fig10": {u: u for u in ["tokens_per_byte_cpython", "lossless_pct", "bpb_cpython_mean", "bpb_cpython_sd",
                             "value_known_acc_cpython_test_pct", "value_known_acc_sd_pct",
                             "encode_p8_controlled_mb_s", "decode_p8_controlled_mb_s",
                             "encode_p6_ref_mb_s", "decode_p6_ref_mb_s"]},
}
log_by_chart = defaultdict(list)
for e in PLOT_LOG:
    log_by_chart[e["chart_id"]].append(e)
plot_rows = []
for cid in chart_ids:
    df = dfs[cid]
    entries = log_by_chart.get(cid, [])
    add_check(cid, "plotted_values", "plot_log_count", len(entries) == EXPECTED_LOG_COUNTS[cid],
              f"{len(entries)} vs expected {EXPECTED_LOG_COUNTS[cid]}")
    mism = 0
    for entry in entries:
        key = entry["row_key"]
        mask = pd.Series(True, index=df.index)
        for k, v in key.items():
            if k not in df.columns:
                mask &= False
                continue
            col = df[k]
            if col.dtype == object or col.dtype == bool or str(col.dtype).startswith("str"):
                mask &= (col.astype(str) == str(v))
            else:
                try:
                    mask &= (col.astype(float) == float(v))
                except Exception:
                    mask &= (col.astype(str) == str(v))
        sub = df[mask]
        colname = UNIT_TO_COL[cid].get(entry["unit"])
        if len(sub) != 1 or colname not in df.columns:
            mism += 1
            plot_rows.append(dict(chart_id=cid, row_key=json.dumps(key, sort_keys=True), unit=entry["unit"],
                                  column=str(colname), plotted_value=entry["value"], csv_value=float("nan"),
                                  abs_diff=float("nan"), passed=False, detail=f"row_matches={len(sub)}"))
            continue
        exp_val = float(sub.iloc[0][colname])
        val = float(entry["value"])
        diff = abs(val - exp_val)
        ok = diff <= 1e-9 * max(1.0, abs(exp_val))
        if not ok:
            mism += 1
        plot_rows.append(dict(chart_id=cid, row_key=json.dumps(key, sort_keys=True), unit=entry["unit"],
                              column=colname, plotted_value=val, csv_value=exp_val, abs_diff=diff,
                              passed=ok, detail=""))
    add_check(cid, "plotted_values", "all_logged_values_match_csv", mism == 0, f"mismatches={mism}/{len(entries)}")
# coverage checks for every measured/plotted numeric cell
CORE_COVERAGE = {
    "Fig01": lambda df: len(df),
    "Fig02": lambda df: int((df["bpb_status"] != "NOT_MEASURED").sum()) * 2,
    "Fig03": lambda df: int(df["sd_value"].notna().sum()) * 2 + int(df["sd_value"].isna().sum()),
    "Fig04": lambda df: int((df["panel"] == "A_P8_controlled_lossless").sum()) * 2 + int((df["panel"] == "B_P6_lossless_reference").sum()) + int((df["panel"] == "C_P8_historical_lossy_legacy").sum()),
    "Fig05": lambda df: len(df) * 5,
    "Fig06": lambda df: int(df["sd_value"].notna().sum()) if "sd_value" in df else 10,
    "Fig07": lambda df: len(df) * 2,
    "Fig08": lambda df: int((df["status"] == "MEASURED").sum()) * 2 + int((df["status"] == "MEASURED").sum()),
    "Fig09": lambda df: len(df),
    "Fig10": lambda df: len(df) * 8,
}
for cid in chart_ids:
    cov = CORE_COVERAGE[cid](dfs[cid])
    add_check(cid, "plotted_values", "expected_plot_coverage_matches", len(log_by_chart.get(cid, [])) == cov, f"{len(log_by_chart.get(cid, []))} vs {cov}")


# ---------------------------------------------------------------------------
# 3. Structure, units, labels, provenance, missing values, PNG/SVG, required text
# ---------------------------------------------------------------------------
REQ_COLS = {
    "Fig01": ["dataset", "dataset_label", "arm_id", "version_label", "phase", "provenance_status", "lossless_status", "vocab_size", "tokens_per_byte", "unit", "source_ref"],
    "Fig02": ["dataset", "dataset_label", "arm_id", "version_label", "phase", "provenance_type", "phase_provenance", "bpb_status", "bpb_mean", "bpb_sd", "total_params", "train_corpus_epochs", "value_known_acc_test_pct", "source_ref"],
    "Fig03": ["panel", "condition", "dataset", "dataset_label", "arm_id", "version_label", "phase", "lossless_status", "decode_mode", "metric", "value", "sd_value", "unit", "n_docs", "repeats", "source_ref"],
    "Fig04": ["panel", "condition", "dataset", "dataset_label", "arm_id", "version_label", "phase", "lossless_status", "decode_mode", "metric", "value", "sd_value", "unit", "n_docs", "repeats", "source_ref"],
    "Fig05": ["dataset", "dataset_label", "track", "arm_id", "p8_arm", "architecture", "version_label", "phase", "lossless_status", "docs_tested", "exact_byte_sha256_hits", "exact_byte_pct", "oov_unk_count", "oov_pct", "fallback_token_count", "fallback_pct", "decode_mode", "source_ref"],
    "Fig06": ["panel", "dataset", "dataset_label", "arm_id", "version_label", "phase", "steps", "n_seeds", "total_params", "train_corpus_epochs", "value_known_acc_pct", "value_known_acc_sd_pct", "bpb_mean", "bpb_sd", "bpb_status", "matched_budget_qualifier", "source_ref"],
    "Fig07": ["architecture", "dataset", "dataset_label", "metric", "unit", "direction_better", "phase7_arm_id", "phase7_version_label", "phase8_arm_id", "phase8_version_label", "phase7_value", "phase8_value", "delta_abs", "pct_change", "phase7_sd", "phase8_sd", "condition", "source_ref"],
    "Fig08": ["dataset", "dataset_label", "arm_id", "version_label", "phase", "phase_role", "n_seeds", "status", "test_bpb_mean", "test_bpb_sd", "total_params", "train_corpus_epochs", "value_known_acc_test_pct", "value_known_acc_sd_pct", "overall_top1_acc_pct", "source_ref"],
    "Fig09": ["panel", "dataset", "dataset_label", "arm", "metric", "value_pct", "unit", "definition", "source_ref"],
    "Fig10": ["arm_id", "architecture", "version_label", "phase", "governance_status", "tokens_per_byte_cpython", "lossless_pct", "encode_p8_controlled_mb_s", "encode_p6_ref_mb_s", "decode_p8_controlled_mb_s", "decode_p6_ref_mb_s", "bpb_cpython_mean", "bpb_cpython_sd", "value_known_acc_cpython_test_pct", "value_known_acc_sd_pct", "lm_params_total", "lm_epochs_cpython", "peak_vram_mb_note", "source_refs"],
}
for cid in chart_ids:
    df = dfs[cid]
    missing_cols = [c for c in REQ_COLS[cid] if c not in df.columns]
    add_check(cid, "source_csv", "required_columns_present", not missing_cols, f"missing={missing_cols}")
    add_check(cid, "source_csv", "source_ref_nonempty_all_rows",
              df[[c for c in REQ_COLS[cid] if c == "source_ref" or c == "source_refs"][0]].notna().all(), "")
    svg_ok = (SVG / (CHART_STEMS[cid] + ".svg")).exists()
    png_ok = (PNG / (CHART_STEMS[cid] + ".png")).exists()
    add_check(cid, "png_svg", "png_exists", png_ok, str(PNG / (CHART_STEMS[cid] + ".png")))
    add_check(cid, "png_svg", "svg_exists", svg_ok, str(SVG / (CHART_STEMS[cid] + ".svg")))
    meta = png_meta[cid]
    dpi_ok = meta["dpi_x"] is not None and abs(meta["dpi_x"] - 300.0) < 0.05 and abs(meta["dpi_y"] - 300.0) < 0.05
    add_check(cid, "png_svg", "png_dpi_300", dpi_ok, f"dpi=({meta['dpi_x']},{meta['dpi_y']}) pixels={meta['width']}x{meta['height']}")
    add_check(cid, "png_svg", "png_nonzero_dimensions", bool(meta["width"]) and bool(meta["height"]), f"{meta['width']}x{meta['height']}")
    add_check(cid, "required_text", "source_csv_filename_referenced_in_chart",
              CHART_FILES[cid] in svg_text[cid], CHART_FILES[cid])
    add_check(cid, "required_text", "phase_10_source_and_chart_id_in_chart",
              "Phase 10 source:" in svg_text[cid] and f"Chart ID: {cid}" in svg_text[cid], "")

# units
add_check("Fig01", "units_labels", "unit_string_csv", set(dfs["Fig01"]["unit"]) == {"tokens per UTF-8 byte"}, set(dfs["Fig01"]["unit"]))
add_check("Fig01", "units_labels", "lower_is_better_visible", "lower is better" in svg_text["Fig01"], "")
add_check("Fig02", "units_labels", "bpb_units_visible", "Bits per byte" in svg_text["Fig02"] and "lower is better" in svg_text["Fig02"], "")
add_check("Fig03", "units_labels", "mb_s_units_csv", set(dfs["Fig03"]["unit"]) == {"MB/s (higher is better)"}, set(dfs["Fig03"]["unit"]))
add_check("Fig03", "units_labels", "mb_s_units_visible", "MB/s" in svg_text["Fig03"] and "higher is better" in svg_text["Fig03"], "")
add_check("Fig04", "units_labels", "mb_s_units_csv",
          set(dfs["Fig04"][dfs["Fig04"]["panel"] != "C_P8_historical_lossy_legacy"]["unit"]) == {"MB/s (higher is better)"}
          and set(dfs["Fig04"][dfs["Fig04"]["panel"] == "C_P8_historical_lossy_legacy"]["unit"]) == {"MB/s (historical lossy reference only)"}, "")
add_check("Fig04", "units_labels", "mb_s_units_visible", "MB/s" in svg_text["Fig04"] and "higher is better" in svg_text["Fig04"], "")
add_check("Fig05", "units_labels", "percent_units_visible", "% of test tokens" in svg_text["Fig05"] and "% documents reconstructed byte-exactly" in svg_text["Fig05"], "")
add_check("Fig06", "units_labels", "units_visible", "Value-known content accuracy (%)" in svg_text["Fig06"] and "bits per byte" in svg_text["Fig06"], "")
add_check("Fig07", "units_labels", "units_csv", set(dfs["Fig07"]["unit"]) == {"tokens/UTF-8 byte", "MB/s", "% docs SHA-256 parity", "% test tokens UNK"}, set(dfs["Fig07"]["unit"]))
add_check("Fig07", "units_labels", "units_visible", "tokens / UTF-8 byte" in svg_text["Fig07"] and "Encode throughput (MB/s)" in svg_text["Fig07"] and "Decode throughput (MB/s)" in svg_text["Fig07"] and "% of test tokens" in svg_text["Fig07"], "")
add_check("Fig08", "units_labels", "units_visible", "Test BPB (bits per byte; lower is better)" in svg_text["Fig08"] and "Total trainable LM parameters (millions)" in svg_text["Fig08"] and "epochs" in svg_text["Fig08"], "")
add_check("Fig09", "units_labels", "units_csv", set(dfs["Fig09"]["unit"]) == {"% of scored test positions", "Accuracy (%)"}, set(dfs["Fig09"]["unit"]))
add_check("Fig09", "units_labels", "units_visible", "% of scored test positions" in svg_text["Fig09"] and "Top-1 accuracy (%)" in svg_text["Fig09"], "")
add_check("Fig10", "units_labels", "units_visible", "Tokens / UTF-8 byte" in svg_text["Fig10"] and "MB/s" in svg_text["Fig10"] and "LM BPB CPython" in svg_text["Fig10"], "")

# version labels + non-canonical flags
add_check("Fig01", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig01"] for s in ["BYTE_260", "BPE_2K", "RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*"]), "")
add_check("Fig01", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig01"], "")
add_check("Fig01", "version_labels", "csv_nrtf_noncanonical",
          dfs["Fig01"][dfs["Fig01"]["arm_id"].str.startswith("NRTF")]["notes"].str.contains("NON_CANONICAL|non-canonical", case=False).all(), "")
add_check("Fig02", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig02"] for s in ["BYTE_260", "BPE_2K", "RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*"]), "")
add_check("Fig02", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig02"] and "DEF-P7-01" in svg_text["Fig02"], "")
add_check("Fig02", "version_labels", "raw_p7_nrtf_mistag_unmodified",
          all(r.get("canonical_status") == "RTF_V0_3_0_CANDIDATE" for r in E["p7_runs"] if r["arm"] == "NRTF_0_2_0_EXACT"), "")
add_check("Fig02", "version_labels", "csv_nrtf_flagged",
          dfs["Fig02"][dfs["Fig02"]["arm_id"].str.startswith("NRTF") & (dfs["Fig02"]["bpb_status"] != "NOT_MEASURED")]["notes"].str.contains("non-canonical", case=False).all(), "")
add_check("Fig03", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig03"] for s in ["RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*", "BYTE_260", "BPE_2K"]), "")
add_check("Fig03", "version_labels", "lossless_only_panel_A",
          (dfs["Fig03"][dfs["Fig03"]["panel"] == "A_P8_controlled_lossless"]["lossless_status"].str.contains("lossless exact")).all(), "")
add_check("Fig04", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig04"] for s in ["RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*", "RTF 0.2.1", "NRTF 0.1.0*", "BYTE_260", "BPE_2K"]), "")
add_check("Fig04", "version_labels", "lossy_panel_separately_labelled",
          "HISTORICAL LOSSY LEGACY" in svg_text["Fig04"] and "NOT comparable" in svg_text["Fig04"], "")
add_check("Fig05", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig05"] for s in ["RTF 0.2.1", "RTF 0.3.0", "RTF 0.4.0", "NRTF 0.1.0*", "NRTF 0.2.0*", "NRTF 0.3.0*", "struct_bf"]), "")
add_check("Fig05", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig05"], "")
add_check("Fig05", "version_labels", "struct_bf_flagged_lossy",
          (dfs["Fig05"][dfs["Fig05"]["arm_id"] == "RTF_0_4_0_STRUCT_BF"]["exact_byte_pct"] == 0).all()
          and dfs["Fig05"][dfs["Fig05"]["arm_id"] == "RTF_0_4_0_STRUCT_BF"]["lossless_status"].str.contains("lossy").all(), "")
add_check("Fig06", "version_labels", "versions_visible", "BPE_2K_CAP_7M" in svg_text["Fig06"] and "RTF_FLAT 0.2.1" in svg_text["Fig06"] and "E3" in svg_text["Fig06"] and "E2 701-step" in svg_text["Fig06"], "")
add_check("Fig07", "version_labels", "versions_visible",
          all(s in svg_text["Fig07"] for s in ["RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*"]), "")
add_check("Fig07", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig07"], "")
add_check("Fig08", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig08"] for s in ["BYTE_260", "BPE_2K", "BPE_2K_CAP_7M", "RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*"]), "")
add_check("Fig08", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig08"], "")
add_check("Fig09", "version_labels", "versions_visible", "RTF_FLAT" in svg_text["Fig09"] and "RTF 0.2.1" in svg_text["Fig09"] and "RTF_FACTORED_V2" in svg_text["Fig09"], "")
add_check("Fig10", "version_labels", "versions_visible_all",
          all(s in svg_text["Fig10"] for s in ["BYTE_260", "BPE_2K", "RTF 0.3.0", "RTF 0.4.0", "NRTF 0.2.0*", "NRTF 0.3.0*"]), "")
add_check("Fig10", "version_labels", "nrtf_noncanonical_visible", "NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig10"] and "G14 PARTIAL" in svg_text["Fig10"], "")

# dataset labels
for cid, expected_datasets in [
    ("Fig01", DS), ("Fig02", DS), ("Fig03", DS), ("Fig04", DS), ("Fig05", DS),
    ("Fig06", ["gsm8k_main"]), ("Fig07", DS), ("Fig08", ["gsm8k_main", "cpython_stdlib"]),
    ("Fig09", ["gsm8k_main", "cpython_stdlib"]), ("Fig10", ["cpython_stdlib"]),
]:
    for d in expected_datasets:
        if cid != "Fig10":
            add_check(cid, "dataset_labels", f"csv_label_present|{d}", d in set(dfs[cid]["dataset"]), "")
            add_check(cid, "dataset_labels", f"svg_label_visible|{d}", DS_LABEL[d] in svg_text[cid] or DS_LABEL[d].replace(" (main)", "") in svg_text[cid], DS_LABEL[d])
        else:
            add_check(cid, "dataset_labels", "csv_columns_are_cpython_scoped",
                      all("cpython" in c for c in dfs[cid].columns if c in ("tokens_per_byte_cpython", "bpb_cpython_mean", "value_known_acc_cpython_test_pct", "lm_epochs_cpython", "lm_train_seconds_cpython")), "")
            add_check(cid, "dataset_labels", "svg_label_visible|cpython_stdlib", "CPython" in svg_text[cid], "CPython")
    if cid in ("Fig06", "Fig08", "Fig09", "Fig10"):
        extra = [d for d in DS if d not in expected_datasets]
        if cid == "Fig06":
            add_check(cid, "dataset_labels", "no_extra_datasets_in_csv", set(dfs[cid]["dataset"]) == {"gsm8k_main"}, set(dfs[cid]["dataset"]))
        if cid == "Fig08":
            add_check(cid, "dataset_labels", "no_extra_datasets_in_csv", set(dfs[cid]["dataset"]) == {"gsm8k_main", "cpython_stdlib"}, set(dfs[cid]["dataset"]))
        if cid == "Fig09":
            add_check(cid, "dataset_labels", "no_extra_datasets_in_csv", set(dfs[cid]["dataset"]) == {"gsm8k_main", "cpython_stdlib"}, set(dfs[cid]["dataset"]))

# phase provenance
for cid in chart_ids:
    src_col = "source_refs" if cid == "Fig10" else "source_ref"
    vals = " ".join(dfs[cid][src_col].astype(str).tolist())
    need = ["TBAF_PHASE6", "TBAF_PHASE7", "TBAF_PHASE8"]
    present = all(x in vals for x in need)
    if cid in ("Fig06", "Fig09"):
        present = "TBAF_PHASE6" in vals
    if cid in ("Fig03", "Fig04", "Fig05", "Fig07"):
        present = all(x in vals for x in ["TBAF_PHASE6", "TBAF_PHASE8"]) if cid in ("Fig03", "Fig04") else "TBAF_PHASE8" in vals
    if cid == "Fig10":
        present = all(x in vals for x in ["P6", "P7", "P8"])
        need = ["P6", "P7", "P8"]
    add_check(cid, "phase_provenance", "csv_source_refs_phase_coverage", present, need if cid not in ("Fig06", "Fig09", "Fig05", "Fig07") else "chart-specific")
add_check("Fig01", "phase_provenance", "csv_phase_values", set(dfs["Fig01"]["phase"]) == {"P6", "P7", "P8"}, set(dfs["Fig01"]["phase"]))
add_check("Fig01", "phase_provenance", "svg_p6_p7_p8_distinguished",
          "P6 BYTE_260 / BPE_2K are lossless reference baselines carried forward from Phase 6" in svg_text["Fig01"]
          and "P7 exact" in svg_text["Fig01"] and "P8 exact" in svg_text["Fig01"], "")
add_check("Fig02", "phase_provenance", "csv_phase_values", set(dfs["Fig02"]["phase"]) == {"P6", "P7", "P8"}, set(dfs["Fig02"]["phase"]))
add_check("Fig02", "phase_provenance", "svg_provenance_legend",
          "P6 reference baseline carried into comparison" in svg_text["Fig02"] and "P7 / P8 measured run" in svg_text["Fig02"] and "not a Phase 8 joint re-run" in svg_text["Fig02"], "")
add_check("Fig02", "phase_provenance", "no_p6_carried_rows_in_p8_or_p7",
          set(dfs["Fig02"][(dfs["Fig02"]["phase"] == "P8") & (dfs["Fig02"]["bpb_status"] != "NOT_MEASURED")]["dataset"]) == {"cpython_stdlib"}, "")
add_check("Fig03", "phase_provenance", "panel_A_is_P8_panel_B_is_P6",
          set(dfs["Fig03"][dfs["Fig03"]["panel"] == "A_P8_controlled_lossless"]["phase"]).issubset({"P8 measurement (P7 version)", "P8 measurement (P8 version)"})
          and set(dfs["Fig03"][dfs["Fig03"]["panel"] == "B_P6_lossless_reference"]["phase"]) == {"P6 reference"}, "")
add_check("Fig03", "phase_provenance", "svg_harnesses_not_ranked",
          "different harness" in svg_text["Fig03"].lower() and "do not rank" in svg_text["Fig03"].lower(), "")
add_check("Fig04", "phase_provenance", "svg_legacy_separated",
          "legacy_string_or_sym_decode" in svg_text["Fig04"] or "legacy string/symbol decode" in svg_text["Fig04"], "")
add_check("Fig05", "phase_provenance", "csv_phase_P8_benchmark", set(dfs["Fig05"]["phase"]) == {"P8 benchmark"}, "")
add_check("Fig05", "phase_provenance", "svg_adversarial_separate_audit",
          "ADVERSARIAL VALIDATION (separate audit provenance)" in svg_text["Fig05"] and "13 / 13" in svg_text["Fig05"], "")
add_check("Fig06", "phase_provenance", "panels_phase_labelled",
          "P6 Track E3" in set(dfs["Fig06"]["phase"]) and "P6 Track E2" in set(dfs["Fig06"]["phase"])
          and "P6 original checkpoint (re-evaluated)" in set(dfs["Fig06"]["phase"]), set(dfs["Fig06"]["phase"]))
add_check("Fig07", "phase_provenance", "csv_condition_shared_p8_harness",
          dfs["Fig07"]["condition"].str.contains("P8 idle-host benchmark").all() and dfs["Fig07"]["condition"].str.contains("exact lossless").all(), "")
add_check("Fig07", "phase_provenance", "svg_p7_rebench_and_p8_controlled_legend",
          "Phase 7 version (P8 re-benchmark)" in svg_text["Fig07"] and "Phase 8 version (P8 controlled)" in svg_text["Fig07"], "")
add_check("Fig08", "phase_provenance", "csv_phase_values", set(dfs["Fig08"]["phase"]) == {"P6", "P7", "P8"}, set(dfs["Fig08"]["phase"]))
add_check("Fig08", "phase_provenance", "svg_p8_coverage_note",
          "P8 RTF 0.4.0 / NRTF 0.3.0* on GSM8K:" in svg_text["Fig08"] and "NOT MEASURED" in svg_text["Fig08"], "")
add_check("Fig09", "phase_provenance", "csv_source_evidence", "remediated_50run_eval.json" in " ".join(dfs["Fig09"]["source_ref"]) and "PHASE6_REMEDIATION_RESULTS.json" in " ".join(dfs["Fig09"]["source_ref"]), "")
add_check("Fig10", "phase_provenance", "csv_phase_values", set(dfs["Fig10"]["phase"]) == {"P6", "P7", "P8"}, set(dfs["Fig10"]["phase"]))
add_check("Fig10", "phase_provenance", "svg_dashboard_conditions",
          "P6 ref (N=500 batch; other harness)" in svg_text["Fig10"] and "P8 controlled (idle, repeat=5)" in svg_text["Fig10"], "")
add_check("Fig10", "phase_provenance", "csv_p8_gsm_mbpp_not_measured_notes",
          "NOT MEASURED" in " ".join(dfs["Fig10"]["encode_p8_note"].astype(str)) or "NOT MEASURED" in " ".join(dfs["Fig10"]["notes"].astype(str)), "")

# missing values general checks
add_check("Fig01", "missing_values", "no_nan_in_plotted", not dfs["Fig01"][["tokens_per_byte", "vocab_size"]].isna().any().any(), "")
add_check("Fig02", "missing_values", "no_nan_in_measured", not measured[["bpb_mean", "bpb_sd", "total_params", "train_corpus_epochs", "value_known_acc_test_pct"]].isna().any().any(), "")
add_check("Fig03", "missing_values", "no_nan_in_values", not dfs["Fig03"][["value"]].isna().any().any(), "")
add_check("Fig04", "missing_values", "no_nan_in_values", not dfs["Fig04"][["value"]].isna().any().any(), "")
add_check("Fig06", "missing_values", "only_rtf_bpb_nan", dfs["Fig06"][dfs["Fig06"]["bpb_mean"].isna()]["arm_id"].tolist() == ["RTF_FLAT", "RTF_FLAT"], "")
add_check("Fig07", "missing_values", "only_oov_pct_change_nan",
          set(dfs["Fig07"][dfs["Fig07"]["pct_change"].isna()]["metric"]) == {"oov_pct"}, set(dfs["Fig07"][dfs["Fig07"]["pct_change"].isna()]["metric"]))
add_check("Fig08", "missing_values", "no_nan_in_measured", not meas[["test_bpb_mean", "test_bpb_sd", "total_params", "train_corpus_epochs", "value_known_acc_test_pct"]].isna().any().any(), "")
add_check("Fig09", "missing_values", "no_nan_anywhere", not dfs["Fig09"]["value_pct"].isna().any(), "")
add_check("Fig10", "missing_values", "approved_nan_pattern",
          dfs["Fig10"][["encode_p8_controlled_mb_s", "decode_p8_controlled_mb_s"]].notna().sum().sum() == 8
          and dfs["Fig10"][["encode_p6_ref_mb_s", "decode_p6_ref_mb_s"]].notna().sum().sum() == 4
          and not dfs["Fig10"][["tokens_per_byte_cpython", "lossless_pct", "bpb_cpython_mean", "value_known_acc_cpython_test_pct"]].isna().any().any(),
          "")

# required visible text / warnings
EXACT_WARNING = ("These measurements are not a fully matched-budget, equal-exposure comparison. "
                 "Numerical ranking does not establish tokenizer superiority.")
add_check("Fig02", "warning_text", "exact_required_warning_in_svg", EXACT_WARNING in svg_text["Fig02"], "")
add_check("Fig02", "required_text", "not_measured_visible", svg_text["Fig02"].count("NOT MEASURED") >= 6, svg_text["Fig02"].count("NOT MEASURED"))
add_check("Fig02", "required_text", "nrtf_note_and_defect_note_visible",
          "NRTF* rows = NON_CANONICAL_INTERNAL_PROTOTYPE" in svg_text["Fig02"] and "DEF-P7-01" in svg_text["Fig02"], "")
add_check("Fig01", "required_text", "lossless_scope_and_p6_ref_note",
          "Lossless tokenization" in svg_text["Fig01"] or "Lossless Tokenization" in svg_text["Fig01"], "")
add_check("Fig01", "required_text", "p6_excluded_lossy_note",
          "P6 lossy RTF_FLAT and NRTF_CLEANROOM are excluded" in svg_text["Fig01"], "")
add_check("Fig03", "required_text", "panelA_B_exclusions_visible",
          "Panel A is the only directly comparable lossless encode comparison" in svg_text["Fig03"] and "Excluded from this chart because they are NOT lossless" in svg_text["Fig03"], "")
add_check("Fig04", "required_text", "lossy_exclusion_and_not_comparable_visible",
          "NOT comparable to lossless decode" in svg_text["Fig04"] and "Higher legacy throughput does NOT represent lossless decoding" in svg_text["Fig04"], "")
add_check("Fig05", "required_text", "byte_exact_doc_counts_and_fallback_visible",
          "100% (1319/1319)" in svg_text["Fig05"] and "100% (179/179)" in svg_text["Fig05"] and "100% (257/257)" in svg_text["Fig05"] and "UTF-8 byte fallback" in svg_text["Fig05"], "")
add_check("Fig06", "required_text", "near_tie_and_not_comparable_visible",
          "Near tie" in svg_text["Fig06"] and "NOT COMPARABLE" in svg_text["Fig06"] and "BPB only defined for lossless tokenizations" in svg_text["Fig06"], "")
add_check("Fig06", "required_text", "do_not_substitute_E2_note_visible",
          "Do not substitute E2 RTF_FLAT (33.68%)" in svg_text["Fig06"], "")
add_check("Fig07", "required_text", "losslessness_and_oov_visible",
          "100% → 100%" in svg_text["Fig07"] or "100% \u2192 100%" in svg_text["Fig07"], "")
add_check("Fig07", "required_text", "zero_oov_note_visible", "RTF 0% → 0%" in svg_text["Fig07"] or "OOV rate: 0%" in svg_text["Fig07"], "")
add_check("Fig10", "version_labels", "nrtf_not_validated_visible", svg_text["Fig10"].count("NOT_VALIDATED") >= 1, svg_text["Fig10"].count("NOT_VALIDATED"))
add_check("Fig07", "required_text", "nrtf_separated_from_rtf_visible", "A1. RTF: tokens / byte" in svg_text["Fig07"] and "B1. NRTF: tokens / byte" in svg_text["Fig07"], "")
add_check("Fig08", "required_text", "bpb_alongside_params_epochs_and_warning_visible",
          "NOT a controlled tokenizer-only comparison" in svg_text["Fig08"] and "not as a simple tokenizer ranking" in svg_text["Fig08"], "")
add_check("Fig08", "required_text", "p8_gsm8k_mbpp_not_measured_visible",
          "P8 GSM8K/MBPP LM is NOT MEASURED" in svg_text["Fig08"], "")
add_check("Fig09", "required_text", "structural_share_and_gap_visible",
          "Structural share = 49.95% of scored positions" in svg_text["Fig09"] and "Structural share = 50.16% of scored positions" in svg_text["Fig09"] and "structural inflation gap" in svg_text["Fig09"], "")
add_check("Fig09", "required_text", "inflation_interpretation_visible",
          "RTF_FLAT overall top-1 accuracy" in svg_text["Fig09"] and "is inflated by ~50% structural T/R positions" in svg_text["Fig09"], "")
add_check("Fig10", "required_text", "no_composite_score_visible",
          "NO COMBINED / COMPOSITE SCORE IS COMPUTED" in svg_text["Fig10"] and "No combined score" in svg_text["Fig10"], "")
add_check("Fig10", "required_text", "no_lossy_arms_included_in_dashboard",
          set(dfs["Fig10"]["arm_id"]) == {"BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"}, "")

# Audit remediation checks (Reviewer 2 M3/M4/M5, minor items; Reviewer 1 M2/M5; Reviewer 3 m-4)
add_check("Fig02", "required_text", "bpb_chunking_protocol_visible",
          "256-token non-overlapping chunks" in svg_text["Fig02"] and "first token of each chunk never scored" in svg_text["Fig02"], "")
add_check("Fig06", "required_text", "total_parameter_matched_architecture_unmatched_visible",
          "ARCHITECTURE IS NOT MATCHED" in svg_text["Fig06"] and "total parameters ~7.1M matched" in svg_text["Fig06"]
          and "no equivalence test" in svg_text["Fig06"] and "NOT a general fairness anchor" in svg_text["Fig06"], "")
add_check("Fig06", "required_text", "qualifier_present_all_csv_rows",
          dfs["Fig06"]["matched_budget_qualifier"].notna().all()
          and dfs["Fig06"]["matched_budget_qualifier"].str.contains("ARCHITECTURE IS NOT MATCHED").all()
          and dfs["Fig06"]["matched_budget_qualifier"].str.contains("no equivalence test").all(), "")
add_check("Fig06", "required_text", "near_tie_attribution_warning_visible",
          "not a capacity-matched tokenizer win" in svg_text["Fig06"] and "201,226 of 411,528" in svg_text["Fig06"], "")
add_check("Fig08", "required_text", "e3_architecture_unmatched_footnote_visible",
          "total-parameter-matched only" in svg_text["Fig08"] and "6,452,480" in svg_text["Fig08"]
          and "3,225,088" in svg_text["Fig08"] and "not a capacity-matched tokenizer win" in svg_text["Fig08"], "")
add_check("Fig08", "required_text", "bpb_chunking_protocol_visible",
          "256-token non-overlapping chunks" in svg_text["Fig08"] and "not a complete raw-stream likelihood" in svg_text["Fig08"], "")
add_check("Fig09", "required_text", "value_known_descriptive_not_fair_anchor",
          "is the fair comparison" not in svg_text["Fig09"] and "tokenization-dependent" in svg_text["Fig09"]
          and "NOT a general fairness anchor" in svg_text["Fig09"] and "201,226 of 411,528" in svg_text["Fig09"], "")
add_check("Fig09", "required_text", "value_known_csv_definition_descriptive",
          "tokenization-dependent" in " ".join(dfs["Fig09"]["definition"])
          and "(fair)" not in " ".join(dfs["Fig09"]["definition"]), "")
add_check("Fig10", "required_text", "p7_rtf_fit_mismatch_and_bounded_nrtf_language",
          "split_subwords=False" in " ".join(dfs["Fig10"]["notes"])
          and "lowest observed CPython BPB" in " ".join(dfs["Fig10"]["notes"])
          and "AUDIT FINDING" in " ".join(dfs["Fig10"]["notes"]), "")
add_check("Fig02", "required_text", "no_capacity_matched_claim_in_csv",
          "capacity-matched" not in " ".join(dfs["Fig02"]["notes"].astype(str)), "")

# ---------------------------------------------------------------------------
# 4. Write outputs
# ---------------------------------------------------------------------------
checks_df = pd.DataFrame(all_checks)
checks_df.to_csv(VAL / "all_checks.csv", index=False)
ev_df = pd.DataFrame(evidence_records)

# evidence_value_checks.csv contains every check in the evidence/derived categories:
# the numeric comparisons recorded by add_evidence() plus the boolean consistency
# checks that were added with add_check() and have no separate numeric record.
numeric_keys = set(zip(ev_df["chart_id"], ev_df["category"], ev_df["item"].astype(str)))
evidence_df = ev_df.copy()
evidence_df["numeric_record"] = True
evidence_df["detail"] = ""
extra_rows = []
for ck in all_checks:
    if ck["category"] in ("value_vs_evidence", "derived_consistency"):
        key = (ck["chart_id"], ck["category"], str(ck["name"]))
        if key not in numeric_keys:
            extra_rows.append(dict(
                chart_id=ck["chart_id"], category=ck["category"], item=ck["name"],
                csv_value=float("nan"), evidence_value=float("nan"), abs_diff=float("nan"),
                tolerance=float("nan"), passed=bool(ck["passed"]), numeric_record=False,
                detail=ck["detail"],
            ))
if extra_rows:
    evidence_df = pd.concat([evidence_df, pd.DataFrame(extra_rows)], ignore_index=True)
evidence_df = evidence_df[
    ["chart_id", "category", "item", "csv_value", "evidence_value", "abs_diff",
     "tolerance", "passed", "numeric_record", "detail"]
]
evidence_df.to_csv(VAL / "evidence_value_checks.csv", index=False)
plot_df = pd.DataFrame(plot_rows)
plot_df.to_csv(VAL / "plotted_values_check.csv", index=False)

png_rows = []
for cid in chart_ids:
    m = png_meta[cid]
    png_rows.append(dict(chart_id=cid, png_file=str(PNG / (CHART_STEMS[cid] + ".png")),
                         svg_file=str(SVG / (CHART_STEMS[cid] + ".svg")),
                         png_exists=(PNG / (CHART_STEMS[cid] + ".png")).exists(),
                         svg_exists=(SVG / (CHART_STEMS[cid] + ".svg")).exists(),
                         width_px=m["width"], height_px=m["height"], dpi_x=m["dpi_x"], dpi_y=m["dpi_y"]))
pd.DataFrame(png_rows).to_csv(VAL / "png_integrity.csv", index=False)

group_pass = defaultdict(lambda: True)
for ck in all_checks:
    if not ck["passed"]:
        group_pass[(ck["chart_id"], ck["category"])] = False


def cat_ok(cid, cats):
    return all(group_pass[(cid, c)] for c in cats)


summary_rows = []
for cid in chart_ids:
    entries = len(log_by_chart.get(cid, []))
    checks = [ck for ck in all_checks if ck["chart_id"] == cid]
    checks_c_df = checks_df[checks_df["chart_id"] == cid]
    val_checks = checks_c_df[checks_c_df["category"] == "value_vs_evidence"]
    der_checks = checks_c_df[checks_c_df["category"] == "derived_consistency"]
    overall = all(ck["passed"] for ck in checks)
    failed_groups = sorted({ck["category"] for ck in checks if not ck["passed"]})
    meta = png_meta[cid]
    summary_rows.append(dict(
        chart_id=cid,
        chart_stem=CHART_STEMS[cid],
        source_csv=f"Source_Data/{CHART_FILES[cid]}",
        source_csv_rows=len(dfs[cid]),
        png_exists=(PNG / (CHART_STEMS[cid] + ".png")).exists(),
        svg_exists=(SVG / (CHART_STEMS[cid] + ".svg")).exists(),
        png_dpi=round(meta["dpi_x"], 3) if meta["dpi_x"] else None,
        png_width_px=meta["width"],
        png_height_px=meta["height"],
        source_csv_structure_ok="PASS" if cat_ok(cid, ["source_csv"]) else "FAIL",
        values_vs_original_evidence_ok="PASS" if len(val_checks) > 0 and val_checks["passed"].all() else "FAIL",
        evidence_value_checks=len(val_checks),
        evidence_value_mismatches=int((~val_checks["passed"]).sum()) if len(val_checks) else 0,
        derived_consistency_checks=len(der_checks),
        derived_consistency_mismatches=int((~der_checks["passed"]).sum()) if len(der_checks) else 0,
        evidence_and_derived_checks_total=int(len(val_checks) + len(der_checks)),
        evidence_and_derived_checks_failed=int((~val_checks["passed"]).sum() + (~der_checks["passed"]).sum()),
        derived_consistency_ok="PASS" if cat_ok(cid, ["derived_consistency"]) else "FAIL",
        units_ok="PASS" if cat_ok(cid, ["units_labels"]) else "FAIL",
        version_labels_ok="PASS" if cat_ok(cid, ["version_labels"]) else "FAIL",
        dataset_labels_ok="PASS" if cat_ok(cid, ["dataset_labels"]) else "FAIL",
        phase_provenance_ok="PASS" if cat_ok(cid, ["phase_provenance"]) else "FAIL",
        missing_value_handling_ok="PASS" if cat_ok(cid, ["missing_values"]) else "FAIL",
        plotted_values_match_csv_ok="PASS" if cat_ok(cid, ["plotted_values"]) else "FAIL",
        plotted_entries_logged=entries,
        plotted_entries_expected=EXPECTED_LOG_COUNTS[cid],
        source_reference_in_chart_ok="PASS" if all(
            ck["passed"] for ck in checks if ck["name"] in ("source_csv_filename_referenced_in_chart", "phase_10_source_and_chart_id_in_chart")) else "FAIL",
        required_text_ok="PASS" if cat_ok(cid, ["required_text", "warning_text"]) else "FAIL",
        png_svg_existence_ok="PASS" if cat_ok(cid, ["png_svg"]) else "FAIL",
        overall_status="PASS" if overall else "FAIL",
        failed_check_groups=(",".join(failed_groups) if failed_groups else ""),
        notes="Independent re-validation from original P6/P7/P8 evidence; PNG DPI from pHYs chunk; plotted values from PLOT_LOG.",
    ))
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT / "PHASE10_CHART_VALIDATION.csv", index=False)

total_checks = len(all_checks)
failed_checks = [ck for ck in all_checks if not ck["passed"]]
val_all = checks_df[checks_df["category"] == "value_vs_evidence"]
der_all = checks_df[checks_df["category"] == "derived_consistency"]
bool_ev = evidence_df[~evidence_df["numeric_record"]] if len(evidence_df) > len(ev_df) else evidence_df.iloc[0:0]
summary = dict(
    validation_timestamp_local=datetime.now().astimezone().isoformat(timespec="seconds"),
    charts=[cid for cid in chart_ids],
    charts_total=len(chart_ids),
    charts_pass=int((summary_df["overall_status"] == "PASS").sum()),
    charts_fail=int((summary_df["overall_status"] == "FAIL").sum()),
    total_checks=total_checks,
    failed_checks=len(failed_checks),
    value_vs_evidence_checks_total=int(len(val_all)),
    value_vs_evidence_checks_failed=int((~val_all["passed"]).sum()),
    derived_consistency_checks_total=int(len(der_all)),
    derived_consistency_checks_failed=int((~der_all["passed"]).sum()),
    evidence_and_derived_checks_total=int(len(val_all) + len(der_all)),
    evidence_and_derived_checks_failed=int((~val_all["passed"]).sum() + (~der_all["passed"]).sum()),
    numeric_evidence_records_total=int(len(ev_df)),
    numeric_evidence_records_failed=int((~ev_df["passed"]).sum()),
    boolean_evidence_checks_total=int(len(bool_ev)),
    boolean_evidence_checks_failed=int((~bool_ev["passed"]).sum()) if len(bool_ev) else 0,
    plotted_log_entries=len(PLOT_LOG),
    plotted_log_entries_matching_csv=int(plot_df["passed"].sum()) if len(plot_df) else 0,
    plotted_log_entries_mismatching_csv=int((~plot_df["passed"]).sum()) if len(plot_df) else 0,
    exact_warning_fig02_present=bool(EXACT_WARNING in svg_text["Fig02"]),
    failures=[dict(chart_id=f["chart_id"], category=f["category"], name=f["name"], detail=f["detail"]) for f in failed_checks],
)
(VAL / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
if failed_checks:
    print("FAILED CHECKS:")
    for f in failed_checks:
        print(f"  {f['chart_id']} [{f['category']}] {f['name']}: {f['detail']}")
    sys.exit(1)
else:
    print("ALL VALIDATION CHECKS PASSED")
