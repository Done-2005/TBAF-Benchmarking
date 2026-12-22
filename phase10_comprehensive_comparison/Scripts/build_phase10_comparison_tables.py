"""Build PHASE10_MASTER_COMPARISON.csv and PHASE10_BPB_COMPARISON.csv.

All numeric values are read from the preserved original Phase 6 / Phase 7 /
Phase 8 evidence files (never from secondary narrations). Missing values are
left blank (NaN) with explicit status/provenance text columns.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pandas as pd

WS = Path(r"<workspace>")
OUT = WS / "RTF_Comparison_Charts_and_Research_Validation" / "PHASE10_COMPREHENSIVE_COMPARISON"
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P6R = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"

DS = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
DS_LABEL = {
    "gsm8k_main": "GSM8K (main)",
    "cpython_stdlib": "CPython Stdlib",
    "mbpp_sanitized": "MBPP (sanitized)",
}
# P6 remediation LM and CPU benchmark covered GSM8K + CPython Stdlib only.
P6_LM_DS = ["gsm8k_main", "cpython_stdlib"]
NAN = float("nan")


def mean_sd(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return (NAN, NAN)
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Evidence loaders
# ---------------------------------------------------------------------------
p6_runs = read_json(P6R / "results" / "remediated_50run_eval.json")["runs"]
P6M = {}
for ds in P6_LM_DS:
    for arm in ["BYTE_260", "BPE_2K", "RTF_FLAT", "NRTF_CLEANROOM"]:
        rs = [r for r in p6_runs if r["dataset"] == ds and r["arm"] == arm]
        if not rs:
            continue
        bpb_m, bpb_s = mean_sd([r.get("test_bpb") for r in rs])
        vk_m, vk_s = mean_sd([r["test"].get("value_known_acc") for r in rs])
        ov_m, _ = mean_sd([r["test"].get("overall_top1_acc") for r in rs])
        st_m, st_s = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
        ss_m, ss_s = mean_sd([r["test"].get("structural_share") for r in rs])
        ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
        P6M[(ds, arm)] = dict(
            n=len(rs),
            bpb_mean=bpb_m,
            bpb_sd=bpb_s,
            vk_mean=vk_m,
            vk_sd=vk_s,
            overall_mean=ov_m,
            structural_mean=st_m,
            structural_sd=st_s,
            structural_share=ss_m,
            params=rs[0]["params"]["total_trainable_params"],
            epochs_mean=ep_m,
            epochs_sd=ep_s,
            canon=rs[0].get("canonical_status"),
            bpb_status=rs[0].get("test_bpb_status"),
        )

p6_stats = read_json(P6R / "PHASE6_REMEDIATION_RESULTS.json")
P6G = {
    (g.get("track"), g["dataset"], g["arm"], g.get("max_steps")): g
    for g in p6_stats["statistical_summary"]["new_remediation_gpu_groups"]
}
p6_fig1 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig1_Tokenizer_Compression_and_Vocab.csv")
p6_fig2 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig2_OOV_and_Roundtrip_Contracts.csv")
p6_cpu = pd.read_csv(P6R / "results" / "remediated_cpu_scaling.csv")

p7_runs = read_json(P7 / "results" / "phase7_lm_runs.json")["runs"]
P7M = {}
for arm in ["RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"]:
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        rs = [r for r in p7_runs if r["arm"] == arm and r["dataset"] == ds]
        ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
        bpb_m, bpb_s = mean_sd([r["test_bpb"] for r in rs])
        vk_m, vk_s = mean_sd([r["test"]["value_known_acc"] for r in rs])
        ov_m, _ = mean_sd([r["test"]["overall_top1_acc"] for r in rs])
        st_m, st_s = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
        ss_m, ss_s = mean_sd([r["test"].get("structural_share") for r in rs])
        P7M[(ds, arm)] = dict(
            n=len(rs),
            bpb_mean=bpb_m,
            bpb_sd=bpb_s,
            vk_mean=vk_m,
            vk_sd=vk_s,
            overall_mean=ov_m,
            structural_mean=st_m,
            structural_sd=st_s,
            structural_share=ss_m,
            params=rs[0]["params"]["total_params"],
            epochs_mean=ep_m,
            epochs_sd=ep_s,
            raw_canon=rs[0].get("canonical_status"),
        )
p7_rtf = pd.read_csv(P7 / "PHASE7_RTF_BASELINE_VS_IMPROVED.csv")
p7_nrtf = pd.read_csv(P7 / "PHASE7_NRTF_BASELINE_VS_IMPROVED.csv")

p8_bench = pd.read_csv(P8 / "PHASE8_BENCHMARK_RESULTS.csv")
p8_recon = pd.read_csv(P8 / "PHASE8_RECONSTRUCTION_RESULTS.csv")
p8_oov = pd.read_csv(P8 / "PHASE8_OOV_RESULTS.csv")
B8 = {(r["dataset"], r["arm"]): r for _, r in p8_bench.iterrows()}
R8 = {(r["dataset"], r["arm"]): r for _, r in p8_recon.iterrows()}
O8 = {(r["dataset"], r["arm"]): r for _, r in p8_oov.iterrows()}

p8_runs = read_json(P8 / "results" / "phase8_lm_bounded_runs.json")["runs"]
P8M = {}
for arm in ["RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"]:
    rs = [r for r in p8_runs if r["arm"] == arm]
    ds = rs[0]["dataset"]
    ep_m, ep_s = mean_sd([r["train_corpus_epochs"] for r in rs])
    bpb_m, bpb_s = mean_sd([r["test_bpb"] for r in rs])
    vk_m, vk_s = mean_sd([r["test"]["value_known_acc"] for r in rs])
    ov_m, _ = mean_sd([r["test"]["overall_top1_acc"] for r in rs])
    st_m, st_s = mean_sd([r["test"].get("structural_top1_acc") for r in rs])
    ss_m, ss_s = mean_sd([r["test"].get("structural_share") for r in rs])
    P8M[(ds, arm)] = dict(
        n=len(rs),
        bpb_mean=bpb_m,
        bpb_sd=bpb_s,
        vk_mean=vk_m,
        vk_sd=vk_s,
        overall_mean=ov_m,
        structural_mean=st_m,
        structural_sd=st_s,
        structural_share=ss_m,
        params=rs[0]["params"]["total_params"],
        epochs_mean=ep_m,
        epochs_sd=ep_s,
        raw_canon=rs[0].get("canonical_status"),
    )


def f1_val(ds, arm, col="tokens_per_utf8_byte"):
    row = p6_fig1[(p6_fig1["dataset"] == ds) & (p6_fig1["arm"] == arm)].iloc[0]
    return float(row[col])


def f2_val(ds, arm, col):
    row = p6_fig2[(p6_fig2["dataset"] == ds) & (p6_fig2["arm"] == arm)].iloc[0]
    return row[col]


def p7_int(df, ds, variant, col):
    row = df[(df["dataset"] == ds) & (df["variant"] == variant)].iloc[0]
    return float(row[col])


def cpu_val(ds, arm, mode, col):
    rows = p6_cpu[
        (p6_cpu["dataset"] == ds)
        & (p6_cpu["batch_size_docs"] == 500)
        & (p6_cpu["arm"] == arm)
        & (p6_cpu["mode"] == mode)
    ]
    if rows.empty:
        return NAN
    return float(rows.iloc[0][col])


def p6_f2_docs(ds, arm):
    return int(str(f2_val(ds, arm, "source_rt_json")).split(":")[1].strip(" }"))


P6_REF_NOTE = "P6 lossless reference baseline carried forward; not re-run in P8."
P8_ENC_COND = "P8 controlled (idle host, whole-test split, repeat=5)"
P6_CPU_COND = "P6 lossless reference (idle host, N=500 batch, repeat=10, single loop); different harness from P8"
P6_CPU_NA = "NOT MEASURED: P6 remediation CPU scaling covered GSM8K and CPython Stdlib only"
NONCANON_020 = "NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0; canonical rights NOT_VALIDATED (DEF-P7-01 raw label mis-tag corrected in Phase 10 annotation only)"
NONCANON_030 = "NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0; canonical rights NOT_VALIDATED"
NONCANON_010 = "NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0; canonical rights NOT_VALIDATED"

# ---------------------------------------------------------------------------
# MASTER COMPARISON
# ---------------------------------------------------------------------------
MASTER_COLS = [
    "comparison_id", "dataset", "dataset_label", "arm_id", "tokenizer_family",
    "version_label", "canonical_governance_status", "losslessness_class", "phase_scope",
    "vocab_size", "tokens_per_byte", "tokens_per_byte_phase_source",
    "encode_mb_s", "encode_sd_mb_s", "encode_condition",
    "decode_mb_s", "decode_sd_mb_s", "decode_mode", "decode_condition",
    "exact_byte_pct", "exact_byte_sha256_hits", "docs_tested", "recon_phase",
    "oov_pct", "fallback_pct",
    "p8_snapshot_json_bytes", "p8_encoded_stream_u32_bytes",
    "lm_phase", "lm_condition", "lm_split", "lm_n_seeds", "lm_status",
    "lm_bpb_mean", "lm_bpb_sd", "lm_total_params", "lm_train_corpus_epochs",
    "lm_value_known_acc_test_pct", "lm_value_known_acc_sd_pct",
    "lm_overall_top1_acc_pct", "lm_structural_top1_acc_pct", "lm_structural_share_pct",
    "source_refs", "notes",
]
master_rows = []


def add_master(**kw):
    row = {c: NAN for c in MASTER_COLS}
    row.update(kw)
    row["comparison_id"] = f"M{len(master_rows) + 1:02d}"
    master_rows.append(row)


def attach_lm(arm_id, ds, lm_phase, p6_arm=None):
    """Attach LM fields to the latest matching master row, with explicit gaps."""
    row = [r for r in reversed(master_rows) if r["arm_id"] == arm_id and r["dataset"] == ds][0]
    if lm_phase == "P6" and ds in P6_LM_DS:
        g = P6M[(ds, p6_arm)]
        lossy = p6_arm in ("RTF_FLAT", "NRTF_CLEANROOM")
        row.update(
            lm_phase="P6",
            lm_condition="P6 original 600-step LM re-evaluated (test split; n=5)",
            lm_split="test",
            lm_n_seeds=g["n"],
            lm_status=(
                "MEASURED LM (P6; lossy tokenizer so BPB NOT COMPARABLE)"
                if lossy
                else "MEASURED (P6 reference baseline carried into comparison)"
            ),
            lm_bpb_mean=NAN if lossy else g["bpb_mean"],
            lm_bpb_sd=NAN if lossy else g["bpb_sd"],
            lm_total_params=g["params"],
            lm_train_corpus_epochs=g["epochs_mean"],
            lm_value_known_acc_test_pct=g["vk_mean"] * 100,
            lm_value_known_acc_sd_pct=g["vk_sd"] * 100,
            lm_overall_top1_acc_pct=g["overall_mean"] * 100,
            lm_structural_top1_acc_pct=(
                g["structural_mean"] * 100 if not math.isnan(g["structural_mean"]) else NAN
            ),
            lm_structural_share_pct=g["structural_share"] * 100,
        )
    elif lm_phase == "P7" and ds in ("gsm8k_main", "cpython_stdlib"):
        g = P7M[(ds, arm_id)]
        row.update(
            lm_phase="P7",
            lm_condition="P7 LM run 600 steps (test split; n=3)",
            lm_split="test",
            lm_n_seeds=g["n"],
            lm_status="MEASURED (P7 lossless exact LM)",
            lm_bpb_mean=g["bpb_mean"],
            lm_bpb_sd=g["bpb_sd"],
            lm_total_params=g["params"],
            lm_train_corpus_epochs=g["epochs_mean"],
            lm_value_known_acc_test_pct=g["vk_mean"] * 100,
            lm_value_known_acc_sd_pct=g["vk_sd"] * 100,
            lm_overall_top1_acc_pct=g["overall_mean"] * 100,
            lm_structural_top1_acc_pct=g["structural_mean"] * 100,
            lm_structural_share_pct=g["structural_share"] * 100,
        )
    elif lm_phase == "P8" and ds == "cpython_stdlib":
        g = P8M[(ds, arm_id)]
        row.update(
            lm_phase="P8",
            lm_condition="P8 bounded LM run (CPython Stdlib only) 600 steps (test split; n=3)",
            lm_split="test",
            lm_n_seeds=g["n"],
            lm_status="MEASURED (P8 bounded CPython LM)",
            lm_bpb_mean=g["bpb_mean"],
            lm_bpb_sd=g["bpb_sd"],
            lm_total_params=g["params"],
            lm_train_corpus_epochs=g["epochs_mean"],
            lm_value_known_acc_test_pct=g["vk_mean"] * 100,
            lm_value_known_acc_sd_pct=g["vk_sd"] * 100,
            lm_overall_top1_acc_pct=g["overall_mean"] * 100,
            lm_structural_top1_acc_pct=g["structural_mean"] * 100,
            lm_structural_share_pct=g["structural_share"] * 100,
        )
    else:
        phase_txt = lm_phase if lm_phase in ("P6", "P7", "P8") else "NONE"
        reason = (
            f"No {phase_txt} LM run exists for dataset={ds} / arm={arm_id}; P6 LM covered GSM8K+CPython, "
            "P7 LM covered GSM8K+CPython, P8 LM covered CPython Stdlib only."
            if phase_txt != "NONE"
            else "No LM run exists for this diagnostic arm in any phase."
        )
        row.update(
            lm_phase="NOT_MEASURED",
            lm_condition=f"NOT MEASURED (expected coverage: {phase_txt})",
            lm_split="NOT MEASURED",
            lm_status="NOT MEASURED (" + reason + ")",
        )


def add_p6_ref(ds, arm_id, p6_arm, vocab, tokenizer_family, version_label, notes):
    g = P6M.get((ds, p6_arm))
    cpu_ok = g is not None
    add_master(
        dataset=ds,
        dataset_label=DS_LABEL[ds],
        arm_id=arm_id,
        tokenizer_family=tokenizer_family,
        version_label=version_label,
        canonical_governance_status="Lossless reference baseline",
        losslessness_class="lossless_byte_exact",
        phase_scope="P6 reference baseline carried forward",
        vocab_size=int(vocab),
        tokens_per_byte=f1_val(ds, p6_arm),
        tokens_per_byte_phase_source="P6 tokenizer benchmark test split (Fig1 CSV)",
        encode_mb_s=cpu_val(ds, p6_arm, "single_loop", "encode_mb_s") if cpu_ok else NAN,
        encode_sd_mb_s=NAN,
        encode_condition=P6_CPU_COND if cpu_ok else P6_CPU_NA,
        decode_mb_s=cpu_val(ds, p6_arm, "single_loop", "decode_mb_s") if cpu_ok else NAN,
        decode_sd_mb_s=NAN,
        decode_mode="lossless decode (P6 benchmark)" if cpu_ok else "lossless decode (P6 benchmark; NOT MEASURED throughput on MBPP)",
        decode_condition=P6_CPU_COND if cpu_ok else P6_CPU_NA,
        exact_byte_pct=float(f2_val(ds, p6_arm, "exact_source_roundtrip_pct")),
        exact_byte_sha256_hits=int(str(f2_val(ds, p6_arm, "source_rt_json")).split(":")[1].strip(" }")),
        docs_tested=p6_f2_docs(ds, p6_arm),
        recon_phase="P6 source round-trip contract (Fig2; 200 GSM8K/MBPP docs, 179 Stdlib docs)",
        oov_pct=float(f2_val(ds, p6_arm, "oov_pct")),
        fallback_pct=NAN,
        source_refs=(
            "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/figures/Source_Data/Fig1_Tokenizer_Compression_and_Vocab.csv; "
            "Fig2_OOV_and_Roundtrip_Contracts.csv; "
            "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json; "
            "results/remediated_cpu_scaling.csv"
        ),
        notes=notes,
    )
    attach_lm(arm_id, ds, "P6", p6_arm=p6_arm)


# 1. BYTE_260 (P6 lossless reference)
for ds in DS:
    add_p6_ref(
        ds, "BYTE_260", "BYTE_260", f1_val(ds, "BYTE_260", "vocab_size"), "BYTE", "BYTE_260",
        P6_REF_NOTE + " Native lossless byte baseline; no fallback token share reported. "
        "P6 round-trip contract tested 200/179/200 docs (Fig2), not the full P8 test split. "
        "LM/CPU: " + ("P6 GSM8K+CPython remediation outputs." if ds in P6_LM_DS else
                      "NOT MEASURED on MBPP (P6 LM and CPU scaling covered GSM8K+CPython only)."),
    )

# 2. BPE_2K (P6 lossless reference)
for ds in DS:
    add_p6_ref(
        ds, "BPE_2K", "BPE_2K", f1_val(ds, "BPE_2K", "vocab_size"), "BPE", "BPE_2K",
        P6_REF_NOTE + " MBPP vocab is 1880 (pruned from 2048); GSM8K/CPython vocab 2048. "
        "Single-loop Python throughput shown; P6 Rust batch mode measured separately (8.49 MB/s GSM8K, 10.01 MB/s Stdlib encode). "
        "P6 round-trip contract tested 200/179/200 docs (Fig2), not the full P8 test split. "
        "LM/CPU: " + ("P6 GSM8K+CPython remediation outputs." if ds in P6_LM_DS else
                      "NOT MEASURED on MBPP (P6 LM and CPU scaling covered GSM8K+CPython only)."),
    )

# 3. BPE_2K_CAP_7M (P6 E3 total-parameter-matched control, GSM8K only)
g3 = P6G[("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)]
add_master(
    dataset="gsm8k_main",
    dataset_label=DS_LABEL["gsm8k_main"],
    arm_id="BPE_2K_CAP_7M",
    tokenizer_family="BPE",
    version_label="BPE_2K_CAP_7M (600 steps, total-parameter-matched control; architecture not matched)",
    canonical_governance_status="P6 total-parameter-matched BPE control (~7.11M params; architecture not matched)",
    losslessness_class="lossless_byte_exact",
    phase_scope="P6 Track E3 total-parameter-matched control (architecture not matched)",
    vocab_size=int(f1_val("gsm8k_main", "BPE_2K", "vocab_size")),
    tokens_per_byte=float(B8[("gsm8k_main", "BPE_2K_CAP_7M")]["tokens_per_byte"]) if ("gsm8k_main", "BPE_2K_CAP_7M") in B8 else f1_val("gsm8k_main", "BPE_2K"),
    tokens_per_byte_phase_source="BPE_2K tokenizer (P6 Fig1; E3 varies model capacity, not tokenizer)",
    encode_mb_s=cpu_val("gsm8k_main", "BPE_2K", "single_loop", "encode_mb_s"),
    encode_sd_mb_s=NAN,
    encode_condition=P6_CPU_COND + "; same BPE_2K tokenizer",
    decode_mb_s=cpu_val("gsm8k_main", "BPE_2K", "single_loop", "decode_mb_s"),
    decode_sd_mb_s=NAN,
    decode_mode="lossless decode (P6 benchmark)",
    decode_condition=P6_CPU_COND + "; same BPE_2K tokenizer",
    exact_byte_pct=float(f2_val("gsm8k_main", "BPE_2K", "exact_source_roundtrip_pct")),
    exact_byte_sha256_hits=p6_f2_docs("gsm8k_main", "BPE_2K"),
    docs_tested=p6_f2_docs("gsm8k_main", "BPE_2K"),
    recon_phase="P6 source round-trip contract (Fig2; BPE_2K tokenizer)",
    oov_pct=float(f2_val("gsm8k_main", "BPE_2K", "oov_pct")),
    fallback_pct=NAN,
    lm_phase="P6 Track E3",
    lm_condition="P6 Track E3 600-step total-parameter-matched LM (test split; n=3; architecture not matched)",
    lm_split="test",
    lm_n_seeds=g3["overall_top1_acc"]["n"],
    lm_status="MEASURED (P6 total-parameter-matched control; 600 steps; architecture not matched)",
    lm_bpb_mean=g3["test_bpb"]["mean"],
    lm_bpb_sd=g3["test_bpb"]["sd"],
    lm_total_params=g3["params"]["total_params"],
    lm_train_corpus_epochs=g3["train_corpus_epochs_mean"],
    lm_value_known_acc_test_pct=g3["value_known_acc"]["mean"] * 100,
    lm_value_known_acc_sd_pct=g3["value_known_acc"]["sd"] * 100,
    lm_overall_top1_acc_pct=g3["overall_top1_acc"]["mean"] * 100,
    lm_structural_top1_acc_pct=NAN,
    lm_structural_share_pct=0.0,
    source_refs="TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json (statistical_summary.new_remediation_gpu_groups: E3/gsm8k_main/BPE_2K_CAP_7M/600)",
    notes="Total-parameter-matched BPE control for E3 contrast, not a new tokenizer version and NOT an "
    "architecture-matched control: E3 d_model=320/n_layers=5/ffn=1344 (shared core 6,452,480; embedding/head 655,360) "
    "vs baseline shared core 3,225,088. Tokenizer metrics are those of lossless BPE_2K; LM has 7,107,840 params, "
    "600 steps n=3, exposure 2.463 epochs vs RTF_FLAT 1.702 epochs. See PHASE10_BPB_COMPARISON.csv for both "
    "600-step and 484-step E3 cells and P6 RTF_FLAT lossy comparator.",
)
# top-level attach overwritten above; E3 field values come straight from group summary.
# Fix BPE_2K_CAP_7M tokens_per_byte source if not in P8 benchmark (already falls back to Fig1).


def add_p8_arm(
    ds, arm_id, p8arm, tokenizer_family, version_label, governance, losslessness,
    phase_scope, tokb, tokb_src, decode_note, lm_phase, p6_arm=None,
):
    b, r, o = B8[(ds, p8arm)], R8[(ds, p8arm)], O8[(ds, p8arm)]
    add_master(
        dataset=ds,
        dataset_label=DS_LABEL[ds],
        arm_id=arm_id,
        tokenizer_family=tokenizer_family,
        version_label=version_label,
        canonical_governance_status=governance,
        losslessness_class=losslessness,
        phase_scope=phase_scope,
        vocab_size=int(b["vocab_size"]),
        tokens_per_byte=tokb,
        tokens_per_byte_phase_source=tokb_src,
        encode_mb_s=float(b["enc_mean_mb_s"]),
        encode_sd_mb_s=float(b["enc_sd_mb_s"]),
        encode_condition=P8_ENC_COND if losslessness == "lossless_byte_exact" else P8_ENC_COND + " (legacy lossy design)",
        decode_mb_s=float(b["dec_mean_mb_s"]),
        decode_sd_mb_s=float(b["dec_sd_mb_s"]),
        decode_mode=str(b["decode_bench_mode"]),
        decode_condition=(
            P8_ENC_COND + "; raw byte-exact decode"
            if losslessness == "lossless_byte_exact"
            else P8_ENC_COND + "; legacy string/symbol decode; NOT comparable to lossless decode"
        ),
        exact_byte_pct=float(r["exact_byte_pct"]),
        exact_byte_sha256_hits=int(r["exact_byte_sha256_hits"]),
        docs_tested=int(r["docs_tested"]),
        recon_phase="P8 benchmark whole held-out test splits (SHA-256 byte parity)",
        oov_pct=float(o["oov_pct"]),
        fallback_pct=float(o["fallback_pct"]),
        p8_snapshot_json_bytes=int(b["snapshot_json_bytes"]),
        p8_encoded_stream_u32_bytes=int(b["encoded_stream_u32_bytes"]),
        source_refs=(
            "TBAF_PHASE8_FINAL_CLOSURE_001/PHASE8_BENCHMARK_RESULTS.csv; "
            "PHASE8_RECONSTRUCTION_RESULTS.csv; PHASE8_OOV_RESULTS.csv"
        ),
        notes=decode_note,
    )
    attach_lm(arm_id, ds, lm_phase, p6_arm=p6_arm)


for ds in DS:
    # RTF 0.2.1 legacy (P6 RTF_FLAT baseline / P8 legacy re-benchmark)
    add_p8_arm(
        ds, "RTF_0_2_1_ORIG", "RTF_0_2_1_orig", "RTF",
        "RTF 0.2.1 (P6 RTF_FLAT baseline / P8 legacy re-benchmark)",
        "Canonical RTF 0.2.1 preserved untouched (legacy lossy version)",
        "lossy_legacy_0pct_byte_exact",
        "P6 baseline (tok/B, LM) + P8 legacy re-benchmark",
        f1_val(ds, "RTF_FLAT"), "P6 Fig1 tokenizer benchmark test split",
        "Legacy lossy version; P8 exact byte parity 0%; P8 vocab 15107/62759/1303 vs P6 Fig1 15108/62760/1304 "
        "(+1 bookkeeping offset). P8 benchmark tok/B 0.5672/0.2598/0.5887 agrees with P6 Fig1. P6 LM only on GSM8K/CPython; lossy BPB NOT COMPARABLE.",
        "P6", p6_arm="RTF_FLAT",
    )

    # RTF 0.3.0 exact
    add_p8_arm(
        ds, "RTF_0_3_0_EXACT", "RTF_0_3_0_exact", "RTF", "RTF 0.3.0 exact",
        "P7 improved candidate (baseline RTF 0.2.1 preserved)",
        "lossless_byte_exact",
        "P7 intrinsic + P7 LM; P8 controlled re-benchmark of P7 version",
        p7_int(p7_rtf, ds, "RTF_0_3_0_exact_ws", "tokens_per_utf8_byte"),
        "P7 intrinsic test split (P8 re-benchmark agrees to 4 dp)",
        "P8 re-benchmark of P7 version; 100% byte-exact via raw_byte_decode; P7 original timing condition is NOT mixed into P8 comparisons. P7 LM only on GSM8K/CPython.",
        "P7",
    )

    # RTF 0.4.0 exact
    add_p8_arm(
        ds, "RTF_0_4_0_EXACT", "RTF_0_4_0_exact", "RTF", "RTF 0.4.0 exact",
        "RTF_V0_4_0_CANDIDATE (P8 validated engineering candidate)",
        "lossless_byte_exact", "P8 benchmark + P8 bounded LM (CPython only)",
        float(B8[(ds, "RTF_0_4_0_exact")]["tokens_per_byte"]),
        "P8 benchmark test split (idle, repeat=5)",
        "P8 current exact RTF candidate; lossless byte-exact via raw_byte_decode. P8 LM only CPython Stdlib (n=3, 600 steps).",
        "P8",
    )

    # RTF 0.4.0 struct_bf diagnostic (lossy)
    add_p8_arm(
        ds, "RTF_0_4_0_STRUCT_BF", "RTF_0_4_0_struct_bf", "RTF", "RTF 0.4.0 struct_bf (diagnostic)",
        "Diagnostic arm only (lossy structural-backoff; not a release candidate)",
        "lossy_diagnostic_0pct_byte_exact", "P8 benchmark diagnostic only",
        float(B8[(ds, "RTF_0_4_0_struct_bf")]["tokens_per_byte"]),
        "P8 benchmark test split (idle, repeat=5)",
        "Structural-backoff diagnostic arm; exact byte parity 0%; NOT lossless and NOT eligible for BPB claims. "
        "OOV 0% only via lossy legacy fallback (fallback_pct recorded separately). No LM run.",
        "NONE",
    )

    # NRTF 0.1.0 legacy prototype (P6 NRTF_CLEANROOM baseline / P8 legacy re-benchmark)
    add_p8_arm(
        ds, "NRTF_0_1_0_PROTO", "NRTF_0_1_0_proto", "NRTF",
        "NRTF 0.1.0* (P6 NRTF_CLEANROOM baseline / P8 legacy re-benchmark)",
        NONCANON_010, "lossy_legacy_0pct_byte_exact",
        "P6 baseline (tok/B, LM) + P8 legacy re-benchmark",
        f1_val(ds, "NRTF_CLEANROOM"), "P6 Fig1 tokenizer benchmark test split",
        "Legacy lossy internal prototype; P8 exact byte parity 0%; P8 vocab matches P6 Fig1 (47112/142042/2433). "
        "P6 LM covered GSM8K/CPython only; lossy BPB NOT COMPARABLE. NRTF non-canonical.",
        "P6", p6_arm="NRTF_CLEANROOM",
    )

    # NRTF 0.2.0 exact prototype
    add_p8_arm(
        ds, "NRTF_0_2_0_EXACT", "NRTF_0_2_0_proto", "NRTF", "NRTF 0.2.0* exact",
        NONCANON_020, "lossless_byte_exact",
        "P7 intrinsic + P7 LM; P8 controlled re-benchmark of P7 prototype",
        p7_int(p7_nrtf, ds, "NRTF_0_2_0_exact_proto", "tokens_per_utf8_byte"),
        "P7 intrinsic test split (P8 re-benchmark agrees to 4 dp)",
        "P8 re-benchmark of P7 exact prototype; 100% byte-exact via raw_byte_decode. Raw P7 LM JSON canonical_status is "
        "mis-tagged RTF_V0_3_0_CANDIDATE for this NRTF arm (DEF-P7-01); governance annotation here is Phase 10 presentation only. "
        "P7 LM only on GSM8K/CPython. NRTF non-canonical.",
        "P7",
    )

    # NRTF 0.3.0 exact prototype
    add_p8_arm(
        ds, "NRTF_0_3_0_EXACT", "NRTF_0_3_0_proto", "NRTF", "NRTF 0.3.0* exact",
        NONCANON_030, "lossless_byte_exact",
        "P8 benchmark + P8 bounded LM (CPython only)",
        float(B8[(ds, "NRTF_0_3_0_proto")]["tokens_per_byte"]),
        "P8 benchmark test split (idle, repeat=5)",
        "NRTF non-canonical internal prototype; canonical rights NOT_VALIDATED; 100% byte-exact via raw_byte_decode. "
        "P8 LM only CPython Stdlib (n=3, 600 steps).",
        "P8",
    )

master = pd.DataFrame(master_rows, columns=MASTER_COLS)
master.to_csv(OUT / "PHASE10_MASTER_COMPARISON.csv", index=False, encoding="utf-8")
print(f"Wrote PHASE10_MASTER_COMPARISON.csv: {len(master)} rows, {len(master.columns)} cols")
print("Master rows per arm:", master.groupby("arm_id").size().to_dict())

# ---------------------------------------------------------------------------
# BPB COMPARISON
# ---------------------------------------------------------------------------
BPB_COLS = [
    "comparison_id", "dataset", "dataset_label", "arm_id", "tokenizer_family",
    "version_label", "phase", "canonical_governance_status", "provenance_type",
    "lm_condition", "n_seeds", "steps", "total_params", "train_corpus_epochs",
    "tokens_per_byte", "bpb_status", "bpb_mean", "bpb_sd",
    "value_known_acc_test_pct", "value_known_acc_sd_pct", "overall_top1_acc_pct",
    "structural_top1_acc_pct", "structural_share_pct",
    "naive_within_dataset_rank", "naive_rank_scope", "naive_rank_warning",
    "matched_budget_status", "notes", "source_ref",
]
bpb_rows = []
RANK_WARN = (
    "Descriptive ordering only; rows differ in phase, params, epochs, steps and compute. NOT a fair tokenizer ranking. "
    "These measurements are not a fully matched-budget, equal-exposure comparison. Numerical ranking does not establish tokenizer superiority."
)
RANK_SCOPE = "Headline measured cells on the same dataset in Fig02 (diagnostic ordering only)"


def add_bpb(**kw):
    row = {c: NAN for c in BPB_COLS}
    row.update(kw)
    row["comparison_id"] = f"B{len(bpb_rows) + 1:02d}"
    bpb_rows.append(row)


P6_SRC = "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/results/remediated_50run_eval.json"
P7_SRC = "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/results/phase7_lm_runs.json"
P8_SRC = "TBAF_PHASE8_FINAL_CLOSURE_001/results/phase8_lm_bounded_runs.json"
P6G_SRC = "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_RESULTS.json"

HEADLINE_ARMS = [
    ("BYTE_260", "BYTE", "BYTE_260", "P6", "P6_reference_baseline", "Lossless reference baseline",
     "P6 original 600-step LM re-evaluated (test split; n=5)",
     "MEASURED",
     "P6 lossless baseline carried forward; NOT a Phase 8 joint re-run; epochs/steps/params differ from all other rows.",
     P6_SRC),
    ("BPE_2K", "BPE", "BPE_2K", "P6", "P6_reference_baseline", "Lossless reference baseline",
     "P6 original 600-step LM re-evaluated (test split; n=5)",
     "MEASURED",
     "P6 lossless baseline carried forward; NOT a Phase 8 joint re-run; epochs/steps/params differ from all other rows.",
     P6_SRC),
    ("RTF_0_3_0_EXACT", "RTF", "RTF 0.3.0 exact", "P7", "P7_measured_LM", "P7 improved candidate",
     "P7 LM run 600 steps (test split; n=3); P7 LM RTF tokenizer fit used split_subwords=False, distinct from the intrinsic/P8 RTF_0_3_0_exact_ws fit (split_subwords=True)",
     "MEASURED",
     "AUDIT FINDING: P7 RTF LM run constructed RTFTokenizerV3(..., split_subwords=False) with vocab 11,996 (GSM8K) / 29,629 (CPython), whereas P7 intrinsic and P8 benchmark RTF_0_3_0_exact_ws use split_subwords=True with vocab 12,002 / 21,706. The tokens_per_byte column here is the intrinsic exact_ws (split_subwords=True) rate, NOT the P7 LM tokenizer fit rate; CPython scored tokens 1,547,892 (LM fit) vs 1,466,002 (P8 benchmark exact_ws). Values are test-split means used in P7 reports; validation split differs (see fairness audit). No rescoring performed in Phase 10.",
     P7_SRC),
    ("RTF_0_4_0_EXACT", "RTF", "RTF 0.4.0 exact", "P8", "P8_measured_LM", "RTF_V0_4_0_CANDIDATE",
     "P8 bounded LM run (CPython Stdlib only) 600 steps (test split; n=3)",
     "MEASURED",
     "P8 current exact candidate; bounded CPython-only LM check (higher params and epochs than P7 RTF).",
     P8_SRC),
    ("NRTF_0_2_0_EXACT", "NRTF", "NRTF 0.2.0* exact", "P7", "P7_measured_LM", NONCANON_020,
     "P7 LM run 600 steps (test split; n=3)",
     "MEASURED",
     "Non-canonical internal prototype; raw P7 JSON label mis-tag DEF-P7-01 corrected in Phase 10 annotation only; validation split differs.",
     P7_SRC),
    ("NRTF_0_3_0_EXACT", "NRTF", "NRTF 0.3.0* exact", "P8", "P8_measured_LM", NONCANON_030,
     "P8 bounded LM run (CPython Stdlib only) 600 steps (test split; n=3)",
     "MEASURED",
     "Non-canonical internal prototype; canonical rights NOT_VALIDATED; bounded CPython-only LM check.",
     P8_SRC),
]

for ds in DS:
    for arm_id, fam, vlabel, phase, prov, gov, cond, status, notes, src in HEADLINE_ARMS:
        measured = (
            (phase == "P6" and ds in P6_LM_DS and arm_id in ("BYTE_260", "BPE_2K"))
            or (phase == "P7" and ds in ("gsm8k_main", "cpython_stdlib"))
            or (phase == "P8" and ds == "cpython_stdlib")
        )
        if not measured:
            if phase == "P8" and ds == "gsm8k_main":
                nm_note = "Explicit NOT MEASURED cell; do not impute or carry over another phase/version. P8 bounded LM covered CPython Stdlib only."
            elif ds == "mbpp_sanitized":
                nm_note = "Explicit NOT MEASURED cell; no LM run exists on MBPP in any phase (P6/P7/P8 LM covered GSM8K and/or CPython Stdlib only)."
            else:
                nm_note = "Explicit NOT MEASURED cell; no LM run exists for this (dataset, arm, phase) combination in P6/P7/P8 evidence."
            add_bpb(
                dataset=ds, dataset_label=DS_LABEL[ds], arm_id=arm_id, tokenizer_family=fam,
                version_label=vlabel, phase=phase, canonical_governance_status=gov,
                provenance_type="NOT_MEASURED",
                lm_condition=(
                    f"NOT MEASURED: expected {phase} condition ({cond}); no run exists for dataset={ds} / arm={arm_id}"
                ),
                bpb_status="NOT_MEASURED",
                naive_rank_scope="", matched_budget_status="NOT_AVAILABLE (cell not measured)",
                notes=nm_note,
                source_ref=(
                    f"{P6_SRC}; {P6G_SRC}; {P7_SRC}; {P8_SRC} "
                    "(absence checked in P6 remediated_50run_eval.json / PHASE6_REMEDIATION_RESULTS.json, "
                    "P7 phase7_lm_runs.json, P8 phase8_lm_bounded_runs.json; P8 LM scope = CPython Stdlib only)"
                ),
            )
            continue
        if phase == "P6":
            g = P6M[(ds, arm_id)]
            n, params, epochs = g["n"], g["params"], g["epochs_mean"]
            bpb_m, bpb_s = g["bpb_mean"], g["bpb_sd"]
            vk, vksd = g["vk_mean"] * 100, g["vk_sd"] * 100
            ov = g["overall_mean"] * 100
            st = g["structural_mean"] * 100 if not math.isnan(g["structural_mean"]) else NAN
            ss = 0.0
            steps = 600
            tokb = f1_val(ds, arm_id)
        elif phase == "P7":
            g = P7M[(ds, arm_id)]
            n, params, epochs = g["n"], g["params"], g["epochs_mean"]
            bpb_m, bpb_s = g["bpb_mean"], g["bpb_sd"]
            vk, vksd = g["vk_mean"] * 100, g["vk_sd"] * 100
            ov = g["overall_mean"] * 100
            st, ss = g["structural_mean"] * 100, g["structural_share"] * 100
            steps = 600
            tokb = p7_int(
                p7_rtf if fam == "RTF" else p7_nrtf, ds,
                "RTF_0_3_0_exact_ws" if fam == "RTF" else "NRTF_0_2_0_exact_proto",
                "tokens_per_utf8_byte",
            )
        else:
            g = P8M[(ds, arm_id)]
            n, params, epochs = g["n"], g["params"], g["epochs_mean"]
            bpb_m, bpb_s = g["bpb_mean"], g["bpb_sd"]
            vk, vksd = g["vk_mean"] * 100, g["vk_sd"] * 100
            ov = g["overall_mean"] * 100
            st, ss = g["structural_mean"] * 100, g["structural_share"] * 100
            steps = 600
            tokb = float(B8[(ds, "RTF_0_4_0_exact" if fam == "RTF" else "NRTF_0_3_0_proto")]["tokens_per_byte"])
        matched = "NOT_MATCHED_ACROSS_PHASES (different phase, params, epochs and/or steps)"
        if ds == "cpython_stdlib" and arm_id in (
            "BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT",
            "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT",
        ):
            matched = "UNMATCHED_BUDGETS: all 600 steps, but params 3.29M-13.08M and epochs 0.55-1.62 differ across rows"
        if ds == "gsm8k_main" and arm_id in ("BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "NRTF_0_2_0_EXACT"):
            matched = "PARTIAL_EPOCH_CONTROL_ONLY (all 600 steps; epochs 1.08-2.47 and params 3.29M-6.30M differ)"
        add_bpb(
            dataset=ds, dataset_label=DS_LABEL[ds], arm_id=arm_id, tokenizer_family=fam,
            version_label=vlabel, phase=phase, canonical_governance_status=gov,
            provenance_type=prov, lm_condition=cond, n_seeds=n, steps=steps,
            total_params=params, train_corpus_epochs=epochs, tokens_per_byte=tokb,
            bpb_status="MEASURED", bpb_mean=bpb_m, bpb_sd=bpb_s,
            value_known_acc_test_pct=vk, value_known_acc_sd_pct=vksd,
            overall_top1_acc_pct=ov, structural_top1_acc_pct=st, structural_share_pct=ss,
            naive_rank_scope=RANK_SCOPE, naive_rank_warning=RANK_WARN,
            matched_budget_status=matched, notes=notes, source_ref=src,
        )

# P6 lossy arms (BPB NOT COMPARABLE) for GSM8K and CPython Stdlib
for ds in P6_LM_DS:
    for arm_id, fam, vlabel, gov, src, notes in [
        ("RTF_FLAT", "RTF", "RTF 0.2.1 (P6 RTF_FLAT)", "Canonical RTF 0.2.1 preserved untouched (legacy lossy version)", P6_SRC,
         "Lossy RTF 0.2.1 tokenizer: whitespace dropped and <unk> present, so byte-level BPB is NOT COMPARABLE. Structural-tag inflation applies to overall accuracy."),
        ("NRTF_CLEANROOM", "NRTF", "NRTF 0.1.0* (P6 NRTF_CLEANROOM)", NONCANON_010, P6_SRC,
         "Lossy NRTF 0.1.0* prototype: exact source round-trip 0% and severe OOV, so byte-level BPB is NOT COMPARABLE."),
    ]:
        g = P6M[(ds, arm_id)]
        f1_arm = arm_id if arm_id == "RTF_FLAT" else "NRTF_CLEANROOM"
        add_bpb(
            dataset=ds, dataset_label=DS_LABEL[ds], arm_id=arm_id, tokenizer_family=fam,
            version_label=vlabel, phase="P6", canonical_governance_status=gov,
            provenance_type="P6_original_lossy_baseline",
            lm_condition="P6 original 600-step LM re-evaluated (test split; n=5)",
            n_seeds=g["n"], steps=600, total_params=g["params"],
            train_corpus_epochs=g["epochs_mean"], tokens_per_byte=f1_val(ds, f1_arm),
            bpb_status="NOT_COMPARABLE_LOSSY", bpb_mean=NAN, bpb_sd=NAN,
            value_known_acc_test_pct=g["vk_mean"] * 100, value_known_acc_sd_pct=g["vk_sd"] * 100,
            overall_top1_acc_pct=g["overall_mean"] * 100,
            structural_top1_acc_pct=(
                g["structural_mean"] * 100 if not math.isnan(g["structural_mean"]) else NAN
            ),
            structural_share_pct=g["structural_share"] * 100,
            naive_rank_scope="", matched_budget_status="NOT_COMPARABLE (lossy tokenizer; BPB undefined)",
            notes=notes, source_ref=src,
        )

# P6 Track E2 equal-exposure rows (GSM8K) and E3 total-parameter-matched rows
E2_STEPS = {"BYTE_260": 1104, "BPE_2K": 484, "RTF_FLAT": 701, "NRTF_CLEANROOM": 421}
E2_WARMUP = {a: max(10, int(0.1 * s)) for a, s in E2_STEPS.items()}
# Raw E2 per-run structural share (runs/R_E2_gsm8k_main__<arm>__ep2__*/result.json):
# RTF_FLAT 0.4995383060204895 (all seeds); BYTE/BPE/NRTF 0.0.
E2_STRUCT_SHARE_PCT = {
    "BYTE_260": 0.0,
    "BPE_2K": 0.0,
    "RTF_FLAT": 0.4995383060204895 * 100.0,
    "NRTF_CLEANROOM": 0.0,
}
for arm, fam, label, f1_arm, notes in [
    ("BYTE_260", "BYTE", "BYTE_260 (E2 ~2.0 epochs)", "BYTE_260",
     f"Equal-exposure context row: 1,104 steps, ~1.99 epochs, 3.29M params; lossless BPB comparable in principle but different epoch budget than 600-step rows. Schedule confound: warmup {E2_WARMUP['BYTE_260']} steps and cosine horizon 1,104 differ from the other E2 arms (484/701/421) - E2 matches epochs/token exposure, NOT optimizer updates, warmup or LR schedule."),
    ("BPE_2K", "BPE", "BPE_2K (E2 ~2.0 epochs)", "BPE_2K",
     f"Equal-exposure context row: 484 steps, ~1.99 epochs, 3.75M params; lossless BPB comparable in principle but different epoch budget than 600-step rows. Schedule confound: warmup {E2_WARMUP['BPE_2K']} steps and cosine horizon 484 differ from the other E2 arms (1,104/701/421) - E2 matches epochs/token exposure, NOT optimizer updates, warmup or LR schedule."),
    ("RTF_FLAT", "RTF", "RTF_FLAT (E2 ~2.0 epochs, 701 steps)", "RTF_FLAT",
     f"Lossy RTF 0.2.1 under equal ~2.0-epoch exposure: 701 steps, 7.09M params, value-known acc 33.68% (n=3). BPB NOT COMPARABLE. Schedule confound: warmup {E2_WARMUP['RTF_FLAT']} steps and cosine horizon 701 differ from the other E2 arms (1,104/484/421)."),
    ("NRTF_CLEANROOM", "NRTF", "NRTF_CLEANROOM (E2 ~2.0 epochs, 421 steps)", "NRTF_CLEANROOM",
     f"Lossy NRTF 0.1.0* under equal ~2.0-epoch exposure: 421 steps, 15.29M params, value-known acc 20.38% (n=3). BPB NOT COMPARABLE. Schedule confound: warmup {E2_WARMUP['NRTF_CLEANROOM']} steps and cosine horizon 421 differ from the other E2 arms (1,104/484/701)."),
]:
    g = P6G[("E2", "gsm8k_main", arm, E2_STEPS[arm])]
    lossy = arm in ("RTF_FLAT", "NRTF_CLEANROOM")
    st = g.get("structural_top1_acc") or {}
    add_bpb(
        dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"], arm_id=arm, tokenizer_family=fam,
        version_label=label, phase="P6 Track E2",
        canonical_governance_status=(
            NONCANON_010 if arm == "NRTF_CLEANROOM"
            else ("Canonical RTF 0.2.1 preserved untouched (legacy lossy version)" if arm == "RTF_FLAT"
                  else "Lossless reference baseline")
        ),
        provenance_type="P6_E2_equal_exposure_control",
        lm_condition=(
            f"P6 Track E2 equal-exposure run ({int(g['max_steps'])} steps, warmup {E2_WARMUP[arm]}, ~2.0 epochs, n=3; test split); "
            "matches epochs/token exposure, NOT optimizer steps, warmup or LR schedule"
        ),
        n_seeds=g["overall_top1_acc"]["n"], steps=int(g["max_steps"]), total_params=g["params"]["total_params"],
        train_corpus_epochs=g["train_corpus_epochs_mean"], tokens_per_byte=f1_val("gsm8k_main", f1_arm),
        bpb_status=("NOT_COMPARABLE_LOSSY" if lossy else "MEASURED"),
        bpb_mean=(NAN if lossy else g["test_bpb"]["mean"]), bpb_sd=(NAN if lossy else g["test_bpb"]["sd"]),
        value_known_acc_test_pct=g["value_known_acc"]["mean"] * 100,
        value_known_acc_sd_pct=g["value_known_acc"]["sd"] * 100,
        overall_top1_acc_pct=g["overall_top1_acc"]["mean"] * 100,
        structural_top1_acc_pct=((st.get("mean") or NAN) * 100 if isinstance(st, dict) and st.get("mean") is not None else NAN),
        structural_share_pct=E2_STRUCT_SHARE_PCT[arm],
        naive_rank_scope="",
        matched_budget_status=(
            "EQUAL_EPOCH_CONTROL (~2.0 epochs) but steps, warmup, LR schedule and total params differ across arms"
        ),
        notes=notes, source_ref=P6G_SRC + "; E2 structural share also verified against runs/R_E2_gsm8k_main__*__ep2__*/result.json",
    )

for steps in (600, 484):
    g = P6G[("E3", "gsm8k_main", "BPE_2K_CAP_7M", steps)]
    add_bpb(
        dataset="gsm8k_main", dataset_label=DS_LABEL["gsm8k_main"], arm_id="BPE_2K_CAP_7M", tokenizer_family="BPE",
        version_label=f"BPE_2K_CAP_7M ({steps} steps)", phase="P6 Track E3",
        canonical_governance_status="P6 total-parameter-matched BPE control (~7.11M params; architecture not matched)",
        provenance_type="P6_E3_total_parameter_matched_control",
        lm_condition=(
            f"P6 Track E3 total-parameter-matched control ({steps} steps, n=3; test split); "
            "architecture not matched (E3 d_model=320, n_layers=5, ffn=1344; shared core 6,452,480 vs baseline 3,225,088)"
        ),
        n_seeds=g["overall_top1_acc"]["n"], steps=steps, total_params=g["params"]["total_params"],
        train_corpus_epochs=g["train_corpus_epochs_mean"], tokens_per_byte=f1_val("gsm8k_main", "BPE_2K"),
        bpb_status="MEASURED", bpb_mean=g["test_bpb"]["mean"], bpb_sd=g["test_bpb"]["sd"],
        value_known_acc_test_pct=g["value_known_acc"]["mean"] * 100,
        value_known_acc_sd_pct=g["value_known_acc"]["sd"] * 100,
        overall_top1_acc_pct=g["overall_top1_acc"]["mean"] * 100,
        structural_top1_acc_pct=NAN, structural_share_pct=0.0,
        naive_rank_scope="",
        matched_budget_status=(
            "TOTAL_PARAMETER_MATCHED_ONLY vs P6 RTF_FLAT 600 steps (7.09M); architecture, exposure and n differ; lossy RTF has no BPB"
            if steps == 600
            else "TOTAL_PARAMETER_MATCHED (~7.11M) but NOT step-matched to 600-step rows; architecture not matched"
        ),
        notes=(
            "Primary total-parameter-matched comparator (steps matched; architecture/exposure/n differ; no equivalence test): "
            "31.87% value-known acc vs P6 RTF_FLAT 600-step 31.91% (near tie; cannot be attributed to tokenizer family); "
            "lossless BPB 1.7898 (only BPE has valid lossless BPB in this pair)."
            if steps == 600
            else "Equal-epoch context (~1.99 ep); value-known acc 29.69%; lossless BPB 1.8749; architecture not matched."
        ),
        source_ref=P6G_SRC,
    )

bpb = pd.DataFrame(bpb_rows, columns=BPB_COLS)

# Naive within-dataset ranks over headline measured cells only (diagnostic; explicitly warned)
for ds in DS:
    mask = (
        (bpb["dataset"] == ds)
        & (bpb["provenance_type"].isin(["P6_reference_baseline", "P7_measured_LM", "P8_measured_LM"]))
        & (bpb["bpb_status"] == "MEASURED")
    )
    sub = bpb[mask].sort_values("bpb_mean")
    for rank, idx in enumerate(sub.index, start=1):
        bpb.loc[idx, "naive_within_dataset_rank"] = rank

bpb.to_csv(OUT / "PHASE10_BPB_COMPARISON.csv", index=False, encoding="utf-8")
print(f"Wrote PHASE10_BPB_COMPARISON.csv: {len(bpb)} rows, {len(bpb.columns)} cols")
print("BPB status counts:", bpb["bpb_status"].value_counts().to_dict())
