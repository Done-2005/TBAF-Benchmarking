"""Independent checks for PHASE10_MASTER_COMPARISON.csv and PHASE10_BPB_COMPARISON.csv."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

WS = Path(r"<workspace>")
OUT = WS / "RTF_Comparison_Charts_and_Research_Validation" / "PHASE10_COMPREHENSIVE_COMPARISON"
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P6R = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"

master = pd.read_csv(OUT / "PHASE10_MASTER_COMPARISON.csv")
bpb = pd.read_csv(OUT / "PHASE10_BPB_COMPARISON.csv")
fig2 = pd.read_csv(OUT / "Source_Data" / "Fig02_Master_BPB_Comparison.csv")
f1 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig1_Tokenizer_Compression_and_Vocab.csv")
f2 = pd.read_csv(P6 / "figures" / "Source_Data" / "Fig2_OOV_and_Roundtrip_Contracts.csv")
bench8 = pd.read_csv(P8 / "PHASE8_BENCHMARK_RESULTS.csv")
recon8 = pd.read_csv(P8 / "PHASE8_RECONSTRUCTION_RESULTS.csv")
oov8 = pd.read_csv(P8 / "PHASE8_OOV_RESULTS.csv")
p6stats = json.loads((P6R / "PHASE6_REMEDIATION_RESULTS.json").read_text(encoding="utf-8"))
groups = {(g.get("track"), g["dataset"], g["arm"], g.get("max_steps")): g
          for g in p6stats["statistical_summary"]["new_remediation_gpu_groups"]}

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


# --- MASTER structural checks ---
check("master_row_count_28", len(master) == 28, f"rows={len(master)}")
check("master_unique_arm_dataset", not master.duplicated(["arm_id", "dataset"]).any())
expected_arms = {
    "BYTE_260": 3, "BPE_2K": 3, "BPE_2K_CAP_7M": 1,
    "RTF_0_2_1_ORIG": 3, "RTF_0_3_0_EXACT": 3, "RTF_0_4_0_EXACT": 3,
    "RTF_0_4_0_STRUCT_BF": 3, "NRTF_0_1_0_PROTO": 3, "NRTF_0_2_0_EXACT": 3,
    "NRTF_0_3_0_EXACT": 3,
}
check("master_arm_matrix", master.groupby("arm_id").size().to_dict() == expected_arms,
      str(master.groupby("arm_id").size().to_dict()))
check("master_all_nrtf_flagged_noncanonical",
      master[master.arm_id.str.startswith("NRTF")]["canonical_governance_status"]
      .str.contains("NON_CANONICAL_INTERNAL_PROTOTYPE").all())
check("master_lossy_arms_marked_lossy",
      set(master[master.losslessness_class != "lossless_byte_exact"]["arm_id"])
      == {"RTF_0_2_1_ORIG", "RTF_0_4_0_STRUCT_BF", "NRTF_0_1_0_PROTO"})
check("master_only_cpython_has_p8_lm",
      set(master[master.lm_phase == "P8"]["dataset"]) == {"cpython_stdlib"})
check("master_p8_lm_arms",
      set(master[master.lm_phase == "P8"]["arm_id"]) == {"RTF_0_4_0_EXACT", "NRTF_0_3_0_EXACT"})
check("master_no_mbpp_lm_measured",
      master[(master.dataset == "mbpp_sanitized")]["lm_bpb_mean"].isna().all()
      and master[(master.dataset == "mbpp_sanitized")]["lm_status"].str.startswith("NOT MEASURED").all())
check("master_lossy_bpb_blank",
      master[master.arm_id.isin(["RTF_0_2_1_ORIG", "NRTF_0_1_0_PROTO"]) & master.dataset.isin(["gsm8k_main", "cpython_stdlib"])]["lm_bpb_mean"].isna().all())
check("master_all_rows_source_refs", master["source_refs"].notna().all())

# master intrinsic values vs evidence
ok_val = True
detail_val = []
for _, r in master.iterrows():
    ds, arm = r.dataset, r.arm_id
    if arm in ("BYTE_260", "BPE_2K"):
        row1 = f1[(f1.dataset == ds) & (f1.arm == arm)].iloc[0]
        row2 = f2[(f2.dataset == ds) & (f2.arm == arm)].iloc[0]
        if abs(r.tokens_per_byte - row1.tokens_per_utf8_byte) > 1e-12:
            ok_val = False; detail_val.append(f"tokb {ds}/{arm}")
        if abs(r.oov_pct - row2.oov_pct) > 1e-12 or abs(r.exact_byte_pct - row2.exact_source_roundtrip_pct) > 1e-12:
            ok_val = False; detail_val.append(f"oov/recon {ds}/{arm}")
    elif arm == "BPE_2K_CAP_7M":
        if abs(r.tokens_per_byte - float(f1[(f1.dataset == "gsm8k_main") & (f1.arm == "BPE_2K")].iloc[0].tokens_per_utf8_byte)) > 1e-12:
            ok_val = False; detail_val.append("cap tokb")
    elif arm in ("RTF_0_2_1_ORIG", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "RTF_0_4_0_STRUCT_BF",
                 "NRTF_0_1_0_PROTO", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"):
        p8arm = {"RTF_0_2_1_ORIG": "RTF_0_2_1_orig", "RTF_0_3_0_EXACT": "RTF_0_3_0_exact",
                 "RTF_0_4_0_EXACT": "RTF_0_4_0_exact", "RTF_0_4_0_STRUCT_BF": "RTF_0_4_0_struct_bf",
                 "NRTF_0_1_0_PROTO": "NRTF_0_1_0_proto", "NRTF_0_2_0_EXACT": "NRTF_0_2_0_proto",
                 "NRTF_0_3_0_EXACT": "NRTF_0_3_0_proto"}[arm]
        b = bench8[(bench8.dataset == ds) & (bench8.arm == p8arm)].iloc[0]
        rr = recon8[(recon8.dataset == ds) & (recon8.arm == p8arm)].iloc[0]
        oo = oov8[(oov8.dataset == ds) & (oov8.arm == p8arm)].iloc[0]
        if abs(r.encode_mb_s - b.enc_mean_mb_s) > 1e-12 or abs(r.decode_mb_s - b.dec_mean_mb_s) > 1e-12:
            ok_val = False; detail_val.append(f"enc/dec {ds}/{arm}")
        if (r.exact_byte_pct != rr.exact_byte_pct or r.docs_tested != rr.docs_tested
                or r.exact_byte_sha256_hits != rr.exact_byte_sha256_hits):
            ok_val = False; detail_val.append(f"recon {ds}/{arm}")
        if abs(r.oov_pct - oo.oov_pct) > 1e-12 or abs(r.fallback_pct - oo.fallback_pct) > 1e-12:
            ok_val = False; detail_val.append(f"oov {ds}/{arm}")
check("master_intrinsic_vs_evidence", ok_val, "; ".join(detail_val[:8]))

# master LM values vs Fig02 source for headline measured cells
ok_lm = True
detail_lm = []
for _, fr in fig2.iterrows():
    if not str(fr.bpb_status).startswith("MEASURED"):
        continue
    r = master[(master.dataset == fr.dataset) & (master.arm_id == fr.arm_id)].iloc[0]
    if fr.arm_id in ("BYTE_260", "BPE_2K"):
        if abs(r.lm_bpb_mean - fr.bpb_mean) > 1e-12 or abs(r.lm_bpb_sd - fr.bpb_sd) > 1e-12:
            ok_lm = False; detail_lm.append(f"bpb {fr.dataset}/{fr.arm_id}")
    else:
        if abs(r.lm_bpb_mean - fr.bpb_mean) > 1e-12 or abs(r.lm_bpb_sd - fr.bpb_sd) > 1e-12:
            ok_lm = False; detail_lm.append(f"bpb {fr.dataset}/{fr.arm_id}")
    if abs(r.lm_value_known_acc_test_pct - fr.value_known_acc_test_pct) > 1e-9:
        ok_lm = False; detail_lm.append(f"vk {fr.dataset}/{fr.arm_id}")
    if int(r.lm_total_params) != int(fr.total_params) or abs(r.lm_train_corpus_epochs - fr.train_corpus_epochs) > 1e-9:
        ok_lm = False; detail_lm.append(f"params/epochs {fr.dataset}/{fr.arm_id}")
check("master_lm_vs_fig02_evidence", ok_lm, "; ".join(detail_lm[:8]))

# --- BPB table checks ---
# Headline cells are comparison_id B01-B18 (provenance_type is "NOT_MEASURED" for absent cells).
headline = bpb[bpb["comparison_id"].astype(str).isin([f"B{i:02d}" for i in range(1, 19)])]
check("bpb_headline_rows_18", len(headline) == 18, f"rows={len(headline)}")
check("bpb_status_counts_28",
      bpb["bpb_status"].value_counts().to_dict() == {"MEASURED": 14, "NOT_MEASURED": 8, "NOT_COMPARABLE_LOSSY": 6},
      str(bpb["bpb_status"].value_counts().to_dict()))
EXACT_WARNING_TABLES = (
    "These measurements are not a fully matched-budget, equal-exposure comparison. "
    "Numerical ranking does not establish tokenizer superiority."
)
nm_head = headline[headline.bpb_status == "NOT_MEASURED"]
check("bpb_not_measured_metadata",
      len(nm_head) == 8
      and (nm_head["provenance_type"] == "NOT_MEASURED").all()
      and nm_head["lm_condition"].str.startswith("NOT MEASURED: expected ").all()
      and nm_head["source_ref"].str.contains("absence checked", regex=False).all()
      and all(x in " ".join(nm_head["source_ref"]) for x in ["remediated_50run_eval.json", "phase7_lm_runs.json", "phase8_lm_bounded_runs.json"]),
      f"rows={len(nm_head)}")
check("bpb_headline_measured_10", (headline.bpb_status == "MEASURED").sum() == 10)
check("bpb_headline_not_measured_8", (headline.bpb_status == "NOT_MEASURED").sum() == 8)
check("bpb_headline_matches_fig02_keys",
      set(zip(headline.dataset, headline.arm_id)) == set(zip(fig2.dataset, fig2.arm_id)))

ok_bpb = True
detail_bpb = []
for _, fr in fig2.iterrows():
    r = headline[(headline.dataset == fr.dataset) & (headline.arm_id == fr.arm_id)].iloc[0]
    if str(fr.bpb_status).startswith("MEASURED"):
        for col_b, col_f in [("bpb_mean", "bpb_mean"), ("bpb_sd", "bpb_sd"),
                             ("value_known_acc_test_pct", "value_known_acc_test_pct"),
                             ("value_known_acc_sd_pct", "value_known_acc_sd_pct"),
                             ("total_params", "total_params"),
                             ("train_corpus_epochs", "train_corpus_epochs")]:
            a, b = r[col_b], fr[col_f]
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-9:
                ok_bpb = False; detail_bpb.append(f"{col_b} {fr.dataset}/{fr.arm_id} {a} vs {b}")
    else:
        if r.bpb_status != "NOT_MEASURED" or not pd.isna(r.bpb_mean):
            ok_bpb = False; detail_bpb.append(f"not measured {fr.dataset}/{fr.arm_id}")
check("bpb_headline_values_vs_fig02", ok_bpb, "; ".join(detail_bpb[:8]))

check("bpb_measured_only_in_headline_ranks",
      headline[headline.bpb_status == "MEASURED"]["naive_within_dataset_rank"].notna().all()
      and headline[headline.bpb_status != "MEASURED"]["naive_within_dataset_rank"].isna().all())
check("bpb_rank_per_dataset_counts",
      headline[headline.bpb_status == "MEASURED"].groupby("dataset")["naive_within_dataset_rank"].count().to_dict()
      == {"cpython_stdlib": 6, "gsm8k_main": 4})
check("bpb_all_measured_have_rank_warning",
      headline[headline.bpb_status == "MEASURED"]["naive_rank_warning"].str.contains("NOT a fair tokenizer ranking").all()
      and headline[headline.bpb_status == "MEASURED"]["naive_rank_warning"].str.contains(EXACT_WARNING_TABLES, regex=False).all())
applicable = bpb[bpb.bpb_status != "NOT_MEASURED"]
check("bpb_structural_share_populated_for_applicable_rows",
      applicable["structural_share_pct"].notna().all()
      and bpb[bpb.bpb_status == "NOT_MEASURED"]["structural_share_pct"].isna().all(),
      f"applicable_missing={int(applicable['structural_share_pct'].isna().sum())}")
b25 = bpb[bpb.comparison_id == "B25"].iloc[0]
b26 = bpb[bpb.comparison_id == "B26"].iloc[0]
e2_share = []
for seed in (20261221, 20261222, 20261223):
    rj = P6R / "runs" / f"R_E2_gsm8k_main__RTF_FLAT__ep2__s{seed}" / "result.json"
    if rj.exists():
        e2_share.append(json.loads(rj.read_text(encoding="utf-8"))["test"]["structural_share"] * 100.0)
check("bpb_e2_structural_share_vs_raw_runs",
      len(e2_share) == 3 and all(abs(b25.structural_share_pct - x) < 1e-9 for x in e2_share)
      and b26.structural_share_pct == 0.0,
      f"B25={b25.structural_share_pct} B26={b26.structural_share_pct} raw={e2_share}")
check("master_e3_total_parameter_matched_architecture_unmatched",
      "total-parameter-matched" in master[master.arm_id == "BPE_2K_CAP_7M"].iloc[0]["phase_scope"]
      and "architecture not matched" in master[master.arm_id == "BPE_2K_CAP_7M"].iloc[0]["lm_condition"].lower()
      and "NOT an architecture-matched control" in master[master.arm_id == "BPE_2K_CAP_7M"].iloc[0]["notes"],
      "")
check("bpb_all_nrtf_flagged_noncanonical",
      bpb[bpb.arm_id.str.contains("NRTF")]["canonical_governance_status"]
      .str.contains("NON_CANONICAL_INTERNAL_PROTOTYPE").all())
check("bpb_lossy_status_and_blank_bpb",
      bpb[bpb.bpb_status == "NOT_COMPARABLE_LOSSY"]["bpb_mean"].isna().all())
check("bpb_no_mbpp_measured",
      (bpb[bpb.dataset == "mbpp_sanitized"]["bpb_status"] == "NOT_MEASURED").all())

# E3 / E2 values vs evidence
g600 = groups[("E3", "gsm8k_main", "BPE_2K_CAP_7M", 600)]
r600 = bpb[(bpb.arm_id == "BPE_2K_CAP_7M") & (bpb.steps == 600)].iloc[0]
check("bpb_e3_600_values",
      abs(r600.bpb_mean - g600["test_bpb"]["mean"]) < 1e-9
      and abs(r600.bpb_sd - g600["test_bpb"]["sd"]) < 1e-9
      and abs(r600.value_known_acc_test_pct - g600["value_known_acc"]["mean"] * 100) < 1e-9
      and int(r600.total_params) == int(g600["params"]["total_params"]))
g484 = groups[("E3", "gsm8k_main", "BPE_2K_CAP_7M", 484)]
r484 = bpb[(bpb.arm_id == "BPE_2K_CAP_7M") & (bpb.steps == 484)].iloc[0]
check("bpb_e3_484_values",
      abs(r484.bpb_mean - g484["test_bpb"]["mean"]) < 1e-9
      and abs(r484.value_known_acc_test_pct - g484["value_known_acc"]["mean"] * 100) < 1e-9)
g_rtf = groups[("E2", "gsm8k_main", "RTF_FLAT", 701)]
r_rtf = bpb[(bpb.arm_id == "RTF_FLAT") & (bpb.provenance_type == "P6_E2_equal_exposure_control")].iloc[0]
check("bpb_e2_rtf701_values",
      abs(r_rtf.value_known_acc_test_pct - g_rtf["value_known_acc"]["mean"] * 100) < 1e-9
      and r_rtf.bpb_status == "NOT_COMPARABLE_LOSSY")
e3rows = bpb[bpb.arm_id == "BPE_2K_CAP_7M"]
check("bpb_e3_total_parameter_matched_architecture_unmatched",
      len(e3rows) == 2
      and (e3rows["provenance_type"] == "P6_E3_total_parameter_matched_control").all()
      and e3rows["canonical_governance_status"].str.contains("architecture not matched", case=False).all()
      and e3rows["matched_budget_status"].str.contains("architecture", case=False).all()
      and e3rows["lm_condition"].str.contains("architecture not matched", case=False).all(),
      "")
e2rows = bpb[bpb.provenance_type == "P6_E2_equal_exposure_control"]
e2_expect = {"BYTE_260": ("warmup 110 steps", "1,104"), "BPE_2K": ("warmup 48 steps", "484"),
             "RTF_FLAT": ("warmup 70 steps", "701"), "NRTF_CLEANROOM": ("warmup 42 steps", "421")}
e2_ok = len(e2rows) == 4
for _, er in e2rows.iterrows():
    w, s = e2_expect.get(er.arm_id, ("", ""))
    if w not in er.notes or s not in er.notes or "warmup" not in er.matched_budget_status:
        e2_ok = False
check("bpb_e2_schedule_confound_disclosed", e2_ok, "")
p7rtf = bpb[(bpb.arm_id == "RTF_0_3_0_EXACT") & (bpb.phase == "P7") & (bpb.bpb_status == "MEASURED")]
check("bpb_p7_rtf_lm_fit_mismatch_disclosed",
      len(p7rtf) == 2
      and p7rtf["lm_condition"].str.contains("split_subwords=False").all()
      and p7rtf["notes"].str.contains("split_subwords=False").all()
      and p7rtf["notes"].str.contains("1,547,892").all(),
      "")
check("bpb_all_rows_source_ref", bpb["source_ref"].notna().all())
check("bpb_all_rows_condition", bpb["lm_condition"].notna().all())

failed = [c for c in checks if c["status"] == "FAIL"]
summary = {
    "tables_checked": ["PHASE10_MASTER_COMPARISON.csv", "PHASE10_BPB_COMPARISON.csv"],
    "master_rows": len(master),
    "bpb_rows": len(bpb),
    "checks_total": len(checks),
    "checks_pass": len(checks) - len(failed),
    "checks_fail": len(failed),
    "failures": failed,
}
val_dir = OUT / "Validation"
(val_dir / "table_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
pd.DataFrame(checks).to_csv(val_dir / "table_validation_checks.csv", index=False, encoding="utf-8")
print(json.dumps(summary, indent=2))
