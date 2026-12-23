"""Consolidate all historical RTF / NRTF / TBAF evidence into one verified dossier.

Read-only with respect to all source campaigns (Phase 3, Phase 4H, Optimizer POC,
Tokenizer Paper Bench, Phase 5, and Phase 5B). Recomputes Phase 5B A0 true BPB
over the evaluated document slice (test_docs[:1000]) without mutating Phase 5B.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    out_dir = P6 / "historical_evidence"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Phase 3 Release Validation
    p3_rtf = load_json(WS / "RTF_NRTF_PHASE3_RELEASE_VALIDATION_001/machine_readable/rtf_test_matrix.json")
    p3_aww = load_json(WS / "RTF_NRTF_PHASE3_RELEASE_VALIDATION_001/machine_readable/aww_test_matrix.json")
    p3_summary = {
        "rtf_0_2_1": {
            "total": len(p3_rtf["rows"]),
            "pass": sum(1 for r in p3_rtf["rows"] if r["verdict"] == "PASS"),
            "fail": sum(1 for r in p3_rtf["rows"] if r["verdict"] == "FAIL"),
            "failed_ids": [r["test_id"] for r in p3_rtf["rows"] if r["verdict"] == "FAIL"],
            "note": "Wheel and sdist install PASS; RTF-SER-01 serialization FAIL (RTFTokenizer.load does not restore _inner char tokenizer).",
        },
        "aww_0_1_0_original": {
            "total": len(p3_aww["rows"]),
            "pass": sum(1 for r in p3_aww["rows"] if r["verdict"] == "PASS"),
            "fail": sum(1 for r in p3_aww["rows"] if r["verdict"] == "FAIL"),
            "not_tested": sum(1 for r in p3_aww["rows"] if r["verdict"] == "NOT TESTED"),
            "note": "AWW-WHL-INST-01 FAIL (filename nrtf-aww-experiment vs metadata nrtf-aww-experiment-candidate); remaining 10 cases NOT TESTED.",
        },
    }

    # 2. Phase 4H Campaign & Independent Audit
    p4h_agg = load_json(WS / "RTF_NRTF_PHASE5_DEFECT_RESOLUTION_001/TBAF_PHASE4H_CAMPAIGN_EXECUTION_001/AGGREGATED_DESCRIPTIVE_RESULTS.json")
    p4h_summary = {
        "audit_verdict": "AUDIT_PASSED_WITH_DISCLOSED_LIMITATIONS",
        "n_runs": p4h_agg["n_runs"],
        "claims_prohibited": p4h_agg["claims_prohibited"],
        "arms": [
            {
                "arm_id": a["arm_id"],
                "n_runs": a["n_runs"],
                "vocab_size": a["vocab_size"],
                "n_params_recorded": a["n_params"],
                "final_train_loss_mean": a["final_train_loss_mean"],
                "val_bpt_mean": a["val_bits_per_token_mean"],
                "test_bpt_mean": a["test_bits_per_token_mean"],
            }
            for a in p4h_agg["per_arm"]
        ],
        "caveats": [
            "F-001: state_dict includes 65,536 causal_mask buffer elements beyond recorded n_params.",
            "F-004: bpt is per-tokenizer-token-stream, not source-text normalized.",
            "F-005: narrow determinism scope (char_reference, 1 seed, 100 steps).",
            "Single-domain tiny corpus (300 32-word docs); descriptive only (n=3).",
        ],
    }

    # 3. Phase 5 (30/30 Historical Diagnostic Record — Unscaled Tied-Init Defect)
    p5_agg = load_json(WS / "TBAF_PHASE5_EXECUTION_001/results/aggregate_stats.json")
    p5_summary = {
        "audit_verdict": "EXISTING_CAMPAIGN_REQUIRES_REPLACEMENT (preserved as historical diagnostic evidence)",
        "completed_runs": "30/30",
        "defects": [
            "Unscaled N(0,1) tied embeddings/lm_head in GPTSmall and value_head in FactoredGPTSmall producing step-1 loss 90.6-216.5 nats (P(argmax==inp) ~ 1.0).",
            "MBPP 120-doc train split + dropout=0.0 caused universal 5/5 BPE memorization collapse (train 0.0501 -> test 37.52 +/- 1.26 nats, BPB 15.64).",
        ],
        "arms": [
            {
                "dataset": a["dataset"],
                "arm": a["arm"],
                "n": a["n"],
                "test_bpt_mean": a["test_bpt"]["mean"],
                "test_bpb_mean": a["test_bpb"]["mean"],
                "oov_rate_mean": a["oov_rate"]["mean"],
            }
            for a in p5_agg
        ],
    }

    # 4. Phase 5B (Reconciled + Exact A0 BPB Recomputed over Evaluated Docs [:1000])
    p5b_dir = WS / "TBAF_PHASE5B_EXECUTION_001"
    p5b_runs = []
    for rp in sorted((p5b_dir / "runs").glob("B*/result.json")):
        r = load_json(rp)
        ds_dir = "gsm8k" if r["dataset"] == "gsm8k_main" else "python_stdlib"
        test_jsonl = p5b_dir / "datasets_prepared" / ds_dir / "test.jsonl"
        docs = [json.loads(l)["text"] for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        eval_slice = docs[:1000]
        eval_bytes = sum(len(d.encode("utf-8")) for d in eval_slice)
        nll_bits = r["eval"]["test"]["nll_bits"]
        true_bpb = (nll_bits / eval_bytes) if (r["arm"] == "A0" and eval_bytes > 0 and nll_bits is not None) else None
        reported_bpb = r["eval"]["bpb"]["test"]["value"]
        p5b_runs.append(
            {
                "run_id": r["run_id"],
                "arm": r["arm"],
                "dataset": r["dataset"],
                "seed": r["seed"],
                "trainable_params": r["param_counts"]["trainable_params"],
                "test_loss_nats": r["eval"]["test"]["avg_loss_nats_per_token"],
                "test_bpt": r["eval"]["test"]["bpt"],
                "reported_test_bpb_buggy_denom": reported_bpb,
                "recomputed_test_bpb_exact_1000docs": true_bpb,
                "bpb_status": r["eval"]["bpb"]["test"]["status"],
                "overfit_gap": r["eval"]["overfit_gap_test_minus_train_nats_per_token"],
            }
        )

    n0_path = p5b_dir / "evidence/nrtf_n0_n1/nrtf_n0_n1_report.json"
    p5b_n0 = load_json(n0_path) if n0_path.exists() else {}
    b013_status = p5b_dir / "runs/B013_A1_python_stdlib_s20261221/STATUS.txt"
    b013_note = (
        b013_status.read_text(encoding="utf-8").strip()
        if b013_status.exists()
        else "NOT_STARTED"
    )

    bundle = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "phase3": p3_summary,
        "phase4h": p4h_summary,
        "phase5_historical_diagnostic": p5_summary,
        "phase5b_execution_summary": {
            "completed_runs": len(p5b_runs),
            "planned_runs_amendment_002": 21,
            "b013_status": f"{b013_note}; STOPPED_BY_USER_ORDER (487,977-vocab fp32 6GB VRAM PCIe thrashing)",
            "not_started_runs": ["B014", "B015", "B016", "B017", "B018", "B019", "B020", "B021"],
        },
        "phase5b_runs_reconciled": p5b_runs,
        "phase5b_n0_n1_gates": p5b_n0.get("gate_assessment"),
    }
    (out_dir / "HISTORICAL_EVIDENCE_CONSOLIDATION.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# Historical Evidence Consolidation (Phases 3, 4H, POC, 5, and 5B)\n",
        f"Generated: `{bundle['generated']}`\n",
        "## 1. Phase 3 Installation & Functional Validation (`RTF_NRTF_PHASE3_RELEASE_VALIDATION_001`)",
        f"- **RTF 0.2.1 (wheel + sdist):** {p3_summary['rtf_0_2_1']['pass']}/{p3_summary['rtf_0_2_1']['total']} PASS; {p3_summary['rtf_0_2_1']['fail']} FAIL (`{p3_summary['rtf_0_2_1']['failed_ids']}` — `RTFTokenizer.load()` fails to restore `_inner` on `kind='char'`).",
        f"- **Original AWW 0.1.0 wheel:** {p3_summary['aww_0_1_0_original']['fail']} FAIL (`AWW-WHL-INST-01` metadata name conflict), {p3_summary['aww_0_1_0_original']['not_tested']} NOT TESTED.\n",
        "## 2. Phase 4H Single-Domain Descriptive Campaign (`TBAF_PHASE4H_CAMPAIGN_EXECUTION_001`)",
        f"- Audit verdict: **`{p4h_summary['audit_verdict']}`** (`12/12` runs verified).",
        "| Arm | Vocab | Recorded Params | Train Loss | Val BPT | Test BPT (stream-dependent) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in p4h_summary["arms"]:
        md.append(f"| `{a['arm_id']}` | {a['vocab_size']} | {a['n_params_recorded']:,} | {a['final_train_loss_mean']:.4f} | {a['val_bpt_mean']:.2f} | {a['test_bpt_mean']:.2f} |")
    md += [
        "\n## 3. Phase 5 Campaign (`TBAF_PHASE5_EXECUTION_001` — Diagnostic Replacement Required)",
        "- **30/30** complete & SHA-256 verified, but scientifically invalid due to unscaled `N(0,1)` tied-weight init (step-1 loss `90.6-216.5`) and 120-doc MBPP overfitting (`bpe_baseline` test loss `37.52` nats).\n",
        "## 4. Phase 5B Bounded Execution (`TBAF_PHASE5B_EXECUTION_001` — Final Harvested Record)",
        f"- Completed runs harvested: **{len(p5b_runs)} / 21** (`B001`–`B012`). `B013` (`A1`, `python_stdlib`, vocab `487,977`) was stopped on explicit user order (`{bundle['phase5b_execution_summary']['b013_status']}`); `B014`–`B021` not started.",
        "- Note: `A0` (`BYTE_260`) reported `test_bpb` in `run_phase5b.py` divided 1,000-doc `nll_bits` by full-split bytes; exact recomputed BPB over the evaluated 1,000 docs is shown below:",
        "| Run | Arm | Dataset | Params | Test Loss | Test BPT | Reported BPB (Buggy Denom) | Recomputed Exact BPB (1,000 docs) | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in p5b_runs:
        rep = f"{r['reported_test_bpb_buggy_denom']:.4f}" if r["reported_test_bpb_buggy_denom"] is not None else "null"
        rec = f"{r['recomputed_test_bpb_exact_1000docs']:.4f}" if r["recomputed_test_bpb_exact_1000docs"] is not None else "null"
        md.append(f"| `{r['run_id']}` | `{r['arm']}` | `{r['dataset']}` | {r['trainable_params']:,} | {r['test_loss_nats']:.4f} | {r['test_bpt']:.4f} | {rep} | {rec} | `{r['bpb_status']}` |")

    (out_dir / "HISTORICAL_EVIDENCE_CONSOLIDATION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote historical consolidation:", len(p5b_runs), "Phase 5B runs included.")


if __name__ == "__main__":
    main()
