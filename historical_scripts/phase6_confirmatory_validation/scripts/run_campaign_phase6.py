"""Locked sequential runner for TBAF_PHASE6_CONFIRMATORY_VALIDATION_001.

Executes 5 arms x 2 datasets x 5 seeds = 50 confirmatory runs ONLY after confirming
no active Phase 5B GPU job is running.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

P6 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_CONFIRMATORY_VALIDATION_001")
sys.path.insert(0, str(P6 / "scripts"))
from run_phase6 import run_one

ARMS = ["BYTE_260", "BPE_2K", "RTF_FLAT", "RTF_FACTORED", "NRTF_CLEANROOM"]
SEEDS = [20261221, 20261222, 20261223, 20261224, 20261225]
DATASET_CFG = {
    "gsm8k_main": {"max_steps": 600, "eval_every": 100, "batch_size": 8, "grad_accum": 4},
    "cpython_stdlib": {"max_steps": 600, "eval_every": 100, "batch_size": 2, "grad_accum": 16},
}


def main() -> None:
    matrix = []
    idx = 0
    for ds in ["gsm8k_main", "cpython_stdlib"]:
        for arm in ARMS:
            for seed in SEEDS:
                idx += 1
                matrix.append({
                    "run_id": f"P6_{idx:02d}_{ds}__{arm}__s{seed}",
                    "dataset": ds,
                    "arm": arm,
                    "seed": seed,
                    **DATASET_CFG[ds],
                })
    (P6 / "configs").mkdir(parents=True, exist_ok=True)
    (P6 / "configs" / "phase6_run_matrix.json").write_text(json.dumps({"total_runs": len(matrix), "runs": matrix}, indent=2), encoding="utf-8")

    results_log = P6 / "results" / "phase6_campaign_runs.jsonl"
    results_log.parent.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(matrix, 1):
        t0 = time.time()
        print(f"[{i}/{len(matrix)}] {item['run_id']}", flush=True)
        res = run_one(
            item["run_id"],
            item["arm"],
            item["dataset"],
            item["seed"],
            item["max_steps"],
            item["eval_every"],
            item["batch_size"],
            item["grad_accum"],
        )
        elapsed = time.time() - t0
        summary = {
            "run_id": res["run_id"],
            "arm": res["arm"],
            "dataset": res["dataset"],
            "seed": res["seed"],
            "status": res["status"],
            "test_bpt": res["eval"]["test"]["bpt"],
            "test_bpb": res["eval"]["bpb"]["test"]["value"],
            "bpb_status": res["eval"]["bpb"]["test"]["status"],
            "top1_acc": res["eval"]["test"]["top1_acc"],
            "elapsed_s": round(elapsed, 2),
        }
        with results_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"  DONE {summary}", flush=True)
    print("PHASE6 CAMPAIGN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
