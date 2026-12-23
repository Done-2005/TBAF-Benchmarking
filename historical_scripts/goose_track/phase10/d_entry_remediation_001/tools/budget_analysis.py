#!/usr/bin/env python3
"""
Training-budget / token-exposure analysis for the Stage D design.

Reads the frozen train split token IDs and the recorded single-run results, then
computes, without training:

  * exact sequence passes under the preregistered 300-step, 1-sequence-per-step,
    deterministic-cycling schedule (si = step % n_train);
  * exact supervised-token exposure (sum of seq_len-1 per visited sequence),
    since Goose trains at true length with no padding and no mask;
  * the RTF:NRTF exposure ratio;
  * a bits-per-source-character (BPC) demonstration from the existing single-run
    per-token test loss, to show that per-token loss and source-normalized loss
    can rank the two pipelines differently.

This is a computability/descriptive analysis. It is NOT an effect claim and it
does not alter the preregistered N=5 / seeds [42..46].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exposure(seqs: list[list[int]], steps: int) -> dict:
    n = len(seqs)
    visits = [0] * n
    for step in range(steps):
        visits[step % n] += 1
    # Goose trains on tokens[0..sl-1] predicting tokens[1..sl-1]:
    # supervised positions = sl - 1 (no padding; true length).
    supervised_per_seq = [max(len(s) - 1, 0) for s in seqs]
    total_supervised = sum(supervised_per_seq)
    total_exposure = sum(visits[i] * supervised_per_seq[i] for i in range(n))
    full_tokens = sum(len(s) for s in seqs)
    return {
        "n_sequences": n,
        "steps": steps,
        "sequence_passes": sum(visits) / n,
        "sequences_seen_twice": sum(1 for v in visits if v == 2),
        "sequences_seen_once": sum(1 for v in visits if v == 1),
        "supervised_positions_one_pass": total_supervised,
        "supervised_token_exposure": total_exposure,
        "raw_token_count": full_tokens,
        "mean_seq_len": full_tokens / n,
        "mean_supervised_len": total_supervised / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stage_d = Path(args.stage_d)

    results = json.loads((stage_d / "reports" / "STAGE_D_RESULTS.json").read_text(encoding="utf-8"))

    per = {}
    for name in ("nrtf", "rtf"):
        d = json.loads((stage_d / "datasets" / f"{name}_train.json").read_text(encoding="utf-8"))
        per[name] = exposure(d["seqs"], args.steps)
        per[name]["train_sha256"] = sha256(stage_d / "datasets" / f"{name}_train.json")

    ratio = (
        per["rtf"]["supervised_token_exposure"] / per["nrtf"]["supervised_token_exposure"]
    )

    # --- BPC demonstration on the frozen test split (single-run) ---
    corpus = json.loads((stage_d / "datasets" / "corpus.json").read_text(encoding="utf-8"))
    docs = {d["id"]: d["text"] for d in corpus["docs"]}
    test_ids = set(corpus["split"]["test"])
    test_chars = sum(len(docs[i]) for i in test_ids)

    demo = {}
    for name, key in (("nrtf", "nrtf_cleanroom"), ("rtf", "rtf_frozen")):
        test = json.loads((stage_d / "datasets" / f"{name}_test.json").read_text(encoding="utf-8"))
        supervised = sum(max(len(s) - 1, 0) for s in test["seqs"])
        loss_nats = results["pipelines"][key]["train"]["test_loss"]
        total_nats = loss_nats * supervised
        total_bits = total_nats / math.log(2.0)
        demo[name] = {
            "test_loss_nats_per_token": loss_nats,
            "test_supervised_tokens": supervised,
            "total_nats": total_nats,
            "total_bits": total_bits,
            "test_source_chars": test_chars,
            "bpc_bits_per_source_char": total_bits / test_chars,
        }

    out = {
        "schema": "phase10.d_entry_remediation.budget_analysis.v1",
        "steps": args.steps,
        "schedule": "si = step % n_train; 1 sequence/step; no padding; no mask",
        "n_train_sequences": {k: per[k]["n_sequences"] for k in per},
        "exposure": per,
        "rtf_over_nrtf_supervised_exposure_ratio": ratio,
        "sequence_passes_equal": abs(per["nrtf"]["sequence_passes"] - per["rtf"]["sequence_passes"]) < 1e-12,
        "bpc_demonstration_single_run": demo,
        "bpc_ordering_vs_per_token_ordering": {
            "per_token_lower_loss_pipeline": min(
                demo, key=lambda k: demo[k]["test_loss_nats_per_token"]
            ),
            "lower_bpc_pipeline": min(demo, key=lambda k: demo[k]["bpc_bits_per_source_char"]),
        },
        "caveat": (
            "Single-run, seed 42, different models (vocab-dependent embeddings). "
            "BPC values are a computability demonstration, not an effect estimate."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
