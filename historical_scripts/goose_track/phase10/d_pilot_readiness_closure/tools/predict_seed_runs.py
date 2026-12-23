#!/usr/bin/env python3
"""Pre-register expected initialization canaries for seeds 42..46.

Uses the same scalar reimplementation of `train.goose` as
`validate_seed_init_forward.py` (which reproduces the recorded seed-42
`init_train_loss`/`init_train_acc` exactly for both pipelines).

Outputs, per seed and pipeline:
  * init vector fingerprint (sha256 over the 4245 f64 values)
  * init_train_loss / init_train_acc computed on the full recorded train split
  * selected parameter canaries (p.0, p.3616, ...)

This is a static prediction to check a future *authorized* run against. It does
not execute Goose, and it does not assert that the run happened.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict_seed_init import init_vector  # noqa: E402
from validate_seed_init_forward import eval_split, sha  # noqa: E402

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
OUT = HERE.parent / "results" / "seed_expectations.json"
CANARIES = [0, 591, 592, 1359, 1360, 1376, 1392, 1648, 1920, 2480, 3616, 4208, 4244]


def fingerprint(vec):
    return hashlib.sha256(",".join(format(x, ".17g") for x in vec).encode("ascii")).hexdigest()


def recorded_init(name):
    path = STAGE_D / "logs" / f"train_{name}" / "stdout.txt"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    parts = dict(kv.split("=", 1) for kv in first.split(" "))
    return float(parts["init_train_loss"]), float(parts["init_train_acc"])


def main() -> int:
    splits = {}
    for name in ("nrtf", "rtf"):
        ds = STAGE_D / "datasets" / f"{name}_train.json"
        splits[name] = json.loads(ds.read_text(encoding="utf-8"))["seqs"]

    report = {
        "schema": "phase10.d_pilot_readiness_closure.seed_expectations.v1",
        "mode": "STATIC_PREDICTION (no Goose execution)",
        "source_model": str(STAGE_D / "logs" / "train_nrtf" / "train.goose"),
        "source_model_sha256": sha(STAGE_D / "logs" / "train_nrtf" / "train.goose"),
        "seeds": {},
    }
    for seed in (42, 43, 44, 45, 46):
        p = init_vector(seed)
        entry = {
            "init_vector_fingerprint_sha256": fingerprint(p),
            "canaries": {f"p.{i}": format(p[i], ".17g") for i in CANARIES},
            "pipelines": {},
        }
        for name, seqs in splits.items():
            loss, acc, nt = eval_split(seqs, p)
            rec_loss, rec_acc = recorded_init(name)
            entry["pipelines"][name] = {
                "init_loss": loss, "init_acc": acc, "scored_tokens": nt,
                "recorded_seed42_init_loss": rec_loss,
                "recorded_seed42_init_acc": rec_acc,
                "matches_recorded": (loss == rec_loss and acc == rec_acc) if seed == 42 else None,
            }
        report["seeds"][str(seed)] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for seed, e in report["seeds"].items():
        n = e["pipelines"]["nrtf"]
        r = e["pipelines"]["rtf"]
        print(f"seed {seed}: fp={e['init_vector_fingerprint_sha256'][:16]} "
              f"nrtf_loss={n['init_loss']!r} rtf_loss={r['init_loss']!r} "
              f"nrtf_acc={n['init_acc']!r} rtf_acc={r['init_acc']!r} "
              f"seed42_match={n['matches_recorded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
