#!/usr/bin/env python3
"""
Model / configuration identity verification for the Stage D artifacts.

Recomputes the parameter budget from the Goose source layout and the recorded
config, compares it to the checkpoint `n`, verifies checkpoint SHA-256 against
the recorded sidecar hashes, and records which runtime state is *absent* from
the checkpoint (optimizer momentum, step, RNG). Reads only; changes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def param_layout(d_model: int, n_heads: int, d_ff: int, seq: int, vocab: int) -> dict:
    # Matches tf_init_params() in logs/train_*/train.goose (1 block, pre-LN).
    parts = {
        "tok_embedding": vocab * d_model,
        "pos_embedding": seq * d_model,
        "ln1_gamma": d_model,
        "ln1_beta": d_model,
        "Wq": d_model * d_model,
        "bq": d_model,
        "Wk": d_model * d_model,
        "bk": d_model,
        "Wv": d_model * d_model,
        "bv": d_model,
        "Wo": d_model * d_model,
        "bo": d_model,
        "ln2_gamma": d_model,
        "ln2_beta": d_model,
        "W1": d_ff * d_model,
        "b1": d_ff,
        "W2": d_model * d_ff,
        "b2": d_model,
        "lnf_gamma": d_model,
        "lnf_beta": d_model,
        "Wvocab": vocab * d_model,
        "bvocab": vocab,
    }
    return {"parts": parts, "total": sum(parts.values())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--config", required=True, help="phase9/stage_d_completion/configs/model_benchmark_config.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stage_d = Path(args.stage_d)
    cfg_path = Path(args.config)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    expected_cfg_sha = "93f1f710dba5774fca4e9f8aca932c6b7c8c84c6e90b801f25d86042b3d620ac"
    cfg_sha = sha256(cfg_path)

    # Pull architecture from the recorded Stage D config.
    m = cfg.get("model", {})
    d_model = m.get("d_model", 16)
    n_heads = m.get("n_heads", 2)
    d_ff = m.get("d_ff", 32)
    seq = m.get("seq", 48)
    vocab = cfg.get("vocab_size", 37)

    layout = param_layout(d_model, n_heads, d_ff, seq, vocab)

    ckpts = {}
    for name in ("nrtf", "rtf"):
        p = stage_d / "checkpoints" / f"{name}_ckpt.json"
        ck = json.loads(p.read_text(encoding="utf-8"))
        side = stage_d / "checkpoints" / f"{name}_ckpt.sha256"
        recorded = side.read_text(encoding="utf-8").strip() if side.exists() else None
        actual = sha256(p)
        ckpts[name] = {
            "path": str(p),
            "sha256_recomputed": actual,
            "sha256_recorded": recorded,
            "sha256_match": actual == recorded,
            "n": ck.get("n"),
            "param_vector_len": len(ck.get("params", [])),
            "declared_arch": {
                "vocab": ck.get("vocab"),
                "seq": ck.get("seq"),
                "d_model": ck.get("d_model"),
                "n_heads": ck.get("n_heads"),
                "d_ff": ck.get("d_ff"),
            },
            "keys": list(ck),
            "has_optimizer_momentum": "momentum" in ck or "optimizer_state" in ck or "v" in ck,
            "has_step_counter": "step" in ck or "global_step" in ck,
            "has_rng_state": "rng_state" in ck or "seed" in ck,
            "resumable": False,
            "n_matches_layout": ck.get("n") == layout["total"],
        }

    # Confirm the generated Goose program hardcodes seed 42 and has no args plumbing.
    seed_findings = {}
    for name in ("nrtf", "rtf"):
        src = (stage_d / "logs" / f"train_{name}" / "train.goose").read_text(encoding="utf-8")
        seed_findings[name] = {
            "hardcoded_init_seed_42": "tf_init_params(cfg, 42)" in src,
            "uses_os_args": "import os" in src and "args()" in src,
            "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "source_bytes": len(src.encode("utf-8")),
        }

    out = {
        "schema": "phase10.d_entry_remediation.model_identity.v1",
        "config": {
            "path": str(cfg_path),
            "sha256_recomputed": cfg_sha,
            "sha256_expected_prefix_93f1f710": cfg_sha.startswith(expected_cfg_sha[:8]),
            "sha256_expected_full": expected_cfg_sha,
            "sha256_match": cfg_sha == expected_cfg_sha,
            "architecture": {
                "d_model": d_model,
                "n_heads": n_heads,
                "d_ff": d_ff,
                "seq": seq,
                "vocab": vocab,
                "blocks": 1,
                "dtype": m.get("dtype", "f64"),
            },
        },
        "parameter_layout": layout,
        "checkpoints": ckpts,
        "seed_parameterization": seed_findings,
        "all_checks_pass": (
            cfg_sha == expected_cfg_sha
            and all(v["sha256_match"] for v in ckpts.values())
            and all(v["n_matches_layout"] for v in ckpts.values())
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
