#!/usr/bin/env python3
"""Corrected model/config identity verifier (v2).

Fixes the defect found in
``phase10/d_entry_remediation_001/tools/model_identity_verification.py:67-72``,
which read two config keys that do not exist (``model`` and a top-level
``vocab_size``) and therefore silently substituted hard-coded defaults
(``16/2/32/48/37``).

This version is fail-closed:

* architecture is read from ``config["training"]`` -- the actual schema of
  ``phase9/stage_d_completion/configs/model_benchmark_config.json``;
* vocabulary is read from the checkpoint headers (the only on-disk source of
  truth for this model) and both pipelines must agree;
* every required field is type- and range-checked;
* a missing/mistyped/inconsistent field is an error, never a default;
* the config hash and checkpoint sidecars are hard requirements.

Reads only. Writes a JSON report. Changes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_CONFIG_SHA = "93f1f710dba5774fca4e9f8aca932c6b7c8c84c6e90b801f25d86042b3d620ac"

# field -> (python type, minimum allowed value or None)
REQUIRED_TRAINING_FIELDS = {
    "d_model": (int, 1),
    "n_heads": (int, 1),
    "d_ff": (int, 1),
    "seq": (int, 1),
    "block": (int, 1),
    "steps": (int, 1),
    "lr": ((int, float), 0.0),
    "momentum": ((int, float), 0.0),
    "grad_clip": ((int, float), 0.0),
    "dtype": (str, None),
    "optimizer": (str, None),
    "batch": (str, None),
}

REQUIRED_CHECKPOINT_FIELDS = (
    "format", "pipeline", "vocab", "seq", "d_model", "n_heads", "d_ff", "n", "params",
)


class VerificationError(Exception):
    """Raised when the artifacts are missing, malformed, or inconsistent."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def param_layout(d_model: int, n_heads: int, d_ff: int, seq: int, vocab: int) -> dict:
    """Parameter count for the single-block pre-LN transformer in train.goose."""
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


def extract_architecture(cfg: dict) -> dict:
    """Read the architecture from the real config schema; reject anything else."""
    errors = []

    if not isinstance(cfg, dict):
        raise VerificationError(["config root is not a JSON object"])

    training = cfg.get("training")
    if not isinstance(training, dict):
        raise VerificationError([
            "required object 'training' is missing or not an object; "
            "the config schema stores architecture under 'training', not 'model'"
        ])

    for field, (typ, minimum) in REQUIRED_TRAINING_FIELDS.items():
        if field not in training:
            errors.append(f"required field 'training.{field}' is missing")
            continue
        value = training[field]
        if isinstance(value, bool) or not isinstance(value, typ):
            errors.append(
                f"field 'training.{field}' has wrong type {type(value).__name__} "
                f"(expected {getattr(typ, '__name__', typ)})"
            )
            continue
        if minimum is not None and isinstance(value, (int, float)) and value < minimum:
            errors.append(f"field 'training.{field}'={value} is below minimum {minimum}")

    # Fields that are not in the numeric loop but are required for a valid identity.
    for legacy_key in ("model", "vocab_size"):
        if legacy_key in cfg:
            errors.append(
                f"legacy key '{legacy_key}' present; this verifier does not read it -- "
                f"architecture comes from 'training' and vocab from the checkpoints"
            )

    if errors:
        raise VerificationError(errors)

    d_model = training["d_model"]
    n_heads = training["n_heads"]
    d_ff = training["d_ff"]
    seq = training["seq"]
    block = training["block"]

    if training["dtype"] != "f64":
        errors.append(f"unsupported dtype 'training.dtype'={training['dtype']!r}; expected 'f64'")
    if block != 1:
        errors.append(f"unsupported block count 'training.block'={block}; layout only models 1 block")
    if d_model % n_heads != 0:
        errors.append(f"d_model={d_model} is not divisible by n_heads={n_heads}")

    if errors:
        raise VerificationError(errors)

    return {
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "seq": seq,
        "block": block,
        "dtype": training["dtype"],
        "steps": training["steps"],
        "optimizer": training["optimizer"],
        "lr": training["lr"],
        "momentum": training["momentum"],
        "grad_clip": training["grad_clip"],
        "batch": training["batch"],
    }


def load_checkpoint(name: str, stage_d: Path) -> tuple[dict, str, str]:
    path = stage_d / "checkpoints" / f"{name}_ckpt.json"
    side = stage_d / "checkpoints" / f"{name}_ckpt.sha256"
    if not path.exists():
        raise VerificationError([f"checkpoint missing: {path}"])
    if not side.exists():
        raise VerificationError([f"checkpoint sidecar missing: {side}"])
    try:
        ck = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerificationError([f"checkpoint is not valid JSON: {path}: {exc}"]) from exc
    actual = sha256_file(path)
    recorded = side.read_text(encoding="utf-8").strip()
    return ck, actual, recorded


def validate_checkpoint(name: str, ck: dict, actual_sha: str, recorded_sha: str,
                        arch: dict, layout: dict) -> dict:
    errors = []

    if not isinstance(ck, dict):
        raise VerificationError([f"{name}: checkpoint root is not an object"])

    for field in REQUIRED_CHECKPOINT_FIELDS:
        if field not in ck:
            errors.append(f"{name}: required checkpoint field '{field}' is missing")

    if ck.get("format") != "stage_d_flat_f64_v1":
        errors.append(f"{name}: unexpected format {ck.get('format')!r}")
    if ck.get("pipeline") != name:
        errors.append(f"{name}: pipeline field is {ck.get('pipeline')!r}, expected {name!r}")

    vocab = ck.get("vocab")
    if isinstance(vocab, bool) or not isinstance(vocab, int) or vocab <= 0:
        errors.append(f"{name}: checkpoint 'vocab' must be a positive integer, got {vocab!r}")

    for field in ("seq", "d_model", "n_heads", "d_ff"):
        if ck.get(field) != arch[field]:
            errors.append(
                f"{name}: checkpoint {field}={ck.get(field)!r} disagrees with config "
                f"{field}={arch[field]!r}"
            )

    n = ck.get("n")
    params = ck.get("params")
    if isinstance(n, bool) or not isinstance(n, int):
        errors.append(f"{name}: checkpoint 'n' must be an integer, got {n!r}")
    if not isinstance(params, list):
        errors.append(f"{name}: checkpoint 'params' must be a list")
    elif isinstance(n, int) and len(params) != n:
        errors.append(f"{name}: len(params)={len(params)} != n={n}")
    if isinstance(n, int) and n != layout["total"]:
        errors.append(f"{name}: n={n} != computed layout total={layout['total']}")

    if actual_sha != recorded_sha:
        errors.append(f"{name}: sha256 {actual_sha} != sidecar {recorded_sha}")

    if errors:
        raise VerificationError(errors)

    return {
        "path": str(stage_d_checkpoint_hint(name)),
        "sha256_recomputed": actual_sha,
        "sha256_recorded": recorded_sha,
        "sha256_match": actual_sha == recorded_sha,
        "n": n,
        "param_vector_len": len(params),
        "declared_arch": {k: ck[k] for k in ("vocab", "seq", "d_model", "n_heads", "d_ff")},
        "keys": list(ck),
        "has_optimizer_momentum": any(k in ck for k in ("momentum", "optimizer_state", "v")),
        "has_step_counter": any(k in ck for k in ("step", "global_step")),
        "has_rng_state": any(k in ck for k in ("rng_state", "seed")),
        "resumable": False,
        "n_matches_layout": n == layout["total"] and len(params) == n,
    }


def stage_d_checkpoint_hint(name: str) -> Path:
    # Only used for a readable path in the report; the authoritative path is passed in main().
    return Path("<stage-d>") / "checkpoints" / f"{name}_ckpt.json"


def run(stage_d: Path, config_path: Path, expected_config_sha: str = EXPECTED_CONFIG_SHA) -> dict:
    errors = []

    if not config_path.exists():
        raise VerificationError([f"config missing: {config_path}"])
    cfg_sha = sha256_file(config_path)
    if cfg_sha != expected_config_sha:
        errors.append(
            f"config sha256 {cfg_sha} != expected {expected_config_sha}; "
            f"refusing to verify an unpinned configuration"
        )
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerificationError([f"config is not valid JSON: {config_path}: {exc}"]) from exc

    arch = extract_architecture(cfg)

    loaded = {}
    for name in ("nrtf", "rtf"):
        ck, actual, recorded = load_checkpoint(name, stage_d)
        loaded[name] = (ck, actual, recorded)

    vocabs = {}
    for name, (ck, _a, _r) in loaded.items():
        v = ck.get("vocab")
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            errors.append(f"{name}: missing/invalid checkpoint vocab {v!r}")
        else:
            vocabs[name] = v
    if len(vocabs) == 2 and vocabs["nrtf"] != vocabs["rtf"]:
        errors.append(
            f"checkpoint vocab mismatch: nrtf={vocabs['nrtf']} rtf={vocabs['rtf']}"
        )
    if errors:
        raise VerificationError(errors)

    vocab = vocabs["nrtf"]
    layout = param_layout(arch["d_model"], arch["n_heads"], arch["d_ff"], arch["seq"], vocab)

    ckpts = {}
    for name, (ck, actual, recorded) in loaded.items():
        try:
            ckpts[name] = validate_checkpoint(name, ck, actual, recorded, arch, layout)
        except VerificationError as exc:
            errors.extend(exc.errors)

    if errors:
        raise VerificationError(errors)

    return {
        "schema": "phase10.d_pilot_readiness_closure.model_identity.v2",
        "config": {
            "path": str(config_path),
            "sha256_recomputed": cfg_sha,
            "sha256_expected": expected_config_sha,
            "sha256_match": cfg_sha == expected_config_sha,
            "schema_source": "training",
            "architecture": {
                "d_model": arch["d_model"],
                "n_heads": arch["n_heads"],
                "d_ff": arch["d_ff"],
                "seq": arch["seq"],
                "block": arch["block"],
                "dtype": arch["dtype"],
                "vocab": vocab,
                "vocab_source": "checkpoints (both pipelines agree)",
            },
            "training": {
                "steps": arch["steps"],
                "optimizer": arch["optimizer"],
                "lr": arch["lr"],
                "momentum": arch["momentum"],
                "grad_clip": arch["grad_clip"],
                "batch": arch["batch"],
            },
        },
        "parameter_layout": layout,
        "checkpoints": ckpts,
        "errors": [],
        "all_checks_pass": True,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed model/config identity verifier (v2).")
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-config-sha", default=EXPECTED_CONFIG_SHA)
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = run(Path(args.stage_d), Path(args.config), args.expected_config_sha)
    except VerificationError as exc:
        result = {
            "schema": "phase10.d_pilot_readiness_closure.model_identity.v2",
            "all_checks_pass": False,
            "errors": exc.errors,
        }
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(result, indent=2))
        return 2

    # Patch readable paths now that stage_d is known.
    for name in ("nrtf", "rtf"):
        result["checkpoints"][name]["path"] = str(
            Path(args.stage_d) / "checkpoints" / f"{name}_ckpt.json"
        )

    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
