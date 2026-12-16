"""Preregistration locking and drift detection.

The lock fixes the config and protocol hashes before measurement. Re-running
with the same config and protocol is allowed. A changed config or protocol is a
hard failure unless the caller explicitly records a deviation with a reason.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tbaf_common.context import Context
from tbaf_common.environment import utc_now
from tbaf_common.errors import PreregistrationDriftError
from tbaf_common.hashing import sha256_file, sha256_json
from tbaf_common.integrity import input_record, seal, verify
from tbaf_common.jsonio import read_json, write_json

LOCK_RELATIVE = "preregistration_lock.json"
PROTOCOL_RELATIVE = "PREREGISTRATION_PROTOCOL.md"
CONFIG_RELATIVE = "configs/tbaf_config.json"


def _hashes(ctx: Context) -> dict[str, Any]:
    protocol_path = ctx.project_root / PROTOCOL_RELATIVE
    config_path = ctx.project_root / CONFIG_RELATIVE
    if not protocol_path.exists():
        raise FileNotFoundError(f"preregistration protocol missing: {protocol_path}")
    protocol_sha = sha256_file(protocol_path)
    config_sha = sha256_file(config_path)
    corpus_hashes = {
        split: sha256_file(ctx.project_path(ctx.config["corpus"]["root"]) / filename)
        for split, filename in ctx.config["corpus"]["splits"].items()
    }
    return {
        "protocol_sha256": protocol_sha,
        "config_file_sha256": config_sha,
        "config_object_sha256": ctx.config_sha256,
        "corpus_sha256": corpus_hashes,
        "combined_sha256": sha256_json(
            {"protocol_sha256": protocol_sha, "config_sha256": ctx.config_sha256}
        ),
    }


def lock_path(ctx: Context) -> Path:
    return ctx.evidence_root / LOCK_RELATIVE


def ensure_lock(
    ctx: Context,
    run_id: str,
    *,
    allow_deviation: bool = False,
    deviation_reason: str | None = None,
) -> dict[str, Any]:
    hashes = _hashes(ctx)
    path = lock_path(ctx)
    if not path.exists():
        payload = {
            "schema": "tbaf.preregistration_lock.v1",
            "status": "LOCKED",
            "locked_at": utc_now(),
            "run_id": run_id,
            **hashes,
            "deviations": [],
            "policy": [
                "Config and protocol hashes are fixed before measurement.",
                "A changed hash requires an explicit recorded deviation with a reason.",
                "The lock is never silently overwritten.",
            ],
        }
        sealed = seal(
            payload,
            run_id=run_id,
            config_sha256=ctx.config_sha256,
            code_sha256=ctx.code_sha256,
            inputs={
                "protocol": input_record(PROTOCOL_RELATIVE, hashes["protocol_sha256"]),
                "config": input_record(CONFIG_RELATIVE, hashes["config_file_sha256"]),
            },
        )
        write_json(path, sealed)
        return {"lock": sealed, "verified": True, "deviation_recorded": False, "created": True}

    existing = read_json(path)
    verify(existing)
    mismatches = []
    if existing.get("protocol_sha256") != hashes["protocol_sha256"]:
        mismatches.append("protocol_sha256")
    if existing.get("config_file_sha256") != hashes["config_file_sha256"]:
        mismatches.append("config_file_sha256")
    if existing.get("config_object_sha256") != hashes["config_object_sha256"]:
        mismatches.append("config_object_sha256")
    if existing.get("corpus_sha256") != hashes["corpus_sha256"]:
        mismatches.append("corpus_sha256")

    if not mismatches:
        return {"lock": existing, "verified": True, "deviation_recorded": False, "created": False}

    if not allow_deviation:
        raise PreregistrationDriftError(
            "preregistration drift detected in " + ", ".join(mismatches) + ". "
            "Measurement is blocked. If the change is intentional, re-run with an explicit "
            "deviation: --allow-protocol-deviation --deviation-reason \"<reason>\"."
        )
    if not deviation_reason or not str(deviation_reason).strip():
        raise PreregistrationDriftError(
            "an explicit non-empty deviation reason is required to record preregistration drift"
        )

    deviations = list(existing.get("deviations", []))
    deviations.append(
        {
            "recorded_at": utc_now(),
            "run_id": run_id,
            "mismatched_fields": mismatches,
            "reason": str(deviation_reason).strip(),
            "previous": {
                "protocol_sha256": existing.get("protocol_sha256"),
                "config_file_sha256": existing.get("config_file_sha256"),
                "config_object_sha256": existing.get("config_object_sha256"),
                "corpus_sha256": existing.get("corpus_sha256"),
            },
            "current": {
                "protocol_sha256": hashes["protocol_sha256"],
                "config_file_sha256": hashes["config_file_sha256"],
                "config_object_sha256": hashes["config_object_sha256"],
                "corpus_sha256": hashes["corpus_sha256"],
            },
        }
    )
    body = {
        key: value
        for key, value in existing.items()
        if key != "integrity"
    }
    body.update(
        {
            "status": "DEVIATION_RECORDED",
            "last_verified_at": utc_now(),
            "last_run_id": run_id,
            **hashes,
            "deviations": deviations,
        }
    )
    sealed = seal(
        body,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "protocol": input_record(PROTOCOL_RELATIVE, hashes["protocol_sha256"]),
            "config": input_record(CONFIG_RELATIVE, hashes["config_file_sha256"]),
        },
    )
    write_json(path, sealed)
    return {"lock": sealed, "verified": True, "deviation_recorded": True, "created": False}
