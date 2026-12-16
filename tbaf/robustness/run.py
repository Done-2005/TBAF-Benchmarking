"""Robustness evidence generation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

from tbaf_common.context import Context
from tbaf_common.documents import documents_for_split, split_text
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import input_record, seal
from tbaf_common.jsonio import write_json
from tbaf_common.runrecord import failure_details
from robustness.probes import (
    PROBE_TEXT,
    hash_ids,
    probe_inputs,
    probe_invalid_ids,
    probe_malformed_state,
    probe_repeated_cycles,
    probe_unsupported_operations,
    summarize,
)
from tokenizer_adapters.registry import load_adapter


def cross_process_probe(ctx: Context, arm_id: str, parent_ids: list[int]) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "robustness.child_encode",
        "--project-root",
        str(ctx.project_root),
        "--arm-id",
        arm_id,
    ]
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = "0"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONPATH"] = str(ctx.project_root) + os.pathsep + environment.get("PYTHONPATH", "")
    try:
        completed = subprocess.run(
            command,
            cwd=str(ctx.project_root),
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception as exc:  # noqa: BLE001 - recorded
        return {
            "status": "ERROR",
            "command": command,
            "error": failure_details(exc),
        }

    parsed = None
    parse_error = None
    for line in reversed(completed.stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            break
        except json.JSONDecodeError as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
    parent_hash = hash_ids(parent_ids)
    child_hash = (parsed or {}).get("ids_sha256")
    return {
        "status": "MEASURED" if completed.returncode == 0 and parsed is not None else "ERROR",
        "command": command,
        "returncode": completed.returncode,
        "parent_ids_sha256": parent_hash,
        "child_ids_sha256": child_hash,
        "match": bool(child_hash is not None and child_hash == parent_hash),
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "parse_error": parse_error,
    }


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    identity = ctx.load_sealed("tokenizer_identity/tokenizer_identity.json")
    ctx.load_sealed("intrinsic/tokenizer_quality.json")
    ctx.load_sealed("performance/performance_raw.json")

    loaded_ids = {arm["arm_id"] for arm in identity.get("arms", [])}
    train_documents = documents_for_split(ctx, ctx.config["fitting"]["split"])
    large_text = split_text(ctx, "test") * int(ctx.config["robustness"]["large_input_repeat"])
    cycles = int(ctx.config["robustness"]["repeated_encode_cycles"])

    results: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    findings: list[str] = []

    for definition in ctx.config["arms"]:
        arm_id = definition["arm_id"]
        if arm_id not in loaded_ids:
            failures.append(
                {
                    "arm_id": arm_id,
                    "stage": "not_loaded_at_identity",
                    "error": {"type": "NotLoaded", "message": "arm was not loaded during identity construction"},
                }
            )
            continue
        adapter = load_adapter(ctx, definition)
        try:
            with adapter:
                adapter.fit(train_documents)
                probes: dict[str, Any] = {
                    "invalid_ids": probe_invalid_ids(adapter, ctx.config["robustness"]["invalid_ids"]),
                    "malformed_state": probe_malformed_state(adapter),
                    "inputs": probe_inputs(adapter, large_text),
                    "unsupported_operations": probe_unsupported_operations(adapter),
                    "repeated_cycles": probe_repeated_cycles(adapter, train_documents, cycles),
                }
                if ctx.config["robustness"]["cross_process_arm_check"]:
                    probes["cross_process"] = cross_process_probe(ctx, arm_id, adapter.encode(PROBE_TEXT))
                results[arm_id] = {
                    "role": definition["role"],
                    "identity_status": definition.get("identity_status"),
                    "probes": probes,
                    "summary": summarize(arm_id, probes),
                }
                findings.extend(results[arm_id]["summary"]["findings"])
        except Exception as exc:  # noqa: BLE001 - recorded, never suppressed
            failures.append({"arm_id": arm_id, "stage": "probe_execution", "error": failure_details(exc)})

    required = [definition["arm_id"] for definition in ctx.config["arms"] if definition.get("required")]
    missing_required = [arm_id for arm_id in required if arm_id not in results]
    payload = {
        "schema": "tbaf.robustness.v1",
        "status": "COMPLETE" if not failures and not missing_required else "PARTIAL",
        "probes": {
            "invalid_ids_configured": ctx.config["robustness"]["invalid_ids"],
            "large_input_repeat": ctx.config["robustness"]["large_input_repeat"],
            "repeated_cycles": cycles,
            "cross_process_arm_check": bool(ctx.config["robustness"]["cross_process_arm_check"]),
            "cross_process_probe_text": PROBE_TEXT,
            "adversarial_inputs": sorted(
                {
                    "empty",
                    "whitespace_only",
                    "unicode_nfc",
                    "unicode_nfd",
                    "emoji_zwj",
                    "rtl_arabic",
                    "combining_marks",
                    "control_characters",
                    "long_word",
                    "mixed_scripts",
                    "invalid_surrogate",
                    "large_input",
                }
            ),
        },
        "results": results,
        "failures": failures,
        "missing_required_arms": missing_required,
        "findings": findings,
        "finding_count": len(findings),
        "notes": [
            "Expected-error probes are recorded as observations, not hidden.",
            "Malformed serialized states are expected to be rejected; acceptance is reported as an unexpected acceptance.",
            "Cross-process checks use a fresh Python process with PYTHONHASHSEED=0.",
            "No probe result is converted into a quality score.",
        ],
    }
    sealed = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "tokenizer_identity": input_record(
                "tokenizer_identity/tokenizer_identity.json",
                sha256_file(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"),
            ),
            "intrinsic": input_record(
                "intrinsic/tokenizer_quality.json",
                sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
            ),
            "performance": input_record(
                "performance/performance_raw.json",
                sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
            ),
            "config": input_record(
                "configs/tbaf_config.json", sha256_file(ctx.project_root / "configs" / "tbaf_config.json")
            ),
        },
    )
    write_json(ctx.evidence_path("robustness", "robustness.json"), sealed)
    return sealed
