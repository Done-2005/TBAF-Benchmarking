"""Payload sealing and verification.

Every evidence document is sealed with:

* the run ID that produced it,
* the config and code hashes in force at production time,
* the hashes of every input document it consumed,
* a self-hash over the payload excluding the self-hash field.

Downstream modules verify the seal before using an upstream document, so a
stale or hand-edited evidence file cannot silently enter a later stage.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

from .errors import HashMismatchError
from .hashing import sha256_json


def _body_without_self_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    body = copy.deepcopy(dict(payload))
    integrity = body.get("integrity")
    if isinstance(integrity, dict):
        integrity.pop("payload_sha256", None)
    return body


def seal(
    payload: Mapping[str, Any],
    *,
    run_id: str,
    config_sha256: str,
    code_sha256: str,
    inputs: Mapping[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    body = copy.deepcopy(dict(payload))
    body["integrity"] = {
        "run_id": run_id,
        "config_sha256": config_sha256,
        "code_sha256": code_sha256,
        "inputs": copy.deepcopy(dict(inputs or {})),
        "notes": list(notes or []),
    }
    body["integrity"]["payload_sha256"] = sha256_json(_body_without_self_hash(body))
    return body


def verify(payload: Mapping[str, Any]) -> dict[str, Any]:
    integrity = payload.get("integrity")
    if not isinstance(integrity, dict):
        raise HashMismatchError("payload has no integrity block")
    recorded = integrity.get("payload_sha256")
    actual = sha256_json(_body_without_self_hash(payload))
    if recorded != actual:
        raise HashMismatchError(f"payload self-hash mismatch: recorded={recorded!r} actual={actual!r}")
    return dict(integrity)


def input_record(path: str, sha256: str) -> dict[str, str]:
    return {"path": path, "sha256": sha256}
