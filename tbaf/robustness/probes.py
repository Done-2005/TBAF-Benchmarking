"""Robustness probes.

Probes exercise invalid IDs, malformed serialized state, empty/large inputs,
Unicode and adversarial strings, unsupported operations, determinism and
repeated encode/decode cycles. Failures and unexpected acceptances are recorded
verbatim; none are suppressed.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import traceback
from pathlib import Path
from typing import Any, Sequence

from tbaf_common.errors import UnsupportedOperation
from tbaf_common.hashing import sha256_json
from tokenizer_adapters.base import TokenizerAdapter

PROBE_TEXT = "The quick brown fox jumps over 13 lazy dogs — café 👩‍👩‍👧‍👦 مرحبا"
ADVERSARIAL_INPUTS = {
    "empty": "",
    "whitespace_only": "   \n\t\r  ",
    "single_word": "hello",
    "unicode_nfc": "café naïve résumé",
    "unicode_nfd": "cafe\u0301 nai\u0308ve re\u0301sume\u0301",
    "emoji_zwj": "👩‍👩‍👧‍👦 🏳️‍🌈 👨🏽‍🚀",
    "rtl_arabic": "مرحبا بالعالم",
    "combining_marks": "a\u0301\u0302\u0303 e\u0308\u0304",
    "control_characters": "a\x00b\x01c\x07d",
    "long_word": "a" * 1000,
    "mixed_scripts": "ASCII Ελληνικά 中文 العربية 🙂",
    "invalid_surrogate": "lone\ud800surrogate",
}


def _safe_call(function, *args, **kwargs) -> dict[str, Any]:
    try:
        value = function(*args, **kwargs)
        return {"status": "ok", "value": value}
    except Exception as exc:  # noqa: BLE001 - recorded
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list) and len(value) <= 32 and all(isinstance(item, (int, str)) for item in value):
        return value
    return repr(value)[:500]


def probe_invalid_ids(adapter: TokenizerAdapter, configured: Sequence[Any]) -> dict[str, Any]:
    vocabulary_size = adapter.vocab_size()
    values: list[Any] = list(configured) + [vocabulary_size, -1, 10**9]
    results = []
    for value in values:
        outcome = _safe_call(adapter.decode, [value])
        results.append(
            {
                "input": value,
                "input_type": type(value).__name__,
                "outcome": outcome["status"],
                "returned": _json_safe(outcome.get("value")),
                "error_type": outcome.get("error_type"),
                "message": outcome.get("message"),
            }
        )
    accepted = [item for item in results if item["outcome"] == "ok"]
    return {
        "probes": results,
        "accepted_count": len(accepted),
        "note": "Accepted invalid IDs are recorded as observations; a decoder is not required to raise by contract.",
    }


def _load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def probe_malformed_state(adapter: TokenizerAdapter) -> dict[str, Any]:
    if not (adapter.supports("save") and adapter.supports("load")):
        return {"status": "NOT SUPPORTED", "reason": "save/load are not declared capabilities"}

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="tbaf_state_") as directory:
        root = Path(directory)
        valid = root / "valid.json"
        save_outcome = _safe_call(adapter.save_state, valid)
        results["save_valid"] = {"outcome": save_outcome["status"], "error_type": save_outcome.get("error_type")}
        if save_outcome["status"] != "ok":
            return {"status": "SAVE_FAILED", "results": results}

        load_outcome = _safe_call(adapter.load_state, valid)
        results["load_valid"] = {
            "outcome": load_outcome["status"],
            "error_type": load_outcome.get("error_type"),
            "message": load_outcome.get("message"),
        }

        text = valid.read_text(encoding="utf-8")
        cases = {
            "empty_file": "",
            "truncated_file": text[: max(1, len(text) // 2)],
            "not_json": "{this is not json",
            "json_scalar": "\"a string\"",
            "null_json": "null",
            "wrong_version": None,
            "duplicate_ids": None,
        }

        try:
            payload = json.loads(text)
        except Exception:  # noqa: BLE001
            payload = None

        if isinstance(payload, dict):
            versioned = json.loads(json.dumps(payload))
            if "version" in versioned:
                versioned["version"] = "9.9.9"
            if "format_version" in versioned:
                versioned["format_version"] = 999
            cases["wrong_version"] = json.dumps(versioned)

            duplicated = json.loads(json.dumps(payload))
            mutation = None
            if isinstance(duplicated.get("stoi"), dict) and len(duplicated["stoi"]) > 1:
                keys = list(duplicated["stoi"])
                duplicated["stoi"][keys[0]] = duplicated["stoi"][keys[1]]
                mutation = "stoi_duplicate"
            elif isinstance(duplicated.get("vocab"), dict) and len(duplicated["vocab"]) > 1:
                keys = list(duplicated["vocab"])
                duplicated["vocab"][keys[0]] = duplicated["vocab"][keys[1]]
                mutation = "vocab_duplicate"
            elif isinstance(duplicated.get("merges"), list) and duplicated["merges"]:
                duplicated["merges"].append([999999, 999999, 3])
                mutation = "merges_invalid"
            cases["duplicate_ids"] = json.dumps(duplicated)
            results["duplicate_mutation"] = mutation

        for name, content in cases.items():
            if content is None:
                results[name] = {"outcome": "NOT APPLICABLE"}
                continue
            path = root / f"{name}.json"
            path.write_text(content, encoding="utf-8")
            outcome = _safe_call(adapter.load_state, path)
            results[name] = {
                "outcome": outcome["status"],
                "error_type": outcome.get("error_type"),
                "message": (outcome.get("message") or "")[:500],
                "unexpected_acceptance": outcome["status"] == "ok",
            }

        # Reload the valid state so the adapter remains usable after probes.
        _safe_call(adapter.load_state, valid)

    return {
        "status": "MEASURED",
        "results": results,
        "unexpected_acceptances": [
            name for name, item in results.items() if isinstance(item, dict) and item.get("unexpected_acceptance")
        ],
    }


def probe_inputs(adapter: TokenizerAdapter, large_text: str) -> dict[str, Any]:
    cases = dict(ADVERSARIAL_INPUTS)
    cases["large_input"] = large_text
    results: dict[str, Any] = {}
    for name, text in cases.items():
        encode = _safe_call(adapter.encode, text)
        entry: dict[str, Any] = {
            "input_characters": len(text),
            "input_bytes": len(text.encode("utf-8", errors="surrogatepass")),
            "encode": encode["status"],
            "error_type": encode.get("error_type"),
            "message": (encode.get("message") or "")[:500],
        }
        if encode["status"] == "ok":
            ids = encode["value"]
            entry["tokens"] = len(ids)
            entry["ids_are_ints"] = all(isinstance(value, int) and not isinstance(value, bool) for value in ids)
            entry["ids_non_negative"] = all(isinstance(value, int) and value >= 0 for value in ids)
            entry["ids_sha256"] = sha256_json(ids)
            decode = _safe_call(adapter.decode, ids)
            entry["decode"] = decode["status"]
            entry["decoded_characters"] = len(decode["value"]) if decode["status"] == "ok" else None
            entry["decode_error_type"] = decode.get("error_type")
            second = _safe_call(adapter.encode, text)
            entry["deterministic_encode"] = (
                second["status"] == "ok" and sha256_json(second["value"]) == entry["ids_sha256"]
            )
            round_trip = _safe_call(adapter.round_trip, text)
            if round_trip["status"] == "ok":
                entry["round_trip_status"] = round_trip["value"].get("status")
                entry["round_trip_exact"] = round_trip["value"].get("exact")
        results[name] = entry
    return results


def probe_unsupported_operations(adapter: TokenizerAdapter) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for operation in ("save", "load", "oov_report", "byte_fallback"):
        declared = adapter.supports(operation)
        entry: dict[str, Any] = {"declared_supported": declared}
        if not declared:
            try:
                adapter.require(operation)
                entry["require_outcome"] = "NO_ERROR_UNEXPECTED"
            except UnsupportedOperation as exc:
                entry["require_outcome"] = "REJECTED"
                entry["message"] = str(exc)
        results[operation] = entry
    return results


def probe_repeated_cycles(adapter: TokenizerAdapter, documents: Sequence[str], cycles: int) -> dict[str, Any]:
    results = []
    for document in list(documents)[:5]:
        first_ids = adapter.encode(document)
        hashes = {sha256_json(first_ids)}
        decoded_hashes = set()
        for _ in range(cycles):
            ids = adapter.encode(document)
            hashes.add(sha256_json(ids))
            decoded_hashes.add(sha256_json(adapter.decode(ids)))
        results.append(
            {
                "document_words": len(document.split()),
                "cycles": cycles,
                "encode_hashes_identical": len(hashes) == 1,
                "decode_hashes_identical": len(decoded_hashes) == 1,
            }
        )
    return {
        "cycles": cycles,
        "documents_checked": len(results),
        "all_encode_identical": all(item["encode_hashes_identical"] for item in results),
        "all_decode_identical": all(item["decode_hashes_identical"] for item in results),
        "results": results,
    }


def summarize(arm_id: str, probes: dict[str, Any]) -> dict[str, Any]:
    findings: list[str] = []
    malformed = probes.get("malformed_state", {})
    for name in malformed.get("unexpected_acceptances", []) if isinstance(malformed, dict) else []:
        findings.append(f"{arm_id}: malformed state '{name}' was unexpectedly accepted")
    if "inputs" in probes:
        for name, entry in probes["inputs"].items():
            if entry.get("encode") != "ok":
                findings.append(f"{arm_id}: encode failed for input '{name}' ({entry.get('error_type')})")
            if entry.get("decode") == "error":
                findings.append(f"{arm_id}: decode failed for input '{name}'")
            if entry.get("deterministic_encode") is False:
                findings.append(f"{arm_id}: encode was not deterministic for input '{name}'")
    cross = probes.get("cross_process")
    if isinstance(cross, dict) and cross.get("status") == "MEASURED" and not cross.get("match"):
        findings.append(f"{arm_id}: cross-process encode hash mismatch")
    if isinstance(cross, dict) and cross.get("status") == "ERROR":
        findings.append(f"{arm_id}: cross-process probe failed")
    return {
        "probe_count": len(probes),
        "findings": findings,
        "finding_count": len(findings),
    }


def hash_ids(ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for value in ids:
        digest.update(str(int(value)).encode("ascii"))
        digest.update(b",")
    return digest.hexdigest()
