"""Assemble Workstream B structured evidence outputs from raw run artifacts.

Reads only Workstream B artifacts (no package imports). Produces the required
spec outputs plus supporting registers. Narrative reports are written separately.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
ROOT = WS.parents[2]
PLAN_LOCK = ROOT / "evidence" / "phase10" / "planning" / "pre_execution_locks" / "FUNCTIONAL_TEST_PLAN_LOCK.json"
CORPUS = ROOT / "evidence" / "phase9" / "stage_d" / "datasets" / "corpus.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


rtf_cases = load(WS / "rtf" / "cases_rtf.json")
nrtf_cases = load(WS / "nrtf" / "cases_nrtf.json")
rtf_reg = load(WS / "regression" / "regression_rtf_summary.json")
nrtf_reg = load(WS / "regression" / "regression_nrtf_summary.json")
rtf_fit_attr = load(WS / "rtf_failure" / "RTF_FIT_ERROR_ATTRIBUTION.json")
nrtf_b08 = load(WS / "nrtf" / "NRTF_B08_IDEMPOTENCE_ATTRIBUTION.json")
fixtures = load(WS / "fixtures" / "FIXTURES.json")
fixtures_sha = sha256_file(WS / "fixtures" / "FIXTURES.json")

# ---- required: copy the controlling plan lock into the evidence package ----
lock_dst = WS / "FUNCTIONAL_TEST_PLAN_LOCK.json"
shutil.copyfile(PLAN_LOCK, lock_dst)

# ---- per-package functional results ----
def package_results(cases_doc: dict, b08_attr: dict | None) -> dict:
    out = {
        "schema": "phase10.workstream_b.functional_results.v1",
        "adapter": cases_doc["adapter"],
        "summary": cases_doc["summary"],
        "fit": cases_doc["fit"],
        "apicontract": cases_doc["apicontract"],
        "attribution_refs": [],
        "cases": cases_doc["results"],
    }
    if b08_attr is not None:
        out["attribution_refs"].append({
            "case_id": "B08_idempotence_unicode",
            "classification": b08_attr["classification"]["category"],
            "is_tokenizer_defect": b08_attr["classification"]["is_tokenizer_defect"],
            "silent_corruption": b08_attr["classification"]["silent_corruption"],
            "evidence": "nrtf/NRTF_B08_IDEMPOTENCE_ATTRIBUTION.json",
        })
    return out


dump(WS / "rtf" / "RTF_FUNCTIONAL_RESULTS.json", package_results(rtf_cases, None))
dump(WS / "nrtf" / "NRTF_FUNCTIONAL_RESULTS.json", package_results(nrtf_cases, nrtf_b08))

# ---- API contract records ----
dump(WS / "API_CONTRACT_RECORDS.json", {
    "schema": "phase10.workstream_b.api_contracts.v1",
    "note": "RTF and NRTF are recorded independently; no interchangeability is assumed.",
    "rtf": {"fit": rtf_cases["fit"], "apicontract": rtf_cases["apicontract"]},
    "nrtf": {"fit": nrtf_cases["fit"], "apicontract": nrtf_cases["apicontract"]},
})

# ---- comparison matrix (normalized fields only) ----
rtf_by_id = {r["case_id"]: r for r in rtf_cases["results"]}
nrtf_by_id = {r["case_id"]: r for r in nrtf_cases["results"]}
all_ids = [c["case_id"] for c in fixtures["cases"]]
matrix = WS / "FUNCTIONAL_COMPARISON_MATRIX.csv"
with matrix.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "case_id", "category", "op",
        "rtf_status", "rtf_contract_type", "rtf_encode_ok", "rtf_decode_ok",
        "rtf_token_count", "rtf_duration_ms",
        "nrtf_status", "nrtf_contract_type", "nrtf_encode_ok", "nrtf_decode_ok",
        "nrtf_token_count", "nrtf_duration_ms", "note",
    ])
    for cid in all_ids:
        a = rtf_by_id[cid]
        b = nrtf_by_id[cid]
        note = ""
        if a["status"] != b["status"]:
            note = "status differs by declared contract"
        w.writerow([
            cid, a["category"], a["op"],
            a["status"], a.get("roundtrip_contract_type"), a.get("encode_ok"), a.get("decode_ok"),
            a.get("token_count"), a.get("duration_ms"),
            b["status"], b.get("roundtrip_contract_type"), b.get("encode_ok"), b.get("decode_ok"),
            b.get("token_count"), b.get("duration_ms"), note,
        ])

# ---- regression results ----
dump(WS / "REGRESSION_RESULTS.json", {
    "schema": "phase10.workstream_b.regression.v1",
    "baseline_suite": "Stage D Cycle 2 Suite 1 (58/58)",
    "result": {
        "rtf": rtf_reg,
        "nrtf": nrtf_reg,
    },
    "both_match_baseline": bool(rtf_reg.get("matches_baseline_58_58") and nrtf_reg.get("matches_baseline_58_58")),
})

# ---- resource / limit results ----
def resource_slice(doc: dict) -> list[dict]:
    keep = {"B-05", "B-06", "B-12"}
    rows = []
    for r in doc["results"]:
        if r["category"] in keep:
            rows.append({
                "case_id": r["case_id"], "category": r["category"], "op": r["op"],
                "status": r["status"], "duration_ms": r.get("duration_ms"),
                "token_count": r.get("token_count"),
                "peak_rss_bytes": r.get("peak_rss_bytes"),
                "rss_source": r.get("rss_source"),
                "timeout_seconds": r.get("timeout_seconds"),
                "input_len_bytes": r.get("input_len_bytes"),
                "details": r.get("details"),
            })
    return rows


dump(WS / "RESOURCE_LIMIT_RESULTS.json", {
    "schema": "phase10.workstream_b.resource_limits.v1",
    "limits": {
        "global_suite_wall_seconds": 1800,
        "global_process_rss_mb": 1024,
        "b05_wall_seconds": 120, "b06_wall_seconds": 120,
        "b12_wall_seconds": 180, "b12_repeated_calls": 10000,
        "b12_line_chars": 1048576,
    },
    "rtf": {
        "suite_wall_seconds": rtf_cases["summary"]["suite_wall_seconds"],
        "suite_wall_within_limit": rtf_cases["summary"]["suite_wall_within_limit"],
        "max_observed_peak_rss_bytes": rtf_cases["summary"]["max_observed_peak_rss_bytes"],
        "rows": resource_slice(rtf_cases),
    },
    "nrtf": {
        "suite_wall_seconds": nrtf_cases["summary"]["suite_wall_seconds"],
        "suite_wall_within_limit": nrtf_cases["summary"]["suite_wall_within_limit"],
        "max_observed_peak_rss_bytes": nrtf_cases["summary"]["max_observed_peak_rss_bytes"],
        "rows": resource_slice(nrtf_cases),
    },
})

# ---- failed / skipped / unavailable register ----
register = []
for adapter, doc in (("rtf", rtf_cases), ("nrtf", nrtf_cases)):
    for r in doc["results"]:
        if r["status"] == "PASS":
            continue
        entry = {
            "adapter": adapter, "case_id": r["case_id"], "category": r["category"],
            "observed_status": r["status"],
            "exception_type": r.get("exception_type"),
            "exception_message_redacted": r.get("exception_message_redacted"),
            "details": r.get("details"),
        }
        if r["case_id"] == "B08_idempotence_unicode":
            entry["classification"] = nrtf_b08["classification"]["category"]
            entry["is_tokenizer_defect"] = nrtf_b08["classification"]["is_tokenizer_defect"]
            entry["attribution_evidence"] = "nrtf/NRTF_B08_IDEMPOTENCE_ATTRIBUTION.json"
        elif r["status"] == "CONTRACT_NOT_APPLICABLE":
            entry["classification"] = "CONTRACT_NOT_APPLICABLE"
            entry["is_tokenizer_defect"] = False
        else:
            entry["classification"] = "UNRESOLVED"
            entry["is_tokenizer_defect"] = None
        register.append(entry)

dump(WS / "FAILED_SKIPPED_UNAVAILABLE_REGISTER.json", {
    "schema": "phase10.workstream_b.nonpassing_register.v1",
    "skipped": [],
    "unavailable": [],
    "unresolved": [e for e in register if e.get("classification") == "UNRESOLVED"],
    "contract_not_applicable": [e for e in register if e.get("classification") == "CONTRACT_NOT_APPLICABLE"],
    "attributed_nonpassing": [e for e in register if e.get("classification") not in ("UNRESOLVED", "CONTRACT_NOT_APPLICABLE")],
    "rtf_fit_error_attribution": {
        "classification": rtf_fit_attr["classification"]["category"],
        "is_tokenizer_defect": rtf_fit_attr["classification"]["is_tokenizer_defect"],
        "evidence": "rtf_failure/RTF_FIT_ERROR_ATTRIBUTION.json",
    },
    "all_entries": register,
})

# ---- execution environment ----
def venv_info(adapter: str) -> dict:
    fit = (rtf_cases if adapter == "rtf" else nrtf_cases)["fit"]
    return {
        "adapter": adapter,
        "python_executable": fit["provenance"]["sys_executable"],
        "package": fit["package"],
        "package_version": fit["package_version"],
        "module_file": fit["module_file"],
        "dist_name": fit["provenance"]["dist_name"],
        "dist_version": fit["provenance"]["dist_version"],
        "direct_url_sha256": fit["provenance"]["direct_url"]["archive_info"]["hash"],
        "vocab_size": fit["vocab_size"],
        "snapshot_sha256": fit["snapshot_sha256"],
    }


dump(WS / "EXECUTION_ENVIRONMENT.json", {
    "schema": "phase10.workstream_b.environment.v1",
    "generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
    "host": {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "host_python": sys.version,
        "host_python_executable": sys.executable,
    },
    "fixtures": {
        "path": str(WS / "fixtures" / "FIXTURES.json"),
        "sha256": fixtures_sha,
        "case_count": fixtures["case_count"],
        "categories": fixtures["categories"],
        "corpus_path": fixtures["corpus"]["path"],
        "corpus_sha256": fixtures["corpus"]["sha256"],
        "train_doc_count": fixtures["corpus"]["train_doc_count"],
    },
    "venvs": {"rtf": venv_info("rtf"), "nrtf": venv_info("nrtf")},
    "memory_measurement": "Windows GetProcessMemoryInfo PeakWorkingSetSize (worker self-sample); peak_rss_bytes",
})

print(json.dumps({"ok": True, "outputs": [
    "FUNCTIONAL_TEST_PLAN_LOCK.json", "rtf/RTF_FUNCTIONAL_RESULTS.json",
    "nrtf/NRTF_FUNCTIONAL_RESULTS.json", "API_CONTRACT_RECORDS.json",
    "FUNCTIONAL_COMPARISON_MATRIX.csv", "REGRESSION_RESULTS.json",
    "RESOURCE_LIMIT_RESULTS.json", "FAILED_SKIPPED_UNAVAILABLE_REGISTER.json",
    "EXECUTION_ENVIRONMENT.json"]}, indent=2))
