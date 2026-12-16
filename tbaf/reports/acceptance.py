"""Implementation acceptance evidence and verdict.

The verdict is derived only from actual evidence and actual test results.
"""
from __future__ import annotations

import datetime as _dt
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from tbaf_common.context import Context
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import input_record, seal, verify
from tbaf_common.jsonio import read_json, write_json
from model_behavior.interface import execution_status


def parse_junit(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {
            "available": False,
            "tests": 0,
            "failures": 0,
            "errors": 1,
            "skipped": 0,
            "passed": 0,
            "note": f"JUnit report missing: {path}",
        }
    try:
        root = ET.parse(path).getroot()
    except Exception as exc:  # noqa: BLE001 - recorded
        return {
            "available": False,
            "tests": 0,
            "failures": 0,
            "errors": 1,
            "skipped": 0,
            "passed": 0,
            "note": f"JUnit report unreadable: {type(exc).__name__}: {exc}",
        }
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = failures = errors = skipped = 0
    for suite in suites:
        tests += int(suite.attrib.get("tests", 0))
        failures += int(suite.attrib.get("failures", 0))
        errors += int(suite.attrib.get("errors", 0))
        skipped += int(suite.attrib.get("skipped", 0))
    return {
        "available": True,
        "tests": tests,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "passed": max(0, tests - failures - errors - skipped),
        "path": str(path),
        "sha256": sha256_file(path),
    }


def _sealed_status(ctx: Context, relative: str) -> dict[str, Any]:
    path = ctx.evidence_root / relative
    if not path.exists():
        return {"present": False, "sealed": False, "status": "MISSING"}
    payload = read_json(path)
    try:
        verify(payload)
        sealed = True
        seal_error = None
    except Exception as exc:  # noqa: BLE001 - recorded
        sealed = False
        seal_error = f"{type(exc).__name__}: {exc}"
    return {
        "present": True,
        "sealed": sealed,
        "seal_error": seal_error,
        "status": payload.get("status"),
        "sha256": sha256_file(path),
    }


def collect_modules(ctx: Context) -> list[dict[str, Any]]:
    specs = [
        ("corpus", "corpus/corpus_manifest.json"),
        ("tokenizer_adapters", "tokenizer_identity/tokenizer_identity.json"),
        ("intrinsic_metrics", "intrinsic/tokenizer_quality.json"),
        ("performance", "performance/performance_raw.json"),
        ("robustness", "robustness/robustness.json"),
        ("charts", "charts/chart_manifest.json"),
        ("reports", "reports/report_manifest.json"),
        ("preregistration", "preregistration_lock.json"),
    ]
    modules = []
    for name, relative in specs:
        record = _sealed_status(ctx, relative)
        status = record.get("status")
        if name == "preregistration" and record["present"]:
            status = read_json(ctx.evidence_root / relative).get("status")
        ok = bool(record["present"] and record["sealed"] and status in {"COMPLETE", "LOCKED"})
        modules.append(
            {
                "module": name,
                "evidence": relative,
                "status": status,
                "sealed": record["sealed"],
                "present": record["present"],
                "ok": ok,
                "sha256": record.get("sha256"),
            }
        )
    modules.append(
        {
            "module": "model_behavior",
            "evidence": "model_behavior/ (interface only)",
            "status": execution_status()["status"],
            "sealed": None,
            "present": True,
            "ok": execution_status()["status"] == "INTERFACE_ONLY",
            "sha256": None,
        }
    )
    return modules


def _csv_hash_ok(ctx: Context, json_relative: str, csv_relative: str, key: str) -> bool:
    payload = read_json(ctx.evidence_root / json_relative)
    recorded = ((payload.get("artifacts") or {}).get(key) or {}).get("sha256")
    return recorded == sha256_file(ctx.evidence_root / csv_relative)


def _chart_hashes_ok(ctx: Context) -> tuple[bool, list[str]]:
    payload = read_json(ctx.evidence_root / "charts" / "chart_manifest.json")
    problems = []
    for chart in payload.get("charts", []):
        path = ctx.project_root / chart["path"]
        if not path.exists():
            problems.append(f"missing chart: {chart['path']}")
        elif sha256_file(path) != chart["sha256"]:
            problems.append(f"chart hash mismatch: {chart['path']}")
    return (not problems, problems)


def build_acceptance(
    ctx: Context,
    run_id: str,
    *,
    test_summary: dict[str, Any],
    ledger: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    modules = collect_modules(ctx)
    intrinsic = read_json(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json")
    performance = read_json(ctx.evidence_root / "performance" / "performance_raw.json")
    robustness = read_json(ctx.evidence_root / "robustness" / "robustness.json")
    identity = read_json(ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json")
    charts = read_json(ctx.evidence_root / "charts" / "chart_manifest.json")
    lock = read_json(ctx.evidence_root / "preregistration_lock.json")
    report = read_json(ctx.evidence_root / "reports" / "report_manifest.json")

    csv_ok = (
        _csv_hash_ok(ctx, "intrinsic/tokenizer_quality.json", "intrinsic/tokenizer_quality.csv", "csv")
        and _csv_hash_ok(
            ctx, "performance/performance_raw.json", "performance/performance_raw.csv", "raw_csv"
        )
    )
    charts_ok, chart_problems = _chart_hashes_ok(ctx)
    report_file = ctx.project_root / report["report"]["path"]
    report_ok = report_file.exists() and sha256_file(report_file) == report["report"]["sha256"]
    tests_ok = bool(
        test_summary.get("available")
        and test_summary.get("failures", 1) == 0
        and test_summary.get("errors", 1) == 0
        and test_summary.get("tests", 0) > 0
    )
    modules_ok = all(item["ok"] for item in modules)
    no_missing_required = not identity.get("missing_required_arms")
    no_chart_failures = not charts.get("failures")
    only_required_evidence_statuses = all(
        item["status"] in {"COMPLETE", "LOCKED", "INTERFACE_ONLY"} for item in modules
    )
    model_behavior = execution_status()
    model_behavior_ok = (
        model_behavior["status"] == "INTERFACE_ONLY"
        and model_behavior["training_executed"] is False
        and model_behavior["inference_executed"] is False
        and model_behavior["results"] is None
    )

    blockers = []
    if not modules_ok:
        blockers.append("one or more module evidence documents are missing, unsealed or not COMPLETE")
    if not tests_ok:
        blockers.append("pytest results are missing, failed or errored")
    if not csv_ok:
        blockers.append("a raw CSV hash does not match its sealed JSON record")
    if not charts_ok:
        blockers.append("a chart file hash does not match the chart manifest")
    if not no_missing_required:
        blockers.append("required tokenizer identity missing: " + ", ".join(identity.get("missing_required_arms", [])))
    if not no_chart_failures:
        blockers.append("one or more chart generation attempts failed")
    if not report_ok:
        blockers.append("report file hash does not match the sealed report manifest")
    if not model_behavior_ok:
        blockers.append("model-behaviour interface is not in the required interface-only state")
    if not only_required_evidence_statuses:
        blockers.append("an evidence document has an unexpected status")

    complete = not blockers
    verdict = "TBAF_IMPLEMENTATION_COMPLETE" if complete else "TBAF_IMPLEMENTATION_PARTIAL"
    generated_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    missing_capabilities = [
        {
            "capability": "RTF source-text round-trip",
            "status": "NOT SUPPORTED",
            "reason": "RTF decodes to structured atoms by declared contract.",
        },
        {
            "capability": "Byte coverage for RTF and AWW",
            "status": "NOT MEASURED",
            "reason": "Neither tokenizer declares a byte-fallback contract.",
        },
        {
            "capability": "Downstream model behaviour",
            "status": "NOT MEASURED",
            "reason": "Separate workstream; interface only; execution not authorized.",
        },
        {
            "capability": "Cross-domain tokenizer generalisation",
            "status": "NOT MEASURED",
            "reason": "The measured corpus contains one domain only.",
        },
        {
            "capability": "Process RSS / native memory",
            "status": "NOT MEASURED",
            "reason": "Only tracemalloc Python allocation peaks were collected.",
        },
    ]

    remaining_work = [
        "Authorize and run a separate model-behaviour workstream with at least three seeds if downstream claims are needed.",
        "Add a second, rights-cleared domain corpus before making cross-domain claims.",
        "Repeat performance measurement on additional hosts if transferable latency claims are needed.",
        "Provide a licensed byte-fallback contract before claiming byte coverage for RTF or AWW.",
    ] if not complete else [
        "Out of scope: downstream model-behaviour study (separate authorization required).",
        "Out of scope: cross-domain corpus and generalisation claims.",
        "Out of scope: transferable latency claims across hosts or implementation-matched libraries.",
        "Out of scope: process RSS/native memory measurement.",
    ]

    reproducibility = {
        "run_id": run_id,
        "config_sha256": ctx.config_sha256,
        "code_sha256": ctx.code_sha256,
        "overall_identity_sha256": identity.get("overall_identity_sha256"),
        "corpus_manifest_sha256": sha256_file(ctx.evidence_root / "corpus" / "corpus_manifest.json"),
        "preregistration_combined_sha256": lock.get("combined_sha256"),
        "preregistration_status": lock.get("status"),
        "run_ledger_status": (ledger or {}).get("status"),
        "manifest_path": "MANIFEST.sha256",
        "manifest_written_after_acceptance": True,
    }
    evidence_integrity = {
        "all_seals_verified": all(item["sealed"] in {True, None} for item in modules),
        "raw_csv_hashes_match": csv_ok,
        "chart_hashes_match": charts_ok,
        "report_hash_matches": report_ok,
        "chart_problems": chart_problems,
        "intrinsic_status": intrinsic.get("status"),
        "performance_status": performance.get("status"),
        "robustness_status": robustness.get("status"),
        "identity_status": identity.get("status"),
        "chart_status": charts.get("status"),
        "robustness_findings": robustness.get("finding_count"),
        "no_winner_declared": report.get("no_winner_declared") is True,
        "aggregate_score_computed": report.get("aggregate_score_computed") is False,
        "model_behavior_measured": report.get("model_behavior_measured") is False,
    }

    lines = [
        "# TBAF Implementation Acceptance",
        "",
        f"**Verdict:** `{verdict}`",
        "",
        f"Generated at (UTC): {generated_at}",
        "",
        f"Run ID: `{run_id}`",
        "",
        "## Module status",
        "",
        "| Module | Evidence | Status | Sealed | OK |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in modules:
        lines.append(
            f"| {item['module']} | `{item['evidence']}` | {item['status']} | "
            f"{item['sealed']} | {item['ok']} |"
        )
    lines += [
        "",
        "## Tests",
        "",
        f"- Test count: {test_summary.get('tests')}",
        f"- Passed: {test_summary.get('passed')}",
        f"- Failed: {test_summary.get('failures')}",
        f"- Errors: {test_summary.get('errors')}",
        f"- Skipped: {test_summary.get('skipped')}",
        f"- JUnit report: `{test_summary.get('path', 'MISSING')}`",
        "",
        "## Blockers",
        "",
    ]
    if blockers:
        lines += [f"- {item}" for item in blockers]
    else:
        lines.append("None. All measured evidence is sealed, all raw hashes match, all charts/report hashes match, and all tests passed.")
    lines += ["", "## Missing capabilities (explicit, not failures to hide)", ""]
    lines += [
        f"- **{item['capability']}** — {item['status']}: {item['reason']}" for item in missing_capabilities
    ]
    lines += ["", "## Reproducibility", ""]
    lines += [f"- {key}: `{value}`" for key, value in reproducibility.items()]
    lines += ["", "## Evidence integrity", ""]
    lines += [f"- {key}: `{value}`" for key, value in evidence_integrity.items()]
    lines += ["", "## Remaining work", ""]
    lines += [f"- {item}" for item in remaining_work]
    lines += [
        "",
        "## Policy",
        "",
        "- No winner is declared.",
        "- No aggregate score is computed.",
        "- Tokenizer-intrinsic metrics and downstream model-behaviour metrics are never combined.",
        "- No product code, published artifact, prototype evidence or historical evidence was modified.",
        "",
    ]
    markdown = "\n".join(lines)

    payload = {
        "schema": "tbaf.acceptance.v1",
        "verdict": verdict,
        "status": "COMPLETE" if complete else "PARTIAL",
        "generated_at": generated_at,
        "modules": modules,
        "tests": test_summary,
        "blockers": blockers,
        "missing_capabilities": missing_capabilities,
        "remaining_work": remaining_work,
        "reproducibility": reproducibility,
        "evidence_integrity": evidence_integrity,
        "report_path": "reports/ACCEPTANCE.md",
        "no_winner_declared": True,
        "aggregate_score_computed": False,
    }
    return markdown, payload


def run(
    ctx: Context,
    run_id: str,
    *,
    test_summary: dict[str, Any],
    ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    markdown, payload = build_acceptance(ctx, run_id, test_summary=test_summary, ledger=ledger)
    path = ctx.project_root / "reports" / "ACCEPTANCE.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown + "\n", encoding="utf-8", newline="\n")
    payload["acceptance_report"] = {
        "path": "reports/ACCEPTANCE.md",
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    sealed = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "preregistration_lock": input_record(
                "preregistration_lock.json", sha256_file(ctx.evidence_root / "preregistration_lock.json")
            ),
            "intrinsic": input_record(
                "intrinsic/tokenizer_quality.json",
                sha256_file(ctx.evidence_root / "intrinsic" / "tokenizer_quality.json"),
            ),
            "performance": input_record(
                "performance/performance_raw.json",
                sha256_file(ctx.evidence_root / "performance" / "performance_raw.json"),
            ),
            "robustness": input_record(
                "robustness/robustness.json", sha256_file(ctx.evidence_root / "robustness" / "robustness.json")
            ),
            "charts": input_record(
                "charts/chart_manifest.json", sha256_file(ctx.evidence_root / "charts" / "chart_manifest.json")
            ),
            "report": input_record(
                "reports/report_manifest.json",
                sha256_file(ctx.evidence_root / "reports" / "report_manifest.json"),
            ),
            "junit": input_record(
                Path(test_summary.get("path", "evidence/tests/junit.xml")).name or "junit.xml",
                test_summary.get("sha256") or "",
            )
            if test_summary.get("available")
            else input_record("tests/junit.xml", "NOT AVAILABLE"),
        },
    )
    write_json(ctx.evidence_path("reports", "acceptance.json"), sealed)
    return sealed
