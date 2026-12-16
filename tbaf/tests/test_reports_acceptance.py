"""Tests for report generation, acceptance logic and JUnit parsing."""
from __future__ import annotations

from pathlib import Path

import pytest

from reports.acceptance import build_acceptance, parse_junit
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import seal, verify
from tbaf_common.jsonio import read_json
from tbaf_common.validation import validate


def test_parse_junit_reads_counts(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite tests="3" failures="1" '
        'errors="0" skipped="1"></testsuite></testsuites>',
        encoding="utf-8",
    )
    summary = parse_junit(path)
    assert summary["available"] is True
    assert summary["tests"] == 3
    assert summary["failures"] == 1
    assert summary["errors"] == 0
    assert summary["skipped"] == 1
    assert summary["passed"] == 1
    assert summary["sha256"] == sha256_file(path)


def test_parse_junit_missing_file_is_not_silent_success(tmp_path):
    summary = parse_junit(tmp_path / "missing.xml")
    assert summary["available"] is False
    assert summary["errors"] == 1
    assert "missing" in summary["note"].lower()


def test_report_manifest_and_file_hash(ctx, evidence):
    report = evidence["report"]
    assert report["status"] == "COMPLETE"
    assert report["no_winner_declared"] is True
    assert report["aggregate_score_computed"] is False
    assert report["model_behavior_measured"] is False
    assert len(report["arms"]) == 5
    assert report["report"]["path"] == "reports/TBAF_REPORT.md"
    path = ctx.project_root / report["report"]["path"]
    assert path.exists()
    assert sha256_file(path) == report["report"]["sha256"]
    assert path.stat().st_size == report["report"]["bytes"]
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert len(text.splitlines()) == report["report"]["lines"]


def test_report_separates_measured_from_interpretation_and_missing(ctx):
    text = (ctx.project_root / "reports" / "TBAF_REPORT.md").read_text(encoding="utf-8")
    required = [
        "## Measured intrinsic results",
        "## Measured performance results",
        "## Measured robustness results",
        "## Interpretation",
        "## Hypotheses (not tested here)",
        "## Limitations and confounders",
        "## NOT MEASURED",
        "## Unanswered questions",
        "## Evidence integrity",
        "## Reproducibility",
        "No winner is declared.",
        "No aggregate score is computed.",
    ]
    for heading in required:
        assert heading in text
    assert "NOT SUPPORTED" in text
    assert "NOT APPLICABLE" in text
    assert "NOT MEASURED" in text
    assert "downstream model" in text.lower()


def test_report_does_not_declare_a_winner(ctx):
    text = (ctx.project_root / "reports" / "TBAF_REPORT.md").read_text(encoding="utf-8").lower()
    forbidden = [
        "is the winner",
        "wins the benchmark",
        "best tokenizer is",
        "best-performing tokenizer is",
        "overall score",
        "aggregate score of",
    ]
    for phrase in forbidden:
        assert phrase not in text


def test_build_acceptance_complete_when_evidence_and_tests_pass(ctx):
    test_summary = {
        "available": True,
        "tests": 10,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "passed": 10,
        "path": "evidence/tests/junit.xml",
        "sha256": "a" * 64,
    }
    markdown, payload = build_acceptance(ctx, "test-run", test_summary=test_summary)
    assert payload["verdict"] == "TBAF_IMPLEMENTATION_COMPLETE"
    assert payload["status"] == "COMPLETE"
    assert payload["blockers"] == []
    assert payload["no_winner_declared"] is True
    assert payload["aggregate_score_computed"] is False
    assert "TBAF_IMPLEMENTATION_COMPLETE" in markdown
    assert "No winner is declared." in markdown
    assert all(module["ok"] for module in payload["modules"])


def test_build_acceptance_partial_when_tests_fail(ctx):
    test_summary = {
        "available": True,
        "tests": 10,
        "failures": 2,
        "errors": 0,
        "skipped": 0,
        "passed": 8,
        "path": "evidence/tests/junit.xml",
        "sha256": "b" * 64,
    }
    _, payload = build_acceptance(ctx, "test-run", test_summary=test_summary)
    assert payload["verdict"] == "TBAF_IMPLEMENTATION_PARTIAL"
    assert payload["status"] == "PARTIAL"
    assert any("pytest" in blocker for blocker in payload["blockers"])


def test_build_acceptance_payload_validates_against_schema(ctx):
    test_summary = {
        "available": True,
        "tests": 1,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "passed": 1,
        "path": "evidence/tests/junit.xml",
        "sha256": "c" * 64,
    }
    _, payload = build_acceptance(ctx, "test-run", test_summary=test_summary)
    sealed = seal(
        payload,
        run_id="test-run",
        config_sha256=ctx.config_sha256,
        code_sha256="d" * 64,
    )
    schema = read_json(ctx.project_root / "schemas" / "acceptance.schema.json")
    assert validate(sealed, schema) == []


def test_run_ledger_is_sealed_and_records_per_run_identity(ctx):
    path = ctx.evidence_root / "run_ledger.json"
    if not path.exists():
        pytest.skip("run_ledger.json is written after the test suite during a pipeline run")
    payload = read_json(path)
    schema = read_json(ctx.project_root / "schemas" / "run_ledger.schema.json")
    assert validate(payload, schema) == []
    integrity = verify(payload)
    assert integrity["run_id"] == payload["run_id"]
    assert payload["config_sha256"]
    assert payload["code_sha256"]
    assert isinstance(payload["command"], list) and payload["command"]
    assert payload["environment"] and payload["hardware"]
    assert payload["corpus_manifest_sha256"]
    assert payload["tokenizer_identity_sha256"]["overall_identity_sha256"]
    for stage in payload["stages"]:
        assert isinstance(stage["exit_code"], int)
    for key, record in integrity["inputs"].items():
        root = ctx.project_root if key == "config" else ctx.evidence_root
        assert sha256_file(root / record["path"]) == record["sha256"], key


def test_acceptance_evidence_when_present(ctx):
    path = ctx.evidence_root / "reports" / "acceptance.json"
    if not path.exists():
        pytest.skip("acceptance.json is written after the test suite during a pipeline run")
    payload = read_json(path)
    assert payload["verdict"] in {
        "TBAF_IMPLEMENTATION_COMPLETE",
        "TBAF_IMPLEMENTATION_PARTIAL",
    }
    assert payload["tests"]["tests"] > 0
    assert payload["tests"]["failures"] == 0
    assert payload["tests"]["errors"] == 0
    report_path = ctx.project_root / payload["acceptance_report"]["path"]
    assert report_path.exists()
    assert sha256_file(report_path) == payload["acceptance_report"]["sha256"]
