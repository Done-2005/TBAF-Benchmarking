"""Tests for every JSON Schema and its conformance to sealed evidence."""
from __future__ import annotations

import json

import pytest

from tbaf_common.integrity import verify
from tbaf_common.jsonio import read_json
from tbaf_common.validation import validate

SCHEMA_FILES = [
    "corpus_manifest.schema.json",
    "tokenizer_identity.schema.json",
    "tokenizer_quality.schema.json",
    "performance_raw.schema.json",
    "robustness.schema.json",
    "chart_manifest.schema.json",
    "report_manifest.schema.json",
    "preregistration_lock.schema.json",
    "run_ledger.schema.json",
    "acceptance.schema.json",
]

EVIDENCE_TO_SCHEMA = {
    "corpus/corpus_manifest.json": "corpus_manifest.schema.json",
    "tokenizer_identity/tokenizer_identity.json": "tokenizer_identity.schema.json",
    "intrinsic/tokenizer_quality.json": "tokenizer_quality.schema.json",
    "performance/performance_raw.json": "performance_raw.schema.json",
    "robustness/robustness.json": "robustness.schema.json",
    "charts/chart_manifest.json": "chart_manifest.schema.json",
    "reports/report_manifest.json": "report_manifest.schema.json",
    "preregistration_lock.json": "preregistration_lock.schema.json",
}


@pytest.mark.parametrize("name", SCHEMA_FILES)
def test_schema_files_are_valid_json_schema_documents(ctx, name):
    path = ctx.project_root / "schemas" / name
    assert path.exists(), name
    schema = read_json(path)
    assert schema.get("$schema", "").startswith("https://json-schema.org/")
    assert schema.get("$id")
    assert schema.get("type") == "object"
    assert isinstance(schema.get("required"), list) and schema["required"]
    json.dumps(schema)


def test_config_schema_and_config_agree(ctx):
    config_schema = read_json(ctx.project_root / "CONFIG_SCHEMA.json")
    assert validate(ctx.config, config_schema) == []
    assert config_schema["properties"]["schema"]["const"] == "tbaf.config.v1"


def test_model_behavior_config_schema_is_independent():
    schema = read_json(
        __import__("model_behavior").CONFIG_SCHEMA_PATH
    )
    assert schema["$id"] == "tbaf.model_behavior_config.v1"
    assert "authorization" in schema["required"]
    assert "minimum_seeds" in schema["required"]


def test_each_sealed_evidence_document_validates(ctx):
    errors = {}
    for relative, schema_name in EVIDENCE_TO_SCHEMA.items():
        payload = read_json(ctx.evidence_root / relative)
        verify(payload)
        schema = read_json(ctx.project_root / "schemas" / schema_name)
        problems = validate(payload, schema)
        if problems:
            errors[relative] = problems
    assert errors == {}


def test_run_ledger_schema_accepts_and_rejects():
    schema = read_json(
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "schemas"
        / "run_ledger.schema.json"
    )
    good = {
        "schema": "tbaf.run_ledger.v1",
        "run_id": "r",
        "started_at": "t0",
        "finished_at": "t1",
        "status": "COMPLETE",
        "command": ["python", "run_all.py"],
        "stages": [
            {
                "name": "corpus",
                "status": "ok",
                "started_at": "t0",
                "finished_at": "t1",
                "exit_code": 0,
            }
        ],
        "environment": {},
        "hardware": {},
        "notes": [],
        "config_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "corpus_manifest_sha256": "c" * 64,
        "tokenizer_identity_sha256": {
            "overall_identity_sha256": "d" * 64,
            "per_arm": {},
        },
        "integrity": {},
    }
    assert validate(good, schema) == []
    bad = dict(good, status="UNKNOWN")
    assert validate(bad, schema)


def test_schemas_do_not_allow_a_winner_field():
    # The forbidden aggregate/winner vocabulary must not be a required or
    # declared property anywhere in the evidence schemas.
    for name in SCHEMA_FILES:
        text = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "schemas"
            / name
        ).read_text(encoding="utf-8")
        lowered = text.lower()
        assert '"winner"' not in lowered
        assert '"aggregate_score"' not in lowered.replace('"aggregate_score_computed"', "")
