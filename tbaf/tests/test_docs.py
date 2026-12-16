"""Tests for required deliverables and their required content."""
from __future__ import annotations

import pytest

REQUIRED_DOCS = [
    "README.md",
    "ARCHITECTURE.md",
    "DEVELOPMENT_PLAN.md",
    "PREREGISTRATION_PROTOCOL.md",
]

REQUIRED_DIRS = [
    "corpus",
    "tokenizer_adapters",
    "intrinsic_metrics",
    "performance",
    "robustness",
    "charts",
    "reports",
    "model_behavior",
    "tests",
    "schemas",
    "configs",
]


@pytest.mark.parametrize("name", REQUIRED_DOCS)
def test_required_document_exists_and_is_substantial(ctx, name):
    path = ctx.project_root / name
    assert path.exists(), name
    text = path.read_text(encoding="utf-8")
    assert len(text) > 1000, name
    assert text.startswith("#"), name


@pytest.mark.parametrize("name", REQUIRED_DIRS)
def test_required_module_directory_exists(ctx, name):
    assert (ctx.project_root / name).is_dir(), name


def test_readme_states_scope_and_boundaries(ctx):
    text = (ctx.project_root / "README.md").read_text(encoding="utf-8")
    required = [
        "never declares a winner",
        "does **not** modify RTF, NRTF or AWW product code",
        "does **not** train",
        "NOT MEASURED",
        "No tokenizer is declared best",
        "model_behavior",
    ]
    for phrase in required:
        assert phrase in text, phrase


def test_architecture_documents_identity_isolation_and_sealing(ctx):
    text = (ctx.project_root / "ARCHITECTURE.md").read_text(encoding="utf-8")
    required = [
        "sequentially",
        "identity",
        "seal",
        "NOT MEASURED",
        "model behaviour",
        "winner",
    ]
    for phrase in required:
        assert phrase in text, phrase


def test_development_plan_records_verification_standard(ctx):
    text = (ctx.project_root / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
    required = [
        "Failure tests",
        "Schema validation",
        "Hash verification",
        "TBAF_IMPLEMENTATION_COMPLETE",
        "TBAF_IMPLEMENTATION_PARTIAL",
        "interface only",
    ]
    for phrase in required:
        assert phrase in text, phrase


def test_preregistration_protocol_declares_lock_policy(ctx):
    text = (ctx.project_root / "PREREGISTRATION_PROTOCOL.md").read_text(encoding="utf-8")
    lowered = text.lower()
    assert "lock" in lowered
    assert "deviation" in lowered
    assert (
        "at least five" in lowered
        or "≥5" in text
        or ">= 5" in text
        or "minimum 5" in lowered
    )


def test_manifest_documents_are_not_present_before_pipeline_finishes(ctx):
    # The manifest is written last by run_all.py. If it exists it must be a
    # well-formed SHA-256 manifest covering this project.
    path = ctx.project_root / "MANIFEST.sha256"
    if not path.exists():
        pytest.skip("MANIFEST.sha256 is written at the end of a full pipeline run")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    for line in lines[:20]:
        digest, _, rel = line.partition("  ")
        assert len(digest) == 64
        assert len(rel) > 0


def test_no_forbidden_winner_phrasing_in_generated_markdown(ctx):
    for name in ("README.md", "ARCHITECTURE.md", "DEVELOPMENT_PLAN.md"):
        text = (ctx.project_root / name).read_text(encoding="utf-8").lower()
        assert "is the winner" not in text
        assert "wins the benchmark" not in text
        assert "best tokenizer is" not in text
