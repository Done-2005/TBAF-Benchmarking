"""Tests for robustness probes and preservation of failures/findings."""
from __future__ import annotations

import copy

from tbaf_common.documents import split_text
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


def test_invalid_ids_are_recorded_for_bpe(bpe_adapter, ctx):
    result = probe_invalid_ids(bpe_adapter, ctx.config["robustness"]["invalid_ids"])
    assert result["accepted_count"] == 0
    assert len(result["probes"]) >= len(ctx.config["robustness"]["invalid_ids"])
    for probe in result["probes"]:
        assert probe["outcome"] == "error"
        assert probe["error_type"] == "ValueError"


def test_rtf_published_unexpected_acceptances_are_recorded_not_hidden(
    ctx, definitions, train_documents
):
    adapter = load_adapter(ctx, definitions["rtf_published"])
    with adapter:
        adapter.fit(train_documents)
        result = probe_invalid_ids(adapter, [-1, 10**9, True, "5", 1.5, None])
    accepted = [probe for probe in result["probes"] if probe["outcome"] == "ok"]
    rejected = [probe for probe in result["probes"] if probe["outcome"] == "error"]
    assert accepted
    assert rejected
    assert result["accepted_count"] == len(accepted)


def test_malformed_state_is_probed_and_recorded(ctx, definitions, train_documents):
    adapter = load_adapter(ctx, definitions["char_reference"])
    with adapter:
        adapter.fit(train_documents)
        result = probe_malformed_state(adapter)
    assert result["status"] == "MEASURED"
    assert result["results"]["save_valid"]["outcome"] == "ok"
    assert result["results"]["load_valid"]["outcome"] == "ok"
    for name in ("empty_file", "truncated_file", "not_json", "json_scalar", "null_json", "wrong_version"):
        assert result["results"][name]["outcome"] == "error", name
    assert isinstance(result["unexpected_acceptances"], list)


def test_input_probes_preserve_encode_failure(bpe_adapter, ctx):
    large_text = split_text(ctx, "test") * 20
    result = probe_inputs(bpe_adapter, large_text)
    assert result["empty"]["encode"] == "ok"
    assert result["empty"]["tokens"] >= 1
    assert result["large_input"]["encode"] == "ok"
    assert result["large_input"]["tokens"] > 1000
    assert result["large_input"]["deterministic_encode"] is True
    assert result["invalid_surrogate"]["encode"] == "error"
    assert result["invalid_surrogate"]["error_type"] == "UnicodeEncodeError"
    assert result["long_word"]["encode"] == "ok"


def test_unsupported_operations_are_explicit(ctx, definitions, train_documents):
    adapter = load_adapter(ctx, definitions["aww_candidate"])
    with adapter:
        adapter.fit(train_documents)
        result = probe_unsupported_operations(adapter)
    for operation in ("save", "load"):
        assert result[operation]["declared_supported"] is True
    for operation in ("oov_report", "byte_fallback"):
        assert result[operation]["declared_supported"] is False
        assert result[operation]["require_outcome"] == "REJECTED"


def test_repeated_cycles_are_deterministic(bpe_adapter, train_documents):
    result = probe_repeated_cycles(bpe_adapter, train_documents[:3], 5)
    assert result["documents_checked"] == 3
    assert result["all_encode_identical"] is True
    assert result["all_decode_identical"] is True


def test_summarize_reports_failed_inputs_and_cross_process_mismatch():
    probes = {
        "inputs": {"bad": {"encode": "error", "error_type": "UnicodeEncodeError"}},
        "cross_process": {"status": "MEASURED", "match": False},
    }
    summary = summarize("arm", probes)
    assert summary["probe_count"] == 2
    assert any("encode failed for input 'bad'" in item for item in summary["findings"])
    assert any("cross-process encode hash mismatch" in item for item in summary["findings"])
    assert summary["finding_count"] == len(summary["findings"])


def test_hash_ids_is_stable():
    assert hash_ids([1, 2, 3]) == hash_ids([1, 2, 3])
    assert hash_ids([1, 2, 3]) != hash_ids([1, 2, 4])


def test_probe_text_contains_unicode_and_was_not_mangled():
    assert isinstance(PROBE_TEXT, str)
    assert any(ord(character) > 127 for character in PROBE_TEXT)
    assert "quick brown fox" in PROBE_TEXT


def test_robustness_evidence_preserves_findings_and_cross_process_results(evidence):
    robustness = evidence["robustness"]
    assert robustness["status"] == "COMPLETE"
    assert robustness["failures"] == []
    assert robustness["missing_required_arms"] == []
    assert set(robustness["results"]) == {
        "rtf_published",
        "rtf_candidate",
        "aww_candidate",
        "bpe_reference",
        "char_reference",
    }
    assert robustness["finding_count"] == len(robustness["findings"])
    assert robustness["finding_count"] > 0
    for arm, result in robustness["results"].items():
        cross = result["probes"]["cross_process"]
        assert cross["status"] == "MEASURED", arm
        assert cross["match"] is True, arm
        assert result["probes"]["repeated_cycles"]["all_encode_identical"] is True
        assert result["summary"]["finding_count"] == len(result["summary"]["findings"])
    assert any("unexpectedly accepted" in finding for finding in robustness["findings"])
    assert any(
        "invalid_surrogate" in finding for finding in robustness["findings"]
    )
