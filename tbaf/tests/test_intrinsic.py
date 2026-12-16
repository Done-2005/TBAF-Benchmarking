"""Tests for intrinsic metric semantics and the no-zero-substitution rule."""
from __future__ import annotations

from tbaf_common.jsonio import read_csv
from intrinsic_metrics.metrics import (
    char_multiset_f1,
    classify_word,
    measure_split,
    not_measured_fields,
    sequence_similarity,
    word_multiset_f1,
)
from intrinsic_metrics.run import CSV_COLUMNS, flatten_row
from tokenizer_adapters.registry import load_adapter


def test_bpe_metrics_are_measured_with_byte_coverage(bpe_adapter, test_documents):
    metrics = measure_split(bpe_adapter, test_documents)
    assert metrics["documents"] == len(test_documents)
    assert metrics["source_words"] == 1200
    assert metrics["tokens"] > metrics["source_words"]
    assert metrics["tokens_per_100_words"] > 0
    assert metrics["unknown_token_rate"] == 0.0
    assert metrics["unknown_token_status"] == "MEASURED"
    assert metrics["byte_coverage"] == 1.0
    assert metrics["byte_coverage_status"] == "MEASURED_BY_CONSTRUCTION"
    assert metrics["source_word_oov"]["status"] == "NOT APPLICABLE"
    assert metrics["round_trip"]["status"] == "MEASURED"
    assert metrics["round_trip"]["exact_rate"] == 1.0
    assert metrics["word_form_coverage_status"] == "NOT APPLICABLE"


def test_char_metrics_expose_unseen_character_loss(char_adapter, test_documents):
    metrics = measure_split(char_adapter, test_documents)
    assert metrics["unknown_token_status"] == "MEASURED"
    assert metrics["unknown_token_rate"] > 0
    assert metrics["byte_coverage_status"] == "MEASURED"
    assert 0.0 < metrics["byte_coverage"] < 1.0
    assert metrics["round_trip"]["status"] == "MEASURED"
    assert metrics["round_trip"]["exact_rate"] < 1.0
    assert metrics["source_word_oov"]["status"] == "NOT APPLICABLE"


def test_aww_metrics_measure_closed_vocabulary_oov(aww_adapter, test_documents):
    metrics = measure_split(aww_adapter, test_documents)
    assert metrics["unknown_token_rate"] > 0
    assert metrics["source_word_oov"]["status"] == "MEASURED"
    assert metrics["source_word_oov"]["unique_unknown_types"] > 0
    assert 0.0 < metrics["source_word_oov"]["unknown_type_rate"] < 1.0
    assert metrics["source_word_oov"]["by_category"]
    assert metrics["byte_coverage"] is None
    assert metrics["byte_coverage_status"] == "NOT MEASURED"
    assert metrics["round_trip"]["status"] == "MEASURED"
    assert metrics["round_trip"]["exact_rate"] < 1.0


def test_rtf_published_round_trip_is_not_supported(ctx, definitions, train_documents, test_documents):
    adapter = load_adapter(ctx, definitions["rtf_published"])
    with adapter:
        adapter.fit(train_documents)
        metrics = measure_split(adapter, test_documents)
    assert metrics["round_trip"]["status"] == "NOT SUPPORTED"
    assert metrics["round_trip"]["exact_rate"] is None
    assert metrics["round_trip"]["exact_documents"] is None
    assert metrics["byte_coverage"] is None
    assert metrics["byte_coverage_status"] == "NOT MEASURED"
    assert metrics["source_word_oov"]["status"] == "NOT APPLICABLE"
    assert "derived_value_only_surface_text" in metrics["char_metrics"]["basis"]


def test_rtf_candidate_reports_native_oov_supplement(ctx, definitions, train_documents, test_documents):
    adapter = load_adapter(ctx, definitions["rtf_candidate"])
    with adapter:
        adapter.fit(train_documents)
        metrics = measure_split(adapter, test_documents)
    assert metrics["round_trip"]["status"] == "NOT SUPPORTED"
    assert metrics["adapter_native_oov_report"] is not None
    assert metrics["adapter_native_oov_report"]["status"] == "SUPPLEMENTAL"
    assert metrics["adapter_native_oov_report"]["documents_with_report"] == len(test_documents)


def test_not_measured_fields_are_explicit(bpe_adapter, char_adapter, test_documents):
    bpe_fields = not_measured_fields(measure_split(bpe_adapter, test_documents))
    char_fields = not_measured_fields(measure_split(char_adapter, test_documents))
    assert "word_form_coverage" in bpe_fields
    assert "source_word_oov" in bpe_fields
    assert "exact_round_trip_rate" not in bpe_fields
    assert "byte_coverage" not in bpe_fields
    assert "word_form_coverage" in char_fields
    assert "source_word_oov" in char_fields
    assert "exact_round_trip_rate" not in char_fields
    assert "byte_coverage" not in char_fields


def test_flatten_row_preserves_missing_as_not_measured(ctx, definitions, train_documents, test_documents):
    adapter = load_adapter(ctx, definitions["rtf_published"])
    with adapter:
        adapter.fit(train_documents)
        metrics = measure_split(adapter, test_documents)
    row = flatten_row("rtf_published", "published_baseline", "test", metrics, ["note"])
    assert row["exact_round_trip_rate"] == "NOT MEASURED"
    assert row["round_trip_status"] == "NOT SUPPORTED"
    assert row["byte_coverage"] == "NOT MEASURED"
    assert row["source_word_oov_unique_types"] == "NOT MEASURED"
    assert "exact_round_trip_rate" in row["not_measured_fields"]
    assert row["notes"] == "note"


def test_empty_document_set_does_not_crash_or_invent_values(bpe_adapter):
    metrics = measure_split(bpe_adapter, [])
    assert metrics["documents"] == 0
    assert metrics["tokens"] == 0
    assert metrics["tokens_per_100_words"] is None
    assert metrics["bytes_per_token"] is None
    assert metrics["char_metrics"]["mean_char_multiset_f1"] is None
    assert metrics["round_trip"]["status"] == "NOT MEASURED"
    assert metrics["first_decoded_document_sample"] is None


def test_similarity_and_preservation_helpers():
    assert sequence_similarity("abc", "abc") == 1.0
    assert sequence_similarity("abc", "abd") < 1.0
    assert char_multiset_f1("aabc", "abcc") == 0.75
    assert word_multiset_f1(["a", "b"], ["a", "b"]) == 1.0
    assert word_multiset_f1([], []) == 1.0


def test_word_classification_categories():
    assert classify_word("") == "empty"
    assert classify_word("hello") == "alphabetic"
    assert classify_word("123") == "numeric"
    assert classify_word("abc123") == "alphanumeric"
    assert classify_word("!!!") == "punctuation"
    assert classify_word("é") == "non_ascii"


def test_intrinsic_csv_matches_sealed_evidence(ctx, evidence):
    intrinsic = evidence["intrinsic"]
    rows = read_csv(ctx.evidence_root / "intrinsic" / "tokenizer_quality.csv")
    assert len(rows) == 15
    assert list(rows[0]) == CSV_COLUMNS
    assert intrinsic["status"] == "COMPLETE"
    assert intrinsic["failures"] == []
    assert intrinsic["artifacts"]["csv"]["sha256"]
    rtf_rows = [row for row in rows if row["arm_id"] == "rtf_published" and row["split"] == "test"]
    assert rtf_rows[0]["exact_round_trip_rate"] == "NOT MEASURED"
    assert rtf_rows[0]["round_trip_status"] == "NOT SUPPORTED"
    assert rtf_rows[0]["byte_coverage"] == "NOT MEASURED"
    assert "aggregate_score" not in intrinsic
    assert "winner" not in intrinsic
