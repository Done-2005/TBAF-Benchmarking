"""Tests for tokenizer adapters, identity separation and hash enforcement."""
from __future__ import annotations

import copy
import sys
import unicodedata

import pytest

from tbaf_common.errors import HashMismatchError, UnsupportedOperation
from tbaf_common.hashing import sha256_json
from tokenizer_adapters.registry import load_adapter


def test_rtf_wheels_load_as_separate_identities(ctx, definitions, train_documents):
    published = load_adapter(ctx, definitions["rtf_published"])
    with published:
        published.fit(train_documents)
        assert published.version == "0.2.1"
        published_vocab_hash = published.state_hash()
        published_vocab_size = published.vocab_size()
        assert published.supports("oov_report") is False
        assert published.round_trip("hello world")["status"] == "NOT SUPPORTED"
    assert "rtf" not in sys.modules

    candidate = load_adapter(ctx, definitions["rtf_candidate"])
    with candidate:
        candidate.fit(train_documents)
        assert candidate.version == "0.2.2-rc1"
        assert candidate.supports("oov_report") is True
        assert candidate.state_hash() != published_vocab_hash
        assert candidate.vocab_size() != published_vocab_size
    assert "rtf" not in sys.modules


def test_rtf_decode_is_structured_not_source_text(ctx, definitions, train_documents):
    adapter = load_adapter(ctx, definitions["rtf_published"])
    with adapter:
        adapter.fit(train_documents)
        ids = adapter.encode("hello world")
        decoded = adapter.decode(ids)
        assert "T:" in decoded
        assert "R:" in decoded
        assert "V:world" in decoded
        round_trip = adapter.round_trip("hello world")
        assert round_trip["status"] == "NOT SUPPORTED"
        assert round_trip["exact"] is None
        surface = adapter.surface_text(ids)
        assert "T:" not in surface
        assert "R:" not in surface
        assert "world" in surface


def test_rtf_candidate_native_oov_report_is_supplemental(ctx, definitions, train_documents):
    adapter = load_adapter(ctx, definitions["rtf_candidate"])
    with adapter:
        adapter.fit(train_documents)
        report = adapter.native_oov_report("hello world")
        assert report is not None
        assert "oov_count" in report
        assert "unique_oov_units" in report
        assert "total_units" in report


def test_bpe_reference_is_exact_and_has_byte_fallback(bpe_adapter):
    for text in ("hello world", "café", "日本語", "🙂‍↔️", "a" * 200):
        ids = bpe_adapter.encode(text)
        assert ids[-1] == bpe_adapter.vocab()["<eos>"]
        assert bpe_adapter.decode(ids) == text
    assert bpe_adapter.supports("byte_fallback") is True
    assert bpe_adapter.word_form_support() is None
    composition = bpe_adapter.vocab_composition()
    assert composition["categories"]["byte"] == 256
    assert sum(composition["categories"].values()) == composition["total"]
    assert bpe_adapter.declared_round_trip()["status"] == "MEASURED"


def test_char_reference_is_exact_only_for_seen_characters(char_adapter, train_documents):
    known = train_documents[0]
    assert char_adapter.decode(char_adapter.encode(known)) == known
    assert char_adapter.round_trip(known)["exact"] is True

    unseen = "€"
    ids = char_adapter.encode(unseen)
    assert char_adapter.unknown_id() in ids
    assert char_adapter.decode(ids) == "\ufffd"
    round_trip = char_adapter.round_trip(unseen)
    assert round_trip["exact"] is False
    assert round_trip["unseen_characters"] == ["€"]
    assert char_adapter.supports("byte_fallback") is False


def test_aww_declares_nfc_normalised_contract(aww_adapter, train_documents):
    assert aww_adapter.word_form_support() is not None
    assert aww_adapter.supports("byte_fallback") is False
    contract = aww_adapter.declared_round_trip()
    assert contract["status"] == "MEASURED"
    assert "nfc" in contract["contract"]

    known = train_documents[0]
    assert aww_adapter.round_trip(known)["exact"] is True
    expected = " ".join(unicodedata.normalize("NFC", known).split())
    assert aww_adapter.round_trip(known)["expected"] == expected

    unknown = "zzzzunseenqqq"
    ids = aww_adapter.encode(unknown)
    assert aww_adapter.unknown_id() in ids
    assert aww_adapter.round_trip(unknown)["exact"] is False


def test_aww_expected_form_normalises_unicode_and_whitespace(aww_adapter):
    decomposed = "cafe\u0301   nai\u0308ve\n"
    assert aww_adapter._expected(decomposed) == "café naïve"


def test_vocab_compositions_sum_to_total(bpe_adapter, char_adapter, aww_adapter):
    for adapter in (bpe_adapter, char_adapter, aww_adapter):
        composition = adapter.vocab_composition()
        assert composition["total"] == adapter.vocab_size()
        assert sum(composition["categories"].values()) == composition["total"]


def test_artifact_hash_mismatch_is_a_hard_failure(ctx, definitions, train_documents):
    definition = copy.deepcopy(definitions["bpe_reference"])
    definition["artifact_sha256"] = "0" * 64
    adapter = load_adapter(ctx, definition)
    with pytest.raises(HashMismatchError):
        adapter.load()


def test_missing_reference_artifact_is_a_hard_failure(ctx, definitions, train_documents):
    definition = copy.deepcopy(definitions["char_reference"])
    definition["artifact"] = "tokenizer_adapters/does_not_exist.py"
    adapter = load_adapter(ctx, definition)
    with pytest.raises(FileNotFoundError):
        adapter.load()


def test_unsupported_operation_raises_explicitly(ctx, definitions, train_documents):
    adapter = load_adapter(ctx, definitions["rtf_published"])
    with adapter:
        adapter.fit(train_documents)
        with pytest.raises(UnsupportedOperation):
            adapter.require("oov_report")
        with pytest.raises(UnsupportedOperation):
            adapter.require("byte_fallback")


def test_identity_evidence_hashes_are_recomputable(evidence):
    identity = evidence["identity"]
    for arm in identity["arms"]:
        body = {key: value for key, value in arm.items() if key != "identity_sha256"}
        assert arm["identity_sha256"] == sha256_json(body)
    overall = sha256_json({arm["arm_id"]: arm["identity_sha256"] for arm in identity["arms"]})
    assert identity["overall_identity_sha256"] == overall
    assert identity["status"] == "COMPLETE"
    assert identity["missing_required_arms"] == []
