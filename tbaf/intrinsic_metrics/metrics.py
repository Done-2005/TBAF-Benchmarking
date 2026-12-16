"""Intrinsic tokenizer metrics.

All metrics are computed from raw encode/decode outputs. Unsupported
capabilities produce ``status = "NOT SUPPORTED"`` and a null value; missing
measurements are never coerced to zero.

Definitions:
    * A *word* is a ``str.split()`` token of the declared corpus split.
    * A *document* is a fixed word window (config ``fitting.document_words``).
    * Token counts include every emitted token (including EOS/specials).
    * Unknown-token rate uses emitted IDs equal to the adapter's declared UNK id.
    * Source-word OOV is a separate, vocabulary-based measure for closed
      word-form tokenizers; it is NOT APPLICABLE for compositional tokenizers.
"""
from __future__ import annotations

import collections
import difflib
import statistics
from typing import Any, Sequence

from tokenizer_adapters.base import TokenizerAdapter


def sequence_similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


def _counter_f1(left: collections.Counter, right: collections.Counter) -> float:
    overlap = sum((left & right).values())
    total = sum(left.values()) + sum(right.values())
    if total == 0:
        return 1.0
    return 2.0 * overlap / total


def char_multiset_f1(source: str, observed: str) -> float:
    return _counter_f1(collections.Counter(source), collections.Counter(observed))


def word_multiset_f1(source: Sequence[str], observed: Sequence[str]) -> float:
    return _counter_f1(collections.Counter(source), collections.Counter(observed))


def classify_word(word: str) -> str:
    if not word:
        return "empty"
    if any(ord(character) > 127 for character in word):
        return "non_ascii"
    if word.isalpha():
        return "alphabetic"
    if word.isdigit():
        return "numeric"
    if any(character.isalpha() for character in word) and any(character.isdigit() for character in word):
        return "alphanumeric"
    if all(not character.isalnum() for character in word):
        return "punctuation"
    return "mixed"


def _tokens_per_100_words(tokens: int, words: int) -> float | None:
    return (100.0 * tokens / words) if words else None


def measure_split(adapter: TokenizerAdapter, documents: Sequence[str]) -> dict[str, Any]:
    vocabulary = adapter.vocab()
    special_ids = adapter.special_ids()
    unknown_id = adapter.unknown_id()
    support = adapter.word_form_support()
    is_byte = adapter.supports("byte_fallback")
    is_char = adapter.adapter_kind == "char_local"

    total_tokens = 0
    total_words = 0
    total_bytes = 0
    unknown_tokens = 0
    special_tokens = 0
    unseen_character_bytes = 0

    char_similarities: list[float] = []
    char_f1s: list[float] = []
    word_f1s: list[float] = []
    token_density: list[float] = []
    exact_surface = 0

    round_trip_status: str | None = None
    round_trip_measured = 0
    round_trip_exact = 0
    round_trip_contract: str | None = None

    source_word_counts: collections.Counter[str] = collections.Counter()
    native_oov = {"documents_with_report": 0, "oov_count": 0, "total_units": 0, "unique_oov_units": set()}

    for document in documents:
        ids = adapter.encode(document)
        decoded = adapter.decode(ids)
        surface = adapter.surface_text(ids)
        round_trip = adapter.round_trip(document)

        if round_trip_status is None:
            round_trip_status = str(round_trip.get("status"))
            round_trip_contract = round_trip.get("contract")
        if round_trip.get("status") == "MEASURED":
            round_trip_measured += 1
            round_trip_exact += 1 if round_trip.get("exact") else 0

        total_tokens += len(ids)
        words = document.split()
        total_words += len(words)
        total_bytes += len(document.encode("utf-8"))
        if unknown_id is not None:
            unknown_tokens += sum(1 for token_id in ids if token_id == unknown_id)
        special_tokens += sum(1 for token_id in ids if token_id in special_ids)

        char_similarities.append(sequence_similarity(document, surface))
        char_f1s.append(char_multiset_f1(document, surface))
        word_f1s.append(word_multiset_f1(words, surface.split()))
        exact_surface += 1 if surface == document else 0
        density = _tokens_per_100_words(len(ids), len(words))
        if density is not None:
            token_density.append(density)

        if is_char:
            unseen = {character for character in document if character not in vocabulary}
            unseen_character_bytes += sum(len(character.encode("utf-8")) for character in unseen)

        source_word_counts.update(words)

        if adapter.supports("oov_report"):
            report = adapter.native_oov_report(document)
            if report is not None:
                native_oov["documents_with_report"] += 1
                native_oov["oov_count"] += int(report.get("oov_count", 0))
                native_oov["total_units"] += int(report.get("total_units", 0))
                native_oov["unique_oov_units"].update(str(item) for item in report.get("unique_oov_units", []))

    unique_source_types = set(source_word_counts)
    if support is None:
        source_word_oov = {
            "status": "NOT APPLICABLE",
            "reason": adapter.word_form_support_note(),
            "unique_unknown_types": None,
            "unknown_type_rate": None,
            "unknown_token_occurrences": None,
            "unknown_token_rate": None,
            "by_category": None,
        }
    else:
        unknown_types = sorted(word for word in unique_source_types if word not in support)
        unknown_counts = {word: source_word_counts[word] for word in unknown_types}
        occurrences = sum(unknown_counts.values())
        by_category = collections.Counter(classify_word(word) for word in unknown_types)
        source_word_oov = {
            "status": "MEASURED",
            "unique_source_types": len(unique_source_types),
            "unique_unknown_types": len(unknown_types),
            "unknown_type_rate": (len(unknown_types) / len(unique_source_types)) if unique_source_types else None,
            "unknown_token_occurrences": occurrences,
            "unknown_token_rate": (occurrences / total_words) if total_words else None,
            "by_category": dict(sorted(by_category.items())),
            "examples": unknown_types[:20],
        }

    if is_byte:
        byte_coverage: float | None = 1.0
        byte_coverage_status = "MEASURED_BY_CONSTRUCTION"
        byte_coverage_note = "256 single-byte tokens cover every byte value"
    elif is_char:
        byte_coverage = (1.0 - unseen_character_bytes / total_bytes) if total_bytes else None
        byte_coverage_status = "MEASURED"
        byte_coverage_note = "fraction of source UTF-8 bytes whose characters occurred during fitting"
    else:
        byte_coverage = None
        byte_coverage_status = "NOT MEASURED"
        byte_coverage_note = "tokenizer declares no byte-fallback contract; byte coverage is not defined"

    if support is None:
        word_form_coverage = None
        word_form_coverage_status = "NOT APPLICABLE"
        word_form_coverage_note = adapter.word_form_support_note()
    else:
        covered = sum(1 for word in unique_source_types if word in support)
        word_form_coverage = covered / len(unique_source_types) if unique_source_types else None
        word_form_coverage_status = "MEASURED"
        word_form_coverage_note = adapter.word_form_support_note()

    exact_round_trip_rate = (round_trip_exact / round_trip_measured) if round_trip_measured else None
    if round_trip_status != "MEASURED":
        round_trip_status = round_trip_status or "NOT MEASURED"

    metrics: dict[str, Any] = {
        "documents": len(documents),
        "source_words": total_words,
        "source_bytes": total_bytes,
        "tokens": total_tokens,
        "vocab_size": adapter.vocab_size(),
        "tokens_per_100_words": _tokens_per_100_words(total_tokens, total_words),
        "tokens_per_byte": (total_tokens / total_bytes) if total_bytes else None,
        "bytes_per_token": (total_bytes / total_tokens) if total_tokens else None,
        "unknown_tokens": unknown_tokens if unknown_id is not None else None,
        "unknown_token_rate": (unknown_tokens / total_tokens) if (unknown_id is not None and total_tokens) else None,
        "unknown_token_status": ("MEASURED" if unknown_id is not None else "NOT APPLICABLE"),
        "source_word_oov": source_word_oov,
        "special_tokens": special_tokens,
        "special_token_rate": (special_tokens / total_tokens) if total_tokens else None,
        "byte_coverage": byte_coverage,
        "byte_coverage_status": byte_coverage_status,
        "byte_coverage_note": byte_coverage_note,
        "word_form_coverage": word_form_coverage,
        "word_form_coverage_status": word_form_coverage_status,
        "word_form_coverage_note": word_form_coverage_note,
        "round_trip": {
            "contract": round_trip_contract or adapter.declared_round_trip().get("contract"),
            "status": round_trip_status,
            "measured_documents": round_trip_measured,
            "exact_documents": round_trip_exact if round_trip_measured else None,
            "exact_rate": exact_round_trip_rate,
        },
        "char_metrics": {
            "basis": (
                "derived_value_only_surface_text (structural atoms omitted; not the declared contract)"
                if adapter.adapter_kind == "rtf_wheel"
                else "declared_decode_output"
            ),
            "mean_char_sequence_similarity": statistics.fmean(char_similarities) if char_similarities else None,
            "mean_char_multiset_f1": statistics.fmean(char_f1s) if char_f1s else None,
            "exact_surface_match_rate": (exact_surface / len(documents)) if documents else None,
        },
        "word_metrics": {
            "mean_word_multiset_f1": statistics.fmean(word_f1s) if word_f1s else None,
        },
        "token_density_documents": {
            "mean_tokens_per_100_words": statistics.fmean(token_density) if token_density else None,
            "stdev_tokens_per_100_words": (statistics.stdev(token_density) if len(token_density) > 1 else None),
            "min_tokens_per_100_words": min(token_density) if token_density else None,
            "max_tokens_per_100_words": max(token_density) if token_density else None,
        },
        "adapter_native_oov_report": (
            {
                "status": "SUPPLEMENTAL",
                "documents_with_report": native_oov["documents_with_report"],
                "oov_count": native_oov["oov_count"],
                "total_units": native_oov["total_units"],
                "unique_oov_units": sorted(native_oov["unique_oov_units"]),
                "note": "adapter-native counter including structural units; not used in headline metrics",
            }
            if native_oov["documents_with_report"]
            else None
        ),
        "vocab_composition": adapter.vocab_composition(),
        "first_decoded_document_sample": adapter.decode(adapter.encode(documents[0]))[:300] if documents else None,
    }
    return metrics


def not_measured_fields(metrics: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    if metrics["byte_coverage"] is None:
        fields.append("byte_coverage")
    if metrics["word_form_coverage"] is None:
        fields.append("word_form_coverage")
    if metrics["round_trip"]["status"] != "MEASURED":
        fields.append("exact_round_trip_rate")
    if metrics["unknown_token_rate"] is None:
        fields.append("unknown_token_rate")
    if metrics["source_word_oov"]["status"] != "MEASURED":
        fields.append("source_word_oov")
    return fields
