"""Tests for corpus provenance, statistics and schema conformance."""
from __future__ import annotations

from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import seal, verify
from tbaf_common.jsonio import read_json
from tbaf_common.validation import validate
from corpus.manifest import build_corpus_manifest, split_statistics


def test_manifest_records_all_declared_splits(ctx):
    manifest = build_corpus_manifest(ctx)
    assert manifest["schema"] == "tbaf.corpus_manifest.v1"
    assert manifest["status"] == "COMPLETE"
    assert set(manifest["splits"]) == {"train", "validation", "test"}
    for split, record in manifest["splits"].items():
        assert record["statistics"]["empty"] is False
        assert record["statistics"]["words"] > 0
        assert record["statistics"]["characters"] > 0
        assert record["statistics"]["bytes_utf8"] > 0
        assert record["file"]["sha256"] == sha256_file(
            ctx.project_path(ctx.config["corpus"]["root"]) / ctx.config["corpus"]["splits"][split]
        )


def test_manifest_split_sizes_match_declared_preparation(ctx):
    manifest = build_corpus_manifest(ctx)
    words = {split: record["statistics"]["words"] for split, record in manifest["splits"].items()}
    assert words == {"train": 9600, "validation": 1200, "test": 1200}
    assert manifest["aggregate"]["words"] == 12000
    assert manifest["aggregate"]["splits"] == 3


def test_manifest_records_rights_and_provenance(ctx):
    manifest = build_corpus_manifest(ctx)
    provenance = manifest["provenance"]
    assert "public" in provenance["license"].lower()
    assert provenance["rights_basis"]
    assert len(provenance["source_url"]) > 10
    assert manifest["language"] == "en"
    assert manifest["domain_labels"] == ["english_literature_drama"]


def test_manifest_upstream_verification_is_checked(ctx):
    verification = build_corpus_manifest(ctx)["upstream_verification"]
    assert verification["status"] == "checked"
    assert verification["raw_hash_matches_declared"] is True
    assert set(verification["splits"]) == {"train", "validation", "test"}


def test_manifest_records_cross_split_overlap(ctx):
    manifest = build_corpus_manifest(ctx)
    test_overlap = manifest["splits"]["test"]["overlap_vs_train"]
    validation_overlap = manifest["splits"]["validation"]["overlap_vs_train"]
    for overlap in (test_overlap, validation_overlap):
        assert 0.0 < overlap["type_oov_rate_vs_train"] < 1.0
        assert 0.0 < overlap["token_oov_rate_vs_train"] < 1.0
        assert overlap["types"] >= overlap["types_unseen_in_train"]
    assert "overlap_vs_train" not in manifest["splits"]["train"]


def test_manifest_excludes_unestablished_rights_candidate(ctx):
    excluded = build_corpus_manifest(ctx)["excluded_candidates"]
    assert len(excluded) == 1
    entry = excluded[0]
    assert entry["path"] == "datasets/external"
    assert entry["status"] == "NOT INCLUDED"
    assert entry["exists"] is True
    assert entry["files"]
    for item in entry["files"]:
        assert len(item["sha256"]) == 64


def test_statistics_are_computed_from_raw_text():
    stats = split_statistics("one two two\nthree")
    assert stats["characters"] == len("one two two\nthree")
    assert stats["bytes_utf8"] == len("one two two\nthree".encode("utf-8"))
    assert stats["words"] == 4
    assert stats["unique_words"] == 3
    assert stats["empty"] is False
    assert stats["word_length"]["n"] == 4


def test_statistics_marks_empty_text_without_zeroing_counts():
    stats = split_statistics("")
    assert stats["empty"] is True
    assert stats["words"] == 0
    assert stats["characters"] == 0
    assert stats["word_length"]["mean"] is None


def test_manifest_with_seal_validates_against_schema(ctx):
    manifest = build_corpus_manifest(ctx)
    manifest["source_file_hashes"] = {
        split: sha256_file(ctx.project_path(ctx.config["corpus"]["root"]) / filename)
        for split, filename in ctx.config["corpus"]["splits"].items()
    }
    sealed = seal(
        manifest,
        run_id="test-run",
        config_sha256=ctx.config_sha256,
        code_sha256="c" * 64,
    )
    schema = read_json(ctx.project_root / "schemas" / "corpus_manifest.schema.json")
    assert validate(sealed, schema) == []
    assert verify(sealed)["run_id"] == "test-run"


def test_sealed_corpus_evidence_validates(ctx):
    schema = read_json(ctx.project_root / "schemas" / "corpus_manifest.schema.json")
    payload = read_json(ctx.evidence_root / "corpus" / "corpus_manifest.json")
    assert validate(payload, schema) == []
    assert verify(payload)["config_sha256"] == ctx.config_sha256
