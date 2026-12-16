"""Tests for shared hashing, IO, validation, integrity and document helpers."""
from __future__ import annotations

import json

import pytest

from tbaf_common.documents import split_text, word_windows
from tbaf_common.environment import collect_environment, collect_hardware, utc_now
from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import (
    canonical_json,
    compute_code_hash,
    file_record,
    sha256_file,
    sha256_json,
    sha256_text,
)
from tbaf_common.integrity import input_record, seal, verify
from tbaf_common.jsonio import read_csv, read_json, write_csv, write_json
from tbaf_common.runrecord import RunRecorder, failure_details, new_run_id
from tbaf_common.validation import validate


def test_sha256_known_vector():
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_canonical_json_is_key_order_independent():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert canonical_json({"a": 1}) == '{"a":1}'


def test_sha256_file_matches_text_hash(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("abc", encoding="utf-8")
    assert sha256_file(path) == sha256_text("abc")


def test_file_record_uses_relative_posix_path(tmp_path):
    nested = tmp_path / "a" / "b.txt"
    nested.parent.mkdir()
    nested.write_text("x", encoding="utf-8")
    record = file_record(nested, root=tmp_path)
    assert record["path"] == "a/b.txt"
    assert record["bytes"] == 1
    assert len(record["sha256"]) == 64


def test_seal_and_verify_round_trip():
    payload = {"schema": "x", "value": [1, 2, 3]}
    sealed = seal(
        payload,
        run_id="run-1",
        config_sha256="a" * 64,
        code_sha256="b" * 64,
        inputs={"upstream": input_record("upstream.json", "c" * 64)},
    )
    integrity = verify(sealed)
    assert integrity["run_id"] == "run-1"
    assert integrity["inputs"]["upstream"]["sha256"] == "c" * 64
    assert len(integrity["payload_sha256"]) == 64


def test_verify_detects_tampering():
    sealed = seal({"value": 1}, run_id="r", config_sha256="a" * 64, code_sha256="b" * 64)
    sealed["value"] = 2
    with pytest.raises(HashMismatchError):
        verify(sealed)


def test_verify_requires_integrity_block():
    with pytest.raises(HashMismatchError):
        verify({"value": 1})


def test_validation_reports_missing_unexpected_and_types():
    schema = {
        "type": "object",
        "required": ["name", "count"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "pattern": "[a-z]+"},
            "count": {"type": "integer", "minimum": 1},
        },
    }
    errors = validate({"name": "ABC", "count": 0, "extra": True}, schema)
    assert any("missing required property 'name'" in item for item in errors) is False
    assert any("does not match pattern" in item for item in errors)
    assert any("< minimum" in item for item in errors)
    assert any("unexpected property 'extra'" in item for item in errors)


def test_validation_enum_and_anyof():
    schema = {"enum": ["A", "B"]}
    assert validate("C", schema)
    assert not validate("A", schema)
    any_schema = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert not validate("x", any_schema)
    assert not validate(3, any_schema)
    assert validate(1.5, any_schema)


def test_boolean_is_not_an_integer():
    assert validate(True, {"type": "integer"})


def test_write_json_is_canonical_utf8_lf(tmp_path):
    path = tmp_path / "out.json"
    write_json(path, {"b": "é", "a": 1})
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert text.index('"a"') < text.index('"b"')
    assert read_json(path) == {"a": 1, "b": "é"}


def test_write_csv_uses_lf_and_explicit_missing_token(tmp_path):
    path = tmp_path / "out.csv"
    record = write_csv(
        path,
        [{"a": 1, "b": None}, {"a": 2, "b": "x"}],
        ["a", "b"],
        none_token="NOT MEASURED",
    )
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert record["rows"] == 2
    rows = read_csv(path)
    assert rows[0]["b"] == "NOT MEASURED"
    assert rows[1]["b"] == "x"


def test_word_windows_makes_fixed_windows():
    assert word_windows("a b c d e", 2) == ["a b", "c d", "e"]
    assert word_windows("", 4) == []


def test_word_windows_rejects_non_positive_size():
    with pytest.raises(ValueError):
        word_windows("a b", 0)


def test_declared_split_hashes_match_files(ctx):
    corpus = ctx.config["corpus"]
    for split, filename in corpus["splits"].items():
        path = ctx.project_path(corpus["root"]) / filename
        assert sha256_file(path) == sha256_text(split_text(ctx, split))
        assert len(sha256_file(path)) == 64


def test_environment_and_hardware_capture_are_serialisable(ctx):
    environment = collect_environment(ctx.project_root)
    hardware = collect_hardware()
    json.dumps(environment)
    json.dumps(hardware)
    assert environment["python"]["ver"][0] == 3
    assert "cpu" in hardware and "memory" in hardware
    assert hardware["note"].startswith("CPU/memory values")


def test_utc_now_is_iso_with_timezone():
    value = utc_now()
    assert value.endswith("+00:00")


def test_failure_details_preserve_traceback():
    try:
        raise ValueError("boom")
    except ValueError as exc:
        details = failure_details(exc)
    assert details["type"] == "ValueError"
    assert details["message"] == "boom"
    assert "Traceback" in details["traceback"]


def test_run_recorder_marks_failure():
    recorder = RunRecorder("unit", ["pytest"], ".")
    with pytest.raises(RuntimeError):
        with recorder:
            raise RuntimeError("fail")
    record = recorder.finish(config={"a": 1}, code_hash="c" * 64, corpus_manifest_hash=None, tokenizer_identity_hashes=None)
    assert record["status"] == "failed"
    assert record["exit_code"] == 1
    assert record["error"]["type"] == "RuntimeError"


def test_new_run_id_is_unique():
    assert new_run_id("x") != new_run_id("x")


def test_compute_code_hash_excludes_evidence_and_manifest(ctx):
    record = compute_code_hash(ctx.project_root)
    assert len(record["sha256"]) == 64
    paths = [item["path"] for item in record["files"]]
    assert paths
    assert not any(path.startswith("evidence/") for path in paths)
    assert not any(path.endswith(".pyc") for path in paths)
    assert "MANIFEST.sha256" not in paths
