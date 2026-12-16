"""Tests for preregistration locking and drift handling."""
from __future__ import annotations

import json

import pytest

from preregistration import _hashes, ensure_lock, lock_path
from tbaf_common.context import Context
from tbaf_common.errors import PreregistrationDriftError
from tbaf_common.hashing import sha256_file, sha256_json
from tbaf_common.integrity import verify


def _temp_project(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "corpus" / "data").mkdir(parents=True)
    (root / "evidence").mkdir(parents=True)
    config = {
        "schema": "tbaf.config.v1",
        "project": {"evidence_root": "evidence"},
        "corpus": {
            "root": "corpus/data",
            "splits": {"train": "train.txt"},
        },
    }
    (root / "configs" / "tbaf_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (root / "PREREGISTRATION_PROTOCOL.md").write_text("protocol v1\n", encoding="utf-8", newline="\n")
    (root / "corpus" / "data" / "train.txt").write_text("hello world\n", encoding="utf-8", newline="\n")
    ctx = Context(
        project_root=root,
        workspace_root=tmp_path,
        config=config,
        config_sha256=sha256_json(config),
        code_hash={"sha256": "c" * 64, "files": []},
    )
    return ctx


def test_lock_is_created_once_and_reused(tmp_path):
    ctx = _temp_project(tmp_path)
    first = ensure_lock(ctx, "run-1")
    assert first["created"] is True
    assert first["deviation_recorded"] is False
    assert lock_path(ctx).exists()
    verify(first["lock"])

    second = ensure_lock(ctx, "run-2")
    assert second["created"] is False
    assert second["verified"] is True
    assert second["deviation_recorded"] is False


def test_protocol_drift_blocks_measurement(tmp_path):
    ctx = _temp_project(tmp_path)
    ensure_lock(ctx, "run-1")
    (ctx.project_root / "PREREGISTRATION_PROTOCOL.md").write_text(
        "protocol v2\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(PreregistrationDriftError):
        ensure_lock(ctx, "run-2")


def test_deviation_requires_an_explicit_reason(tmp_path):
    ctx = _temp_project(tmp_path)
    ensure_lock(ctx, "run-1")
    (ctx.project_root / "PREREGISTRATION_PROTOCOL.md").write_text(
        "protocol v2\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(PreregistrationDriftError):
        ensure_lock(ctx, "run-2", allow_deviation=True)
    with pytest.raises(PreregistrationDriftError):
        ensure_lock(ctx, "run-2", allow_deviation=True, deviation_reason="   ")


def test_deviation_is_recorded_with_old_and_new_hashes(tmp_path):
    ctx = _temp_project(tmp_path)
    ensure_lock(ctx, "run-1")
    (ctx.project_root / "PREREGISTRATION_PROTOCOL.md").write_text(
        "protocol v2\n", encoding="utf-8", newline="\n"
    )
    result = ensure_lock(
        ctx,
        "run-2",
        allow_deviation=True,
        deviation_reason="protocol clarified before re-measurement",
    )
    assert result["deviation_recorded"] is True
    lock = result["lock"]
    verify(lock)
    assert lock["status"] == "DEVIATION_RECORDED"
    assert len(lock["deviations"]) == 1
    deviation = lock["deviations"][0]
    assert deviation["reason"] == "protocol clarified before re-measurement"
    assert deviation["mismatched_fields"] == ["protocol_sha256"]
    assert deviation["previous"]["protocol_sha256"] != deviation["current"]["protocol_sha256"]


def test_config_drift_is_detected(tmp_path):
    ctx = _temp_project(tmp_path)
    ensure_lock(ctx, "run-1")
    path = ctx.project_root / "configs" / "tbaf_config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["project"]["evidence_root"] = "evidence2"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(PreregistrationDriftError):
        ensure_lock(ctx, "run-2")


def test_real_lock_matches_current_config_and_protocol(ctx, evidence):
    hashes = _hashes(ctx)
    lock = evidence["lock"]
    assert lock["status"] in {"LOCKED", "DEVIATION_RECORDED"}
    assert lock["protocol_sha256"] == hashes["protocol_sha256"]
    assert lock["config_file_sha256"] == hashes["config_file_sha256"]
    assert lock["config_object_sha256"] == ctx.config_sha256
    assert lock["corpus_sha256"] == hashes["corpus_sha256"]
    assert lock["combined_sha256"] == sha256_json(
        {"protocol_sha256": hashes["protocol_sha256"], "config_sha256": ctx.config_sha256}
    )
    verify(lock)
    assert sha256_file(ctx.project_root / "PREREGISTRATION_PROTOCOL.md") == lock["protocol_sha256"]
