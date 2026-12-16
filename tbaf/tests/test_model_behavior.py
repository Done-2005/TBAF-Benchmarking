"""Tests for the interface-only model-behaviour workstream."""
from __future__ import annotations

import copy
import json

import pytest

from model_behavior import (
    CONFIG_SCHEMA_PATH,
    ModelBehaviorConfig,
    execution_status,
    load_model_behavior_config,
    run,
)
from tbaf_common.errors import ModelBehaviorNotAuthorized, SchemaValidationError
from tbaf_common.jsonio import read_json, write_json
from tbaf_common.validation import validate


def _valid_config() -> dict:
    return {
        "schema": "tbaf.model_behavior_config.v1",
        "study_id": "downstream-study-001",
        "authorization": {
            "training_authorized": False,
            "authorized_by": "",
            "authorization_reference": "",
            "training_status": "NOT AUTHORIZED",
        },
        "dataset_identity": {
            "dataset_id": "tiny-shakespeare",
            "manifest_path": "corpus/data/manifest.json",
            "manifest_sha256": "a" * 64,
        },
        "model_identity": {
            "architecture": "transformer",
            "parameter_count": 1000,
            "tokenizer_arm_id": "rtf_published",
            "tokenizer_identity_sha256": "b" * 64,
        },
        "training": {
            "status": "NOT AUTHORIZED",
            "compute": "cpu",
            "objective": "masked_lm",
            "seeds": [1, 2, 3],
        },
        "evaluation": {
            "tasks": ["masked_lm"],
            "metrics": ["accuracy"],
            "splits": ["test"],
        },
        "evidence_directory": "evidence/model_behavior",
        "minimum_seeds": 3,
    }


def test_execution_status_is_interface_only():
    status = execution_status()
    assert status["status"] == "INTERFACE_ONLY"
    assert status["training_authorized"] is False
    assert status["training_executed"] is False
    assert status["inference_executed"] is False
    assert status["calibration_executed"] is False
    assert status["results"] is None
    assert status["minimum_seeds"] == 3


def test_run_always_raises_regardless_of_config():
    with pytest.raises(ModelBehaviorNotAuthorized):
        run()
    with pytest.raises(ModelBehaviorNotAuthorized):
        run(_valid_config())


def test_authorization_never_unlocks_execution():
    payload = _valid_config()
    payload["authorization"]["training_authorized"] = True
    config = ModelBehaviorConfig(
        schema=payload["schema"],
        study_id=payload["study_id"],
        authorization=payload["authorization"],
        dataset_identity=payload["dataset_identity"],
        model_identity=payload["model_identity"],
        training=payload["training"],
        evaluation=payload["evaluation"],
        evidence_directory=payload["evidence_directory"],
        minimum_seeds=3,
        raw=payload,
    )
    with pytest.raises(ModelBehaviorNotAuthorized):
        config.assert_execution_authorized()


def test_config_schema_validates_the_valid_config():
    schema = read_json(CONFIG_SCHEMA_PATH)
    assert validate(_valid_config(), schema) == []


def test_load_config_round_trip(tmp_path):
    path = tmp_path / "model_behavior_config.json"
    write_json(path, _valid_config())
    config = load_model_behavior_config(path)
    assert config.study_id == "downstream-study-001"
    assert config.minimum_seeds == 3
    assert len(config.config_sha256) == 64


def test_load_config_rejects_fewer_than_three_seeds(tmp_path):
    payload = _valid_config()
    payload["minimum_seeds"] = 2
    path = tmp_path / "cfg.json"
    write_json(path, payload)
    with pytest.raises(SchemaValidationError):
        load_model_behavior_config(path)


def test_load_config_rejects_schema_violations(tmp_path):
    payload = _valid_config()
    del payload["authorization"]
    path = tmp_path / "cfg.json"
    write_json(path, payload)
    with pytest.raises(SchemaValidationError):
        load_model_behavior_config(path)


def test_model_behavior_config_has_no_training_code():
    import model_behavior.interface as interface

    source = interface.__file__
    text = open(source, encoding="utf-8").read().lower()
    for token in ("import torch", "import tensorflow", "optimizer.step", "def train"):
        assert token not in text
