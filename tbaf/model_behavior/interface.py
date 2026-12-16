"""Interface-only contract for a separate downstream model-behaviour study.

The interface exists so that a future workstream cannot accidentally reuse
tokenizer-intrinsic evidence as if it were model-behaviour evidence. It has:

* an independent configuration file and schema,
* explicit authorization and training-status fields,
* dataset and model identities,
* a required evidence directory,
* an explicit minimum of three seeds,
* no implementation that can train or evaluate a model.

Calling :func:`run` always raises, regardless of configuration. This is a
deliberate hard stop, not an unimplemented branch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from tbaf_common.errors import ModelBehaviorNotAuthorized, SchemaValidationError
from tbaf_common.hashing import sha256_json
from tbaf_common.jsonio import read_json
from tbaf_common.validation import validate

CONFIG_SCHEMA_PATH = Path(__file__).with_name("MODEL_BEHAVIOR_CONFIG_SCHEMA.json")


@dataclass(frozen=True)
class ModelBehaviorConfig:
    """Validated, independent configuration for the model-behaviour study."""

    schema: str
    study_id: str
    authorization: dict[str, Any]
    dataset_identity: dict[str, Any]
    model_identity: dict[str, Any]
    training: dict[str, Any]
    evaluation: dict[str, Any]
    evidence_directory: str
    minimum_seeds: int = 3
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def config_sha256(self) -> str:
        return sha256_json(self.raw)

    def assert_execution_authorized(self) -> None:
        if not self.authorization.get("training_authorized", False):
            raise ModelBehaviorNotAuthorized(
                "downstream training is not authorized; the model-behaviour workstream is interface only"
            )
        raise ModelBehaviorNotAuthorized(
            "no model-behaviour execution implementation exists in TBAF; this workstream never trains or evaluates models"
        )


def load_model_behavior_config(path: str | Path) -> ModelBehaviorConfig:
    payload = read_json(path)
    schema = read_json(CONFIG_SCHEMA_PATH)
    errors = validate(payload, schema)
    if errors:
        raise SchemaValidationError(
            "model-behaviour config failed schema validation:\n" + "\n".join(errors)
        )
    if int(payload["minimum_seeds"]) < 3:
        raise SchemaValidationError("model-behaviour studies require at least three seeds")
    return ModelBehaviorConfig(
        schema=payload["schema"],
        study_id=payload["study_id"],
        authorization=dict(payload["authorization"]),
        dataset_identity=dict(payload["dataset_identity"]),
        model_identity=dict(payload["model_identity"]),
        training=dict(payload["training"]),
        evaluation=dict(payload["evaluation"]),
        evidence_directory=payload["evidence_directory"],
        minimum_seeds=int(payload["minimum_seeds"]),
        raw=dict(payload),
    )


def execution_status() -> dict[str, Any]:
    return {
        "schema": "tbaf.model_behavior_interface.v1",
        "status": "INTERFACE_ONLY",
        "training_authorized": False,
        "training_executed": False,
        "inference_executed": False,
        "calibration_executed": False,
        "results": None,
        "minimum_seeds": 3,
        "separation_policy": (
            "Downstream model-behaviour metrics are never combined with tokenizer-intrinsic metrics "
            "and are never reported by TBAF as measured results."
        ),
        "reason": "No training or evaluation was authorized or executed.",
    }


def run(config: ModelBehaviorConfig | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Always refuse to execute. Present so callers fail loudly, never silently."""
    raise ModelBehaviorNotAuthorized(
        "TBAF model_behavior is an interface only: no training, inference, calibration or evaluation is executed"
    )
