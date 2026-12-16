"""Downstream model-behaviour workstream: interface only.

TBAF does not train, fine-tune, calibrate, evaluate or infer any model. This
package defines the independent configuration and identity contract that a
future, separately authorized workstream must satisfy. Execution entry points
raise ``ModelBehaviorNotAuthorized`` unconditionally.
"""
from __future__ import annotations

from .interface import (
    CONFIG_SCHEMA_PATH,
    ModelBehaviorConfig,
    execution_status,
    load_model_behavior_config,
    run,
)

__all__ = [
    "CONFIG_SCHEMA_PATH",
    "ModelBehaviorConfig",
    "load_model_behavior_config",
    "execution_status",
    "run",
]
