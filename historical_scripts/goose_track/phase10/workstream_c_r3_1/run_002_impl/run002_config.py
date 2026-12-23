"""Configuration loading/validation for run_002 (C-R2.2 compliant).

This module performs deterministic validation only. It does not execute benchmarks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

REQUIRED_TOP_LEVEL = [
    "schema", "run_id", "status", "execution_authorized", "pilot_authorized",
    "primary_warm_variant_rule", "schedules", "warm_variants", "cold_mode",
    "winner_family_warm_only", "cold_metrics_descriptive_only", "statistical_rules",
    "breach_classification", "gates", "provenance_bindings", "fields"
]

REQUIRED_SCHEDULES = ["SCHEDULE_A", "SCHEDULE_B"]
REQUIRED_WARM_VARIANTS = ["STEADY_STATE_WARM", "FRESH_PROCESS_WARM"]
REQUIRED_WINNER_FAMILY = [
    "encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"
]
REQUIRED_COLD_DESCRIPTIVE = ["cold_import_time", "cold_snapshot_load_time"]
FORBIDDEN_WINNER_METRICS = set(REQUIRED_COLD_DESCRIPTIVE) | {"decode_tokens_per_s", "tokens_per_second", "e2e_latency"}


class ConfigError(ValueError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def load_config(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    validate_config(data)
    return data


def validate_config(cfg: Dict[str, Any]) -> None:
    for k in REQUIRED_TOP_LEVEL:
        _require(k in cfg, f"missing required field: {k}")
    _require(cfg.get("run_id") == "run_002", "run_id must be run_002")
    _require(cfg.get("execution_authorized") is False, "execution_authorized must be false in preparation package")
    _require(cfg.get("pilot_authorized") is False, "pilot_authorized must be false in preparation package")
    _require(cfg.get("primary_warm_variant_rule") == "CELL_CLASS_AND_DRIFT_RULE_V1", "primary_warm_variant_rule mismatch")
    _require(cfg.get("schedules") == REQUIRED_SCHEDULES, "schedules must be [SCHEDULE_A, SCHEDULE_B]")
    _require(cfg.get("warm_variants") == REQUIRED_WARM_VARIANTS, "warm_variants mismatch")
    _require(cfg.get("cold_mode") == "COLD_FRESH_PROCESS", "cold_mode must be COLD_FRESH_PROCESS")
    _require(cfg.get("winner_family_warm_only") == REQUIRED_WINNER_FAMILY, "winner family mismatch")
    _require(cfg.get("cold_metrics_descriptive_only") == REQUIRED_COLD_DESCRIPTIVE, "cold descriptive metrics mismatch")

    stats = cfg["statistical_rules"]
    _require(stats.get("mme_favorable_ratio_min") == 1.10, "MME must be 1.10")
    _require(stats.get("ci_level") == 0.95, "CI level must be 0.95")
    _require(stats.get("bootstrap_resamples") == 10000, "bootstrap resamples must be 10000")
    _require(stats.get("bootstrap_seed") == 20261205, "bootstrap seed must be 20261205")
    _require(stats.get("ci_method") == "percentile", "CI method must be percentile")
    _require(stats.get("resampling_unit") == "matched_pair_joint", "resampling must be matched_pair_joint")
    _require(stats.get("same_sign_both_schedules_required") is True, "same-sign both schedules required")
    _require(stats.get("holm_family") == "all_directly_comparable_warm_cell_metric_comparisons", "Holm family mismatch")
    _require(stats.get("holm_alpha") == 0.05, "Holm alpha must be 0.05")
    _require(stats.get("per_metric_pass_ci_halfwidth_pct_max") == 10.0, "CI half-width max must be 10%")
    _require(stats.get("per_metric_pass_cv_pct_max") == 10.0, "CV max must be 10%")
    _require(stats.get("warm_df_floor") == 20, "warm df floor must be 20")
    _require(stats.get("warmup_units_min") == 5, "warmup units min must be 5")
    _require(stats.get("min_wall_time_per_unit_ms") == 10, "min wall time per unit must be 10ms")
    _require(stats.get("target_wall_time_per_unit_ms") == 50, "target wall time per unit must be 50ms")

    drift = stats["drift"]
    _require(drift.get("threshold_pct") == 10.0, "drift threshold must be 10%")
    _require(drift.get("alpha") == 0.05, "drift alpha must be 0.05")
    _require(drift.get("consecutive_breach_windows_required") == 2, "drift consecutive breach windows must be 2")

    bc = cfg["breach_classification"]
    _require(bc.get("eligible") == "N==0", "breach rule N==0")
    _require(bc.get("affected_cells_descriptive_only") == "N==1", "breach rule N==1")
    _require(bc.get("rerun_required") == "N==2 and C==1", "breach rule N==2 C==1")
    _require(bc.get("invalid_background_load") == "N>=3 or (N==2 and C==2)", "breach rule invalid")

    # no hidden defaults for preregistered numeric prelaunch fields
    fields = cfg["fields"]
    for name in ["probe_interval_n", "r_max", "wall_time_cap_s", "B_micro_meso", "B_large", "seed_A", "seed_B", "washout_duration_s", "k_values", "unit_budget"]:
        _require(name in fields, f"missing prelaunch field: {name}")
    # values may be numeric or explicit pending marker but never absent
    for name, value in fields.items():
        _require(value is not None, f"field {name} cannot be null")
        if isinstance(value, str):
            _require(value.startswith("REQUIRED_") or value.startswith("PENDING_"), f"string field {name} must be explicit REQUIRED_/PENDING_ marker")

    # reject run_001 config contamination
    _require(cfg.get("reject_run_001_config") is True, "reject_run_001_config must be true")
    _require("run_001" not in json.dumps(cfg).lower() or cfg.get("allow_run_001_reference") is True, "unexpected run_001 reference")
