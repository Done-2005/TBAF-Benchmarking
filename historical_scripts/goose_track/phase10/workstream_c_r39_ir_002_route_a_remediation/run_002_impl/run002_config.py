"""C-R3.9 configuration validation for run_002 (C-R2.2/C-R3.7-AMEND-01 compliant, execution-denied).

Deterministic validation only. No execution. No hidden protocol defaults.
"""
from __future__ import annotations
import json, math
from pathlib import Path
from typing import Any, Dict

REQUIRED_TOP_LEVEL = [
    "schema","run_id","status","execution_authorized","pilot_authorized",
    "primary_warm_variant_rule","primary_mode_by_cell_class","schedules","warm_variants","cold_mode",
    "winner_family_warm_only","cold_metrics_descriptive_only","statistical_rules",
    "breach_classification","gates","provenance_bindings","fields","reject_run_001_config","alternate_variant_policy"
]
REQUIRED_SCHEDULES = ["SCHEDULE_A","SCHEDULE_B"]
REQUIRED_WARM_VARIANTS = ["STEADY_STATE_WARM","FRESH_PROCESS_WARM"]
REQUIRED_WINNER_FAMILY = ["encode_chars_per_s","encode_bytes_per_s","encode_docs_per_s","encode_latency_ms_per_input"]
REQUIRED_COLD = ["cold_import_time","cold_snapshot_load_time"]
PRIMARY_MODE_BY_CLASS = {"micro":"STEADY_STATE_WARM","meso":"STEADY_STATE_WARM","large":"FRESH_PROCESS_WARM"}
NUMERIC_FINAL_PRELAUNCH_FIELDS = ["probe_interval_n","r_max","wall_time_cap_s","seed_A","seed_B","washout_duration_s"]
PILOT_FIELDS = ["B_micro_meso","B_large"]
PREFLIGHT_FIELDS = ["k_values","unit_budget"]
PENDING_PREFIXES = ("REQUIRED_AT_FINAL_PRELAUNCH_LOCK","REQUIRED_FROM_AUTHORIZED_PILOT","REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK","REQUIRED_AT_PRELAUNCH","PENDING_")

class ConfigError(ValueError):
    pass

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)

def _is_pending(v: Any) -> bool:
    return isinstance(v, str) and v.startswith(PENDING_PREFIXES)

def _is_number(v: Any) -> bool:
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v))

def load_config(path: str|Path) -> Dict[str, Any]:
    p=Path(path)
    data=json.loads(p.read_text(encoding="utf-8"))
    validate_config(data)
    return data

ALLOWED_TOP_LEVEL = set(REQUIRED_TOP_LEVEL)

def validate_config(cfg: Dict[str, Any], *, allow_pending_prelaunch: bool=True, for_execution: bool=False) -> None:
    _require(isinstance(cfg, dict), "config must be object")
    unknown = sorted(set(cfg.keys()) - ALLOWED_TOP_LEVEL)
    _require(not unknown, f"unknown top-level config fields (fail-closed): {unknown}")
    for k in REQUIRED_TOP_LEVEL:
        _require(k in cfg, f"missing required field: {k}")
    _require(cfg.get("run_id")=="run_002", "run_id must be run_002")
    _require(cfg.get("execution_authorized") is False, "execution_authorized must be false")
    _require(cfg.get("pilot_authorized") is False, "pilot_authorized must be false")
    _require(cfg.get("reject_run_001_config") is True, "reject_run_001_config must be true")
    # reject run_001 contamination, but ignore the control flag name itself
    scrub = dict(cfg)
    scrub.pop("reject_run_001_config", None)
    dumped=json.dumps(scrub).lower()
    _require("run_001" not in dumped, "run_001 reference/config contamination rejected")

    # A-01 bounded schema hardening: nested object types and unknown-key rejection for fixed-schema objects.
    _require(isinstance(cfg.get("statistical_rules"), dict), "statistical_rules must be object")
    _require(isinstance(cfg.get("breach_classification"), dict), "breach_classification must be object")
    _require(isinstance(cfg.get("provenance_bindings"), dict), "provenance_bindings must be object")
    _require(isinstance(cfg.get("fields"), dict), "fields must be object")
    _require(isinstance(cfg.get("gates"), list), "gates must be list")
    stats_obj = cfg["statistical_rules"]
    # fixed-schema allowlist includes known historical descriptive/metadata keys present in C-R3.8 fixtures
    allowed_stats = {"p_values_computed","holm_adjusted_p_values_computed","holm_adjusted_p_gate","adjusted_p_values_computed","winner_decision_uses_p_values","alpha_decision_threshold_used","holm_decision_computed","holm_procedure_used","holms_required","p_value_winner_gate","mme_favorable_ratio_min","ci_level","bootstrap_resamples","bootstrap_seed","per_metric_pass_ci_halfwidth_pct_max","per_metric_pass_cv_pct_max","warm_df_floor","warmup_units_min","min_wall_time_per_unit_ms","target_wall_time_per_unit_ms","ci_method","resampling_unit","same_sign_both_schedules_required","transparency_metric_scope","drift","a7_ci_object","a7_estimand","cv_ddof","cv_pooling_forbidden","cv_rule","cv_scope"}
    unknown_stats = sorted(set(stats_obj.keys()) - allowed_stats)
    _require(not unknown_stats, f"unknown statistical_rules fields (fail-closed): {unknown_stats}")
    _require(isinstance(stats_obj.get("drift"), dict), "statistical_rules.drift must be object")
    drift_obj = stats_obj["drift"]
    allowed_drift = {"threshold_pct","alpha","consecutive_breach_windows_required","p_value_method","inferential_p_value_usable_for_execution"}
    unknown_drift = sorted(set(drift_obj.keys()) - allowed_drift)
    _require(not unknown_drift, f"unknown statistical_rules.drift fields (fail-closed): {unknown_drift}")
    bc_obj = cfg["breach_classification"]
    allowed_bc = {"eligible","affected_cells_descriptive_only","rerun_required","invalid_background_load"}
    unknown_bc = sorted(set(bc_obj.keys()) - allowed_bc)
    _require(not unknown_bc, f"unknown breach_classification fields (fail-closed): {unknown_bc}")
    _require(cfg.get("primary_warm_variant_rule") in ("CELL_CLASS_AND_DRIFT_RULE_V1","MICRO_MESO_USE_STEADY_STATE_WARM_LARGE_USES_FRESH_PROCESS_WARM"), "primary_warm_variant_rule mismatch")
    _require(cfg.get("primary_mode_by_cell_class")==PRIMARY_MODE_BY_CLASS, "primary_mode_by_cell_class mismatch")
    _require(cfg.get("schedules")==REQUIRED_SCHEDULES, "schedules must be [SCHEDULE_A, SCHEDULE_B]")
    _require(cfg.get("warm_variants")==REQUIRED_WARM_VARIANTS, "warm_variants mismatch")
    _require(cfg.get("cold_mode")=="COLD_FRESH_PROCESS", "cold_mode must be COLD_FRESH_PROCESS")
    _require(cfg.get("winner_family_warm_only")==REQUIRED_WINNER_FAMILY, "winner family mismatch")
    _require(cfg.get("cold_metrics_descriptive_only")==REQUIRED_COLD, "cold descriptive metrics mismatch")
    _require(cfg.get("alternate_variant_policy")=="SECONDARY_CONTEXT_ONLY_NON_POOLED_NON_WINNER", "alternate_variant_policy mismatch")

    stats=cfg["statistical_rules"]

    # C-R3.9 HOLM-C cleanup (F-C38-IR-002): no active Holm/p-value/alpha decision controls.
    # Legacy holm_alpha/holm_family are not accepted as active controls; they must be absent.
    for k in ["holm_alpha", "holm_family"]:
        _require(k not in stats, f"{k} must be absent (HOLM-C/C-R3.9 cleanup; no Holm alpha/family control)")
    for k in ["p_values_computed","holm_adjusted_p_values_computed","holm_adjusted_p_gate","adjusted_p_values_computed","winner_decision_uses_p_values","alpha_decision_threshold_used","holm_decision_computed","holm_procedure_used","holms_required","p_value_winner_gate"]:
        if k in stats:
            _require(stats.get(k) is False, f"{k} must be false (HOLM-C amendment)")
    for k,v in [("mme_favorable_ratio_min",1.10),("ci_level",0.95),("bootstrap_resamples",10000),("bootstrap_seed",20261205),("per_metric_pass_ci_halfwidth_pct_max",10.0),("per_metric_pass_cv_pct_max",10.0),("warm_df_floor",20),("warmup_units_min",5),("min_wall_time_per_unit_ms",10),("target_wall_time_per_unit_ms",50)]:
        _require(stats.get(k)==v, f"statistical_rules.{k} mismatch")
    _require(stats.get("ci_method")=="percentile", "ci_method mismatch")
    _require(stats.get("resampling_unit")=="matched_pair_joint", "resampling_unit mismatch")
    _require(stats.get("same_sign_both_schedules_required") is True, "same_sign_both_schedules_required must be true")
    # C-R2.2 A10 does not define a p-value winner gate; HOLM-C removed Holm/p-value/alpha decision controls.
    _require(stats.get("p_value_winner_gate") is False, "p_value_winner_gate must be false (A10/HOLM-C: no p-value winner gate)")
    drift=stats.get("drift",{})
    _require(drift.get("threshold_pct")==10.0, "drift.threshold_pct mismatch")
    _require(drift.get("alpha")==0.05, "drift.alpha mismatch")
    _require(drift.get("consecutive_breach_windows_required")==2, "drift.consecutive_breach_windows_required mismatch")
    _require(drift.get("p_value_method")=="PENDING_VALIDATED_METHOD_REQUIRED", "drift.p_value_method must be pending-validated marker")
    _require(drift.get("inferential_p_value_usable_for_execution") is False, "drift inferential p-value must not be execution-usable")

    bc=cfg["breach_classification"]
    _require(bc.get("eligible")=="N==0", "breach eligible mismatch")
    _require(bc.get("affected_cells_descriptive_only")=="N==1", "breach N==1 mismatch")
    _require(bc.get("rerun_required")=="N==2 and C==1", "breach rerun mismatch")
    _require(bc.get("invalid_background_load")=="N>=3 or (N==2 and C==2)", "breach invalid mismatch")

    gates=cfg.get("gates")
    _require(gates==["pre_launch","post_run","pre_analysis","post_analysis"], "gates must be exact ordered list")

    fields=cfg.get("fields",{})
    _require(isinstance(fields, dict), "fields must be object")
    for name in NUMERIC_FINAL_PRELAUNCH_FIELDS + PILOT_FIELDS + PREFLIGHT_FIELDS:
        _require(name in fields, f"missing prelaunch field: {name}")
    for name in NUMERIC_FINAL_PRELAUNCH_FIELDS:
        v=fields[name]
        if _is_pending(v):
            _require(v=="REQUIRED_AT_FINAL_PRELAUNCH_LOCK", f"{name} pending marker mismatch")
            _require(allow_pending_prelaunch and not for_execution, f"{name} unresolved - execution/prelaunch-finalization blocked")
        else:
            _require(_is_number(v) and float(v)>0, f"{name} must be positive number when resolved")
            if name in ("probe_interval_n","r_max","seed_A","seed_B"):
                _require(float(v).is_integer(), f"{name} must be integer")
    for name in PILOT_FIELDS:
        v=fields[name]
        if _is_pending(v):
            _require(v=="REQUIRED_FROM_AUTHORIZED_PILOT", f"{name} pending marker mismatch")
            _require(allow_pending_prelaunch and not for_execution, f"{name} unresolved - execution blocked")
        else:
            _require(_is_number(v) and float(v)>0 and float(v).is_integer(), f"{name} must be positive integer when resolved")
    for name in PREFLIGHT_FIELDS:
        v=fields[name]
        if _is_pending(v):
            _require(v=="REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK", f"{name} pending marker mismatch")
            _require(allow_pending_prelaunch and not for_execution, f"{name} unresolved - execution blocked")
        else:
            _require(isinstance(v,(dict,list)) and len(v)>0, f"{name} must be non-empty structure when resolved")
    for k,v in fields.items():
        _require(v is not None, f"field {k} cannot be null")

    if for_execution:
        unresolved=[k for k,v in fields.items() if _is_pending(v)]
        _require(not unresolved, f"unresolved prelaunch fields: {unresolved}")

def unresolved_fields(cfg: Dict[str, Any]):
    return [k for k,v in cfg.get("fields",{}).items() if _is_pending(v)]
