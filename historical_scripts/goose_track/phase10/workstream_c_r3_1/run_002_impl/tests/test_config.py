import json, sys
from pathlib import Path
# import by path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from run_002_impl.run002_config import validate_config, ConfigError

BASE = {
    "schema": "phase10.workstream_c.run_002.config.v1",
    "run_id": "run_002",
    "status": "PREPARATION_ONLY",
    "execution_authorized": False,
    "pilot_authorized": False,
    "primary_warm_variant_rule": "CELL_CLASS_AND_DRIFT_RULE_V1",
    "schedules": ["SCHEDULE_A", "SCHEDULE_B"],
    "warm_variants": ["STEADY_STATE_WARM", "FRESH_PROCESS_WARM"],
    "cold_mode": "COLD_FRESH_PROCESS",
    "winner_family_warm_only": ["encode_chars_per_s","encode_bytes_per_s","encode_docs_per_s","encode_latency_ms_per_input"],
    "cold_metrics_descriptive_only": ["cold_import_time","cold_snapshot_load_time"],
    "statistical_rules": {
        "mme_favorable_ratio_min": 1.10,
        "ci_level": 0.95,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261205,
        "ci_method": "percentile",
        "resampling_unit": "matched_pair_joint",
        "same_sign_both_schedules_required": True,
        "holm_family": "all_directly_comparable_warm_cell_metric_comparisons",
        "holm_alpha": 0.05,
        "per_metric_pass_ci_halfwidth_pct_max": 10.0,
        "per_metric_pass_cv_pct_max": 10.0,
        "warm_df_floor": 20,
        "warmup_units_min": 5,
        "min_wall_time_per_unit_ms": 10,
        "target_wall_time_per_unit_ms": 50,
        "drift": {"threshold_pct":10.0,"alpha":0.05,"consecutive_breach_windows_required":2}
    },
    "breach_classification": {
        "eligible":"N==0","affected_cells_descriptive_only":"N==1","rerun_required":"N==2 and C==1","invalid_background_load":"N>=3 or (N==2 and C==2)"
    },
    "gates": ["pre_launch","post_run","pre_analysis","post_analysis"],
    "provenance_bindings": {},
    "fields": {
        "probe_interval_n":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "r_max":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "wall_time_cap_s":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "B_micro_meso":"REQUIRED_FROM_AUTHORIZED_PILOT",
        "B_large":"REQUIRED_FROM_AUTHORIZED_PILOT",
        "seed_A":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "seed_B":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "washout_duration_s":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "k_values":"REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK",
        "unit_budget":"REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK"
    },
    "reject_run_001_config": True,
    "allow_run_001_reference": True
}


def test_valid_config_passes():
    validate_config(json.loads(json.dumps(BASE)))


def test_rejects_run_001_run_id():
    cfg = json.loads(json.dumps(BASE)); cfg['run_id']='run_001'
    try:
        validate_config(cfg); assert False, 'expected'
    except ConfigError:
        pass


def test_rejects_missing_probe_interval():
    cfg = json.loads(json.dumps(BASE)); del cfg['fields']['probe_interval_n']
    try:
        validate_config(cfg); assert False
    except ConfigError:
        pass


def test_rejects_wrong_winner_family():
    cfg = json.loads(json.dumps(BASE)); cfg['winner_family_warm_only'].append('cold_import_time')
    try:
        validate_config(cfg); assert False
    except ConfigError:
        pass
