import copy

BASE_CONFIG = {
    "schema": "phase10.workstream_c.run_002.config.v1",
    "run_id": "run_002",
    "status": "PREPARATION_ONLY",
    "execution_authorized": False,
    "pilot_authorized": False,
    "primary_warm_variant_rule": "CELL_CLASS_AND_DRIFT_RULE_V1",
    "primary_mode_by_cell_class": {"micro": "STEADY_STATE_WARM", "meso": "STEADY_STATE_WARM", "large": "FRESH_PROCESS_WARM"},
    "alternate_variant_policy": "SECONDARY_CONTEXT_ONLY_NON_POOLED_NON_WINNER",
    "schedules": ["SCHEDULE_A", "SCHEDULE_B"],
    "warm_variants": ["STEADY_STATE_WARM", "FRESH_PROCESS_WARM"],
    "cold_mode": "COLD_FRESH_PROCESS",
    "winner_family_warm_only": ["encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"],
    "cold_metrics_descriptive_only": ["cold_import_time", "cold_snapshot_load_time"],
    "statistical_rules": {
        "mme_favorable_ratio_min": 1.10,
        "ci_level": 0.95,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261205,
        "ci_method": "percentile",
        "resampling_unit": "matched_pair_joint",
        "same_sign_both_schedules_required": True,
        "p_value_winner_gate": False,
        "transparency_metric_scope": ["encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"],
        "per_metric_pass_ci_halfwidth_pct_max": 10.0,
        "per_metric_pass_cv_pct_max": 10.0,
        "warm_df_floor": 20,
        "warmup_units_min": 5,
        "min_wall_time_per_unit_ms": 10,
        "target_wall_time_per_unit_ms": 50,
        "drift": {
            "threshold_pct": 10.0,
            "alpha": 0.05,
            "consecutive_breach_windows_required": 2,
            "p_value_method": "PENDING_VALIDATED_METHOD_REQUIRED",
            "inferential_p_value_usable_for_execution": False,
        },
    },
    "breach_classification": {
        "eligible": "N==0",
        "affected_cells_descriptive_only": "N==1",
        "rerun_required": "N==2 and C==1",
        "invalid_background_load": "N>=3 or (N==2 and C==2)",
    },
    "gates": ["pre_launch", "post_run", "pre_analysis", "post_analysis"],
    "provenance_bindings": {},
    "fields": {
        "probe_interval_n": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "r_max": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "wall_time_cap_s": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "B_micro_meso": "REQUIRED_FROM_AUTHORIZED_PILOT",
        "B_large": "REQUIRED_FROM_AUTHORIZED_PILOT",
        "seed_A": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "seed_B": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "washout_duration_s": "REQUIRED_AT_FINAL_PRELAUNCH_LOCK",
        "k_values": "REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK",
        "unit_budget": "REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK",
    },
    "reject_run_001_config": True,
}


def cfg():
    return copy.deepcopy(BASE_CONFIG)


def good_blocks(rtf_base=120, nrtf_base=100, n=4, warmup=5):
    rtf = []
    nrtf = []
    for i in range(n):
        rtf.append({
            "block_id": f"rtf_{i}",
            "pair_id": f"p{i}",
            "observations": [rtf_base, rtf_base, rtf_base],
            "warmup_discarded": warmup,
            "wall_time_cap_reached": False,
        })
        nrtf.append({
            "block_id": f"nrtf_{i}",
            "pair_id": f"p{i}",
            "observations": [nrtf_base, nrtf_base, nrtf_base],
            "warmup_discarded": warmup,
            "wall_time_cap_reached": False,
        })
    return rtf, nrtf


def make_input(metric="encode_chars_per_s", cell_class="micro", variant="STEADY_STATE_WARM", rtf_base=120, nrtf_base=100, n=4, with_gates_pass=True, include_both=True):
    rtf, nrtf = good_blocks(rtf_base, nrtf_base, n=n)
    cell = {
        "cell_id": "c1",
        "cell_class": cell_class,
        "metric": metric,
        "variant": variant,
        "context_role": "PRIMARY",
        "min_units_per_block": 3,
        "rtf_blocks": rtf,
        "nrtf_blocks": nrtf,
    }
    if variant == "STEADY_STATE_WARM":
        cell["steady_state_probes"] = {
            "probe_indices": [0, 1, 2, 3, 4],
            "probe_values": [100, 100, 100, 100, 100],
            "probe_interval_n": 1,
            "r_max": 10,
        }
    data = {
        "run_id": "run_002",
        "schedules": {
            "SCHEDULE_A": {"cells": [copy.deepcopy(cell)]},
            "SCHEDULE_B": {"cells": [copy.deepcopy(cell)]},
        },
        "gates": {g: {"pass": with_gates_pass} for g in ["pre_launch", "post_run", "pre_analysis", "post_analysis"]},
    }
    if not include_both:
        del data["schedules"]["SCHEDULE_B"]
    return data
