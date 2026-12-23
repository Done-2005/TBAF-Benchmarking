"""Analysis for run_002 from structured measurement records (synthetic-fixture testable).

No benchmark execution. Consumes in-memory records.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence
import math

from .run002_stats import (
    WINNER_FAMILY, THROUGHPUT_METRICS, LATENCY_METRICS, COLD_DESCRIPTIVE_METRICS,
    median, ratio_hat_from_pairs, favorable_ratio, paired_bootstrap_ratio_ci, cv_pct, holm_adjust
)
from .run002_drift import detect_state_drift, classify_breach_sequence


class AnalysisError(ValueError):
    pass


def validate_warm_cell(cell: Dict[str, Any]) -> Dict[str, Any]:
    # cell: {cell_id, metric, schedule, blocks:[{block_id, pair_id, units:[...], warmup_discarded:int, probe_indices:[], probe_values:[] , wall_time_cap_reached:bool}]}
    blocks = cell.get("blocks", [])
    min_blocks = int(cell["min_blocks"])
    min_units = int(cell["min_units_per_block"])
    warm_df_floor = int(cell.get("warm_df_floor", 20))
    issues = []
    if len(blocks) < min_blocks:
        issues.append("BLOCK_COUNT_BELOW_MIN")
    total_df = 0
    for b in blocks:
        units = b.get("units", [])
        if len(units) < min_units:
            issues.append(f"BLOCK_UNITS_BELOW_MIN:{b.get('block_id')}")
        if b.get("wall_time_cap_reached") and (len(blocks) < min_blocks or len(units) < min_units):
            issues.append(f"WALL_TIME_CAP_BEFORE_FLOOR:{b.get('block_id')}")
        total_df += max(0, len(units) - 1)
    if total_df < warm_df_floor:
        issues.append("DF_WITHIN_CELL_BELOW_20")
    underpowered = len(issues) > 0
    return {"underpowered": underpowered, "issues": issues, "df_within_cell": total_df, "n_blocks": len(blocks)}


def compute_block_median(block: Dict[str, Any]) -> float:
    units = block.get("units")
    if not units:
        raise AnalysisError("block has no units")
    return median([float(u) for u in units])


def classify_warm_primary(cell: Dict[str, Any]) -> Dict[str, Any]:
    """Apply CELL_CLASS_AND_DRIFT_RULE_V1 for one warm cell record."""
    rule = cell.get("primary_warm_variant_rule")
    if rule != "CELL_CLASS_AND_DRIFT_RULE_V1":
        raise AnalysisError("primary_warm_variant_rule mismatch")
    primary = cell["primary_mode_by_cell_class"][cell["cell_class"]]
    drift = {"state_drift": False}
    if primary == "STEADY_STATE_WARM":
        probes = cell.get("steady_state_probes", {})
        drift = detect_state_drift(
            probes["probe_indices"], probes["probe_values"],
            alpha=float(cell.get("drift_alpha", 0.05)),
            threshold_pct=float(cell.get("drift_threshold_pct", 10.0)),
        )
        if drift["state_drift"]:
            primary_used = "FRESH_PROCESS_WARM"
            invalidated = "STEADY_STATE_WARM"
        else:
            primary_used = "STEADY_STATE_WARM"
            invalidated = None
    else:
        primary_used = "FRESH_PROCESS_WARM"
        invalidated = None
    return {"primary_planned": primary, "primary_used": primary_used, "invalidated": invalidated, "drift": drift}


def analyze_paired_metric(cell: Dict[str, Any]) -> Dict[str, Any]:
    metric = cell["metric"]
    if metric not in WINNER_FAMILY and metric not in COLD_DESCRIPTIVE_METRICS:
        raise AnalysisError(f"metric not allowed for cross-tokenizer analysis: {metric}")
    if metric in COLD_DESCRIPTIVE_METRICS:
        status = "DESCRIPTIVE_ONLY_COLD"
    else:
        status = "WARM_INFERENTIAL_CANDIDATE"

    # paired blocks by pair_id
    rtf = {b["pair_id"]: compute_block_median(b) for b in cell["rtf_blocks"]}
    nrtf = {b["pair_id"]: compute_block_median(b) for b in cell["nrtf_blocks"]}
    pair_ids = sorted(set(rtf) & set(nrtf))
    if len(pair_ids) < 2:
        raise AnalysisError("need >=2 matched pairs")
    rtf_vals = [rtf[p] for p in pair_ids]
    nrtf_vals = [nrtf[p] for p in pair_ids]
    boot = paired_bootstrap_ratio_ci(rtf_vals, nrtf_vals, resamples=int(cell.get("bootstrap_resamples", 10000)), seed=int(cell.get("bootstrap_seed", 20261205)), ci_level=float(cell.get("ci_level", 0.95)))
    fr = favorable_ratio(metric, boot["ratio_hat"])
    # CI on favorable ratio: if throughput use ratio CI; if latency invert bounds
    if metric in THROUGHPUT_METRICS:
        fr_low, fr_high = boot["ci_low"], boot["ci_high"]
    else:
        fr_low, fr_high = 1.0 / boot["ci_high"], 1.0 / boot["ci_low"]
    result = {
        "cell_id": cell["cell_id"], "metric": metric, "status": status,
        "pair_count": len(pair_ids), "ratio_hat": boot["ratio_hat"],
        "ratio_ci_low": boot["ci_low"], "ratio_ci_high": boot["ci_high"],
        "favorable_ratio": fr, "favorable_ratio_ci_low": fr_low, "favorable_ratio_ci_high": fr_high,
        "ci_halfwidth_pct": boot["ci_halfwidth_pct"],
        "bootstrap_resamples": boot["resamples"], "bootstrap_seed": boot["seed"],
    }

    if metric in COLD_DESCRIPTIVE_METRICS:
        result["winner_eligible"] = False
        result["winner_decision"] = "NOT_EVALUATED_DESCRIPTIVE_ONLY_COLD"
        return result

    # warm inferential checks
    gate_fail = bool(cell.get("gate_fail", False))
    cv = float(cell.get("cv_pct", 0.0))
    per_metric_pass = (boot["ci_halfwidth_pct"] <= 10.0) and (cv <= 10.0)
    mme_ok = (fr >= 1.10) and (fr_low >= 1.10)
    ci_excludes_1 = fr_low > 1.0
    schedule_signs = cell.get("schedule_signs", [])  # list of +1/-1
    same_sign_ok = len(schedule_signs) == 2 and all(s == schedule_signs[0] for s in schedule_signs) and schedule_signs[0] in (1, -1)
    # same sign means favorable direction same in both schedules
    favorable_both = len(schedule_signs) == 2 and all(s > 0 for s in schedule_signs)
    result.update({
        "winner_eligible": True,
        "cv_pct": cv,
        "per_metric_pass": per_metric_pass,
        "mme_ok": mme_ok,
        "ci_excludes_1": ci_excludes_1,
        "same_sign_both_schedules": same_sign_ok,
        "both_schedules_favorable": favorable_both,
        "gate_fail": gate_fail,
    })
    result["winner_decision"] = "CANDIDATE" if (per_metric_pass and mme_ok and ci_excludes_1 and favorable_both and not gate_fail) else "NOT_DECLARED"
    return result


def classify_breach(windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    breached = []
    for w in windows:
        mean = float(w["mean_cpu_pct"]); p95 = float(w["p95_cpu_pct"]); mx = float(w["max_cpu_pct"])
        breached.append((mean > 5.0) or (p95 > 8.0) or (mx > 10.0))
    out = classify_breach_sequence(breached)
    out["window_count"] = len(windows)
    return out
