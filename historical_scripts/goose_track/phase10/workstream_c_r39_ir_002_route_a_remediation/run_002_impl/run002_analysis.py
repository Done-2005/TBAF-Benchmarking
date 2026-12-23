"""End-to-end C-R2.2 analysis orchestration for run_002 (C-R3.9).

Deterministic, synthetic-testable. No execution. No hidden defaults.
"""
from __future__ import annotations
from typing import Any, Dict, List, Sequence, Tuple
import math

from run002_config import validate_config, unresolved_fields
from run002_stats import (
    WINNER_FAMILY, COLD_DESCRIPTIVE_METRICS, THROUGHPUT_METRICS,
    median, ratio_hat_from_pairs, favorable_ratio, paired_bootstrap_ratio_ci,
    cv_pct,
)
from run002_drift import evaluate_probe_drift, classify_breach_sequence, sustained_above_threshold


class AnalysisError(ValueError):
    pass


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AnalysisError(msg)


def _finite(x: Any, name: str) -> float:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
        raise AnalysisError(f"{name} must be finite number")
    return float(x)


def _validate_block(block: Dict[str, Any], *, warm: bool) -> None:
    _req(isinstance(block, dict), "block must be object")
    allowed_block = {"block_id","pair_id","observations","warmup_discarded","wall_time_cap_reached","timer_ticks"}
    unknown = sorted(set(block.keys()) - allowed_block)
    _req(not unknown, f"block has unknown keys (fail-closed): {unknown}")
    for k in ["block_id", "pair_id", "observations"]:
        _req(k in block, f"block missing {k}")
    _req(isinstance(block.get("block_id"), str) and block.get("block_id") != "", "block_id must be non-empty string")
    _req(isinstance(block.get("pair_id"), str) and block.get("pair_id") != "", "pair_id must be non-empty string")
    obs = block["observations"]
    _req(isinstance(obs, list) and len(obs) > 0, f"block {block.get('block_id')} observations must be non-empty list")
    for i, v in enumerate(obs):
        _finite(v, f"observation[{i}]")
    if warm:
        _req("warmup_discarded" in block, "warm block missing warmup_discarded")
        wd = block["warmup_discarded"]
        _req(isinstance(wd, int) and not isinstance(wd, bool) and wd >= 0, "warmup_discarded must be non-negative int")
        _req("wall_time_cap_reached" in block, "warm block missing wall_time_cap_reached")
        _req(isinstance(block["wall_time_cap_reached"], bool), "wall_time_cap_reached must be bool")
        # timer tick/probe metadata optional but if present validated
        if "timer_ticks" in block:
            ticks = block["timer_ticks"]
            _req(isinstance(ticks, list) and len(ticks) == len(obs), "timer_ticks must align with observations")
            for t in ticks:
                _req(isinstance(t, dict), "timer tick must be object")
                allowed_tick = {"scheduled_t_s","actual_t_s","missing"}
                unknown_tick = sorted(set(t.keys()) - allowed_tick)
                _req(not unknown_tick, f"timer tick has unknown keys (fail-closed): {unknown_tick}")
                for k in ["scheduled_t_s", "actual_t_s", "missing"]:
                    _req(k in t, f"timer tick missing {k}")
                st=_finite(t["scheduled_t_s"], "scheduled_t_s")
                at=_finite(t["actual_t_s"], "actual_t_s")
                _req(st >= 0, "scheduled_t_s must be >= 0")
                _req(at >= 0, "actual_t_s must be >= 0")
                _req(isinstance(t["missing"], bool), "missing must be bool")


def _block_median(block: Dict[str, Any]) -> float:
    return median([float(v) for v in block["observations"]])


def _collect_pairs(rtf_blocks: Sequence[Dict[str, Any]], nrtf_blocks: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[float], List[float]]:
    rtf = {}
    nrtf = {}
    for b in rtf_blocks:
        _req(isinstance(b, dict), "rtf block must be object")
        _req(isinstance(b.get("pair_id"), str) and b.get("pair_id")!="", "pair_id must be non-empty string")
        _req(b["pair_id"] not in rtf, f"duplicate rtf pair_id {b['pair_id']}")
        rtf[b["pair_id"]] = _block_median(b)
    for b in nrtf_blocks:
        _req(isinstance(b, dict), "nrtf block must be object")
        _req(isinstance(b.get("pair_id"), str) and b.get("pair_id")!="", "pair_id must be non-empty string")
        _req(b["pair_id"] not in nrtf, f"duplicate nrtf pair_id {b['pair_id']}")
        nrtf[b["pair_id"]] = _block_median(b)
    pair_ids = sorted(set(rtf) & set(nrtf))
    _req(len(pair_ids) >= 2, "need >=2 matched pairs")
    _req(set(rtf.keys()) == set(nrtf.keys()), "rtf/nrtf pair_id sets must match exactly")
    return pair_ids, [rtf[p] for p in pair_ids], [nrtf[p] for p in pair_ids]


def _compute_schedule_signs(metric: str, rtf_vals: Sequence[float], nrtf_vals: Sequence[float]) -> Dict[str, Any]:
    """Compute per-schedule favorable direction from observed paired medians (C-R2.2 A5/A6).
    Direction is evidence only; winner decision uses frozen A10 predicate (no p-value gate)."""
    diffs = []
    for r, n in zip(rtf_vals, nrtf_vals):
        if metric in THROUGHPUT_METRICS:
            diffs.append(float(r) - float(n))
        else:
            diffs.append(float(n) - float(r))  # lower is better
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    if pos == len(diffs):
        sign = 1
    elif neg == len(diffs):
        sign = -1
    else:
        sign = 0
    return {"sign": sign, "n_pairs": len(diffs), "n_favorable": pos, "n_unfavorable": neg, "n_ties": len(diffs)-pos-neg,
            "direction_method": "observed_paired_median_difference_sign", "p_values_computed": False, "holm_computed": False, "decision_role":"EVIDENCE_ONLY_NOT_WINNER_GATE"}


def _validate_gates(gates: Dict[str, Any]) -> Dict[str, Any]:
    required = ["pre_launch", "post_run", "pre_analysis", "post_analysis"]
    _req(isinstance(gates, dict), "gates must be object")
    unknown = sorted(set(gates.keys()) - set(required))
    _req(not unknown, f"unknown gates (fail-closed): {unknown}")
    missing = [g for g in required if g not in gates]
    _req(not missing, f"missing gates: {missing}")
    outcomes = {}
    all_pass = True
    for g in required:
        rec = gates[g]
        _req(isinstance(rec, dict), f"gate {g} must be object")
        unknown_rec = sorted(set(rec.keys()) - {"pass","details"})
        _req(not unknown_rec, f"gate {g} has unknown keys (fail-closed): {unknown_rec}")
        _req("pass" in rec, f"gate {g} missing pass")
        _req(isinstance(rec["pass"], bool), f"gate {g} pass must be bool")
        outcomes[g] = {"pass": rec["pass"], "details": rec.get("details")}
        if not rec["pass"]:
            all_pass = False
    return {"all_pass": all_pass, "gate_outcomes": outcomes, "missing": []}


def _validate_warm_cell_meta(cell: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    issues = []
    if not isinstance(cell, dict):
        return ["cell_not_object"]
    allowed_cell = {"cell_id","cell_class","metric","variant","rtf_blocks","nrtf_blocks","context_role","min_units_per_block","steady_state_probes","fresh_process_fallback","timer_ticks_required","schedule"}
    unknown = sorted(set(cell.keys()) - allowed_cell)
    if unknown:
        issues.append(f"unknown_keys:{unknown}")
    for k in ["cell_id", "cell_class", "metric", "variant", "rtf_blocks", "nrtf_blocks"]:
        if k not in cell:
            issues.append(f"missing:{k}")
    if issues:
        return issues
    cls = cell["cell_class"]
    metric = cell["metric"]
    variant = cell["variant"]
    if not isinstance(cell.get("cell_id"), str) or cell.get("cell_id")=="":
        issues.append("invalid_cell_id")
    if not isinstance(cell.get("metric"), str) or cell.get("metric")=="":
        issues.append("invalid_metric")
    if "context_role" in cell and cell.get("context_role") not in ("PRIMARY","SECONDARY_CONTEXT_ONLY"):
        issues.append("invalid_context_role")
    if "min_units_per_block" in cell and (not isinstance(cell.get("min_units_per_block"), int) or isinstance(cell.get("min_units_per_block"), bool) or cell.get("min_units_per_block") < 1):
        issues.append("invalid_min_units_per_block")
    if "timer_ticks_required" in cell and not isinstance(cell.get("timer_ticks_required"), bool):
        issues.append("invalid_timer_ticks_required")
    if not isinstance(cls, str) or cls not in ("micro", "meso", "large"):
        issues.append("invalid_cell_class")
    if not isinstance(metric, str) or (metric not in WINNER_FAMILY and metric not in COLD_DESCRIPTIVE_METRICS):
        issues.append("metric_not_allowed")
    primary = cfg["primary_mode_by_cell_class"].get(cls)
    if not isinstance(variant, str) or variant not in ("STEADY_STATE_WARM", "FRESH_PROCESS_WARM"):
        issues.append("invalid_variant")
    if variant == "STEADY_STATE_WARM" and cls == "large":
        issues.append("large_cannot_use_steady_state_primary")
    if cls in ("micro", "meso") and primary != "STEADY_STATE_WARM":
        issues.append("micro_meso_primary_must_be_steady_state")
    if cls == "large" and primary != "FRESH_PROCESS_WARM":
        issues.append("large_primary_must_be_fresh_process")
    # secondary context only never winner
    if cell.get("context_role") == "SECONDARY_CONTEXT_ONLY":
        # allowed to exist but excluded from primary winner
        pass
    if variant == "STEADY_STATE_WARM":
        probes = cell.get("steady_state_probes")
        if not isinstance(probes, dict):
            issues.append("missing_steady_state_probes")
        else:
            allowed_probe = {"probe_indices","probe_values","probe_interval_n","r_max"}
            unknown_probe = sorted(set(probes.keys()) - allowed_probe)
            if unknown_probe:
                issues.append(f"unknown_probe_keys:{unknown_probe}")
            for k in ["probe_indices", "probe_values", "probe_interval_n", "r_max"]:
                if k not in probes:
                    issues.append(f"missing_probe_field:{k}")
    # warmup discard/wall cap
    min_warmup = int(cfg["statistical_rules"]["warmup_units_min"])
    for side in ("rtf_blocks", "nrtf_blocks"):
        blocks = cell.get(side, [])
        if not isinstance(blocks, list) or len(blocks) < 2:
            issues.append(f"{side}_insufficient")
            continue
        for b in blocks:
            if not isinstance(b, dict):
                issues.append(f"{side}_invalid_block:not_object")
                continue
            try:
                _validate_block(b, warm=True)
            except Exception as e:
                issues.append(f"{side}_invalid_block:{b.get('block_id')}:{e}")
                continue
            if b["warmup_discarded"] < min_warmup:
                issues.append(f"warmup_discarded_below_min:{b.get('block_id')}")
            if b.get("wall_time_cap_reached") is True and len(b.get("observations", [])) < int(cell.get("min_units_per_block", 1)):
                issues.append(f"wall_time_cap_before_floor:{b.get('block_id')}")
            # timer tick metadata required when present in schema context? C-R3.4 fail-closed: if cell declares timer_ticks_required true, require timer_ticks.
            if cell.get("timer_ticks_required") is True and "timer_ticks" not in b:
                issues.append(f"missing_timer_ticks:{b.get('block_id')}")
    # r_max/probe count boundary when steady state
    if variant == "STEADY_STATE_WARM" and isinstance(cell.get("steady_state_probes"), dict):
        p = cell["steady_state_probes"]
        try:
            idx = p.get("probe_indices", [])
            vals = p.get("probe_values", [])
            if not isinstance(idx, list) or not isinstance(vals, list):
                issues.append("probe_indices_values_not_lists")
            elif len(idx) != len(vals):
                issues.append("probe_length_mismatch")
            elif len(idx) < 2:
                issues.append("probe_count_below_2")
            r_max = p.get("r_max")
            if not isinstance(r_max, int) or isinstance(r_max, bool) or r_max < 1:
                issues.append("r_max_invalid")
            if isinstance(r_max, int) and isinstance(idx, list) and len(idx) > r_max:
                issues.append("probe_count_exceeds_r_max")
            pin = p.get("probe_interval_n")
            if not isinstance(pin, int) or isinstance(pin, bool) or pin < 1:
                issues.append("probe_interval_n_invalid")
            # basic spacing consistency: probe_indices should be strictly increasing
            if isinstance(idx, list) and isinstance(vals, list) and len(idx) >= 2:
                if any((not isinstance(i,int)) or isinstance(i,bool) for i in idx):
                    issues.append("probe_index_not_int")
                elif any(i < 0 for i in idx):
                    issues.append("probe_index_negative")
                elif any(b<=a for a,b in zip(idx, idx[1:])):
                    issues.append("probe_indices_not_strictly_increasing")
                else:
                    gaps = [b-a for a,b in zip(idx, idx[1:])]
                    # if probe_interval_n is resolved (int), require consistent spacing
                    if isinstance(pin,int) and not isinstance(pin,bool) and pin > 0 and any(g != pin for g in gaps):
                        issues.append("probe_spacing_inconsistent_with_probe_interval_n")
            if isinstance(vals, list):
                for vv in vals:
                    try:
                        _finite(vv, "probe_value")
                    except Exception:
                        issues.append("probe_value_invalid")
                        break
        except Exception:
            issues.append("probe_validation_error")
    return issues


def analyze_run(input_data: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    validate_config(cfg, allow_pending_prelaunch=True, for_execution=False)
    _req(isinstance(input_data, dict), "input_data must be object")
    allowed_input = {"run_id","schedules","gates"}
    unknown_input = sorted(set(input_data.keys()) - allowed_input)
    _req(not unknown_input, f"unknown input top-level fields (fail-closed): {unknown_input}")
    _req(input_data.get("run_id") == "run_002", "input run_id must be run_002")
    for k in ["schedules", "gates"]:
        _req(k in input_data, f"missing input field: {k}")

    gates_eval = _validate_gates(input_data["gates"])

    schedules = input_data["schedules"]
    _req(isinstance(schedules, dict), "schedules must be object")
    _req(set(schedules.keys()) == {"SCHEDULE_A", "SCHEDULE_B"}, "both SCHEDULE_A and SCHEDULE_B required")
    for sid in ["SCHEDULE_A", "SCHEDULE_B"]:
        _req(isinstance(schedules[sid], dict), f"{sid} must be object")
        unknown_sched = sorted(set(schedules[sid].keys()) - {"cells"})
        _req(not unknown_sched, f"{sid} has unknown keys (fail-closed): {unknown_sched}")
        _req(isinstance(schedules[sid].get("cells"), list), f"{sid}.cells must be list")

    # flatten and validate cells
    all_cells = []
    for sid in ["SCHEDULE_A", "SCHEDULE_B"]:
        for cell in schedules[sid]["cells"]:
            _req(isinstance(cell, dict), "cell must be object")
            c = dict(cell)
            c["schedule"] = sid
            all_cells.append(c)

    # reject duplicate cell identity within schedule
    seen = set()
    for c in all_cells:
        ident = (c.get("schedule"), c.get("cell_id"), c.get("metric"), c.get("variant"), c.get("context_role", "PRIMARY"))
        _req(ident not in seen, f"duplicate cell identity: {ident}")
        seen.add(ident)

    exclusions = []
    metric_results = []
    family_members = []  # (cell_id, metric)

    # Build family from primary warm inferential cells only
    primary_warm = []
    for c in all_cells:
        issues = _validate_warm_cell_meta(c, cfg)
        context_role = c.get("context_role", "PRIMARY")
        if context_role == "SECONDARY_CONTEXT_ONLY":
            exclusions.append({"schedule": c.get("schedule"), "cell_id": c.get("cell_id"), "metric": c.get("metric"), "reason": "SECONDARY_CONTEXT_ONLY_EXCLUDED"})
            continue
        if issues:
            # C-R3.3 F-004: malformed required inputs hard-fail (no silent exclusion that could mask bad evidence).
            raise AnalysisError(f"INVALID_WARM_CELL:{c.get('schedule')}:{c.get('cell_id')}:{c.get('metric')}:{issues}")
        metric = c["metric"]
        if metric in COLD_DESCRIPTIVE_METRICS:
            # descriptive only
            try:
                pair_ids, rtf_vals, nrtf_vals = _collect_pairs(c["rtf_blocks"], c["nrtf_blocks"])
                boot = paired_bootstrap_ratio_ci(rtf_vals, nrtf_vals, resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
                fr = favorable_ratio(boot["ratio_hat"], metric)
                fr_low, fr_high = 1.0/boot["ci_high"], 1.0/boot["ci_low"]
                metric_results.append({
                    "schedule": c["schedule"], "cell_id": c["cell_id"], "cell_class": c["cell_class"], "metric": metric,
                    "status": "DESCRIPTIVE_ONLY_COLD", "winner_eligible": False, "winner_decision": "NOT_EVALUATED_DESCRIPTIVE_ONLY_COLD",
                    "pair_count": len(pair_ids), "ratio_hat": boot["ratio_hat"], "ratio_ci_low": boot["ci_low"], "ratio_ci_high": boot["ci_high"],
                    "favorable_ratio": fr, "favorable_ratio_ci_low": fr_low, "favorable_ratio_ci_high": fr_high,
                    "ci_halfwidth_pct": boot["ci_halfwidth_pct"], "exclusion_reason": None
                })
            except Exception as e:
                exclusions.append({"schedule": c.get("schedule"), "cell_id": c.get("cell_id"), "metric": metric, "reason": f"COLD_ANALYSIS_ERROR:{e}"})
            continue
        if metric not in WINNER_FAMILY:
            exclusions.append({"schedule": c.get("schedule"), "cell_id": c.get("cell_id"), "metric": metric, "reason": "METRIC_NOT_IN_WARM_WINNER_FAMILY"})
            continue
        primary_warm.append(c)

    # group by (cell_id, metric) across schedules
    groups: Dict[Tuple[str,str], Dict[str, Any]] = {}
    for c in primary_warm:
        key = (c["cell_id"], c["metric"])
        groups.setdefault(key, {})[c["schedule"]] = c

    comparison_rows = []
    for (cell_id, metric), by_sched in sorted(groups.items()):
        if set(by_sched.keys()) != {"SCHEDULE_A", "SCHEDULE_B"}:
            exclusions.append({"cell_id": cell_id, "metric": metric, "reason": "MISSING_SCHEDULE", "schedules_present": sorted(by_sched.keys())})
            continue
        sched_results = {}
        sched_signs = []
        sched_favorable = []
        per_schedule_fail = False
        for sid in ["SCHEDULE_A", "SCHEDULE_B"]:
            c = by_sched[sid]
            # drift/fallback handling
            primary_used = c["variant"]
            drift_info = None
            invalidated = None
            if c["variant"] == "STEADY_STATE_WARM":
                probes = c["steady_state_probes"]
                drift_info = evaluate_probe_drift(probes["probe_indices"], probes["probe_values"], threshold_pct=float(cfg["statistical_rules"]["drift"]["threshold_pct"]))
                if drift_info["state_drift"]:
                    # mandatory fallback to fresh process
                    primary_used = "FRESH_PROCESS_WARM"
                    invalidated = "STEADY_STATE_WARM"
                    # fresh process evidence must exist
                    fp = c.get("fresh_process_fallback")
                    if not isinstance(fp, dict):
                        raise AnalysisError(f"STATE_DRIFT_FALLBACK_MISSING_FRESH_PROCESS_EVIDENCE:{sid}:{cell_id}:{metric}")
                    analysis_blocks_rtf = fp.get("rtf_blocks")
                    analysis_blocks_nrtf = fp.get("nrtf_blocks")
                    if not isinstance(analysis_blocks_rtf, list) or not isinstance(analysis_blocks_nrtf, list):
                        raise AnalysisError(f"STATE_DRIFT_FALLBACK_BLOCKS_MALFORMED:{sid}:{cell_id}:{metric}")
                    for b in analysis_blocks_rtf: _validate_block(b, warm=True)
                    for b in analysis_blocks_nrtf: _validate_block(b, warm=True)
                else:
                    analysis_blocks_rtf = c["rtf_blocks"]
                    analysis_blocks_nrtf = c["nrtf_blocks"]
            else:
                analysis_blocks_rtf = c["rtf_blocks"]
                analysis_blocks_nrtf = c["nrtf_blocks"]
            try:
                pair_ids, rtf_vals, nrtf_vals = _collect_pairs(analysis_blocks_rtf, analysis_blocks_nrtf)
            except Exception as e:
                exclusions.append({"schedule": sid, "cell_id": cell_id, "metric": metric, "reason": f"PAIR_ERROR:{e}"})
                per_schedule_fail = True
                continue
            boot = paired_bootstrap_ratio_ci(rtf_vals, nrtf_vals, resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
            fr = favorable_ratio(boot["ratio_hat"], metric)
            if metric in THROUGHPUT_METRICS:
                fr_low, fr_high = boot["ci_low"], boot["ci_high"]
            else:
                fr_low, fr_high = 1.0/boot["ci_high"], 1.0/boot["ci_low"]
            sign_info = _compute_schedule_signs(metric, rtf_vals, nrtf_vals)
            # A6.2/A10.4: EACH schedule must independently satisfy CI excludes 1.0 in favorable direction (same sign across schedules).
            sched_ci_excludes_1 = fr_low > 1.0
            sched_mme_ok = (fr >= float(cfg["statistical_rules"]["mme_favorable_ratio_min"]) and fr_low >= float(cfg["statistical_rules"]["mme_favorable_ratio_min"]))
            sched_results[sid] = {
                "pair_ids": pair_ids, "rtf_medians": rtf_vals, "nrtf_medians": nrtf_vals,
                "ratio_hat": boot["ratio_hat"], "ratio_ci_low": boot["ci_low"], "ratio_ci_high": boot["ci_high"],
                "favorable_ratio": fr, "favorable_ratio_ci_low": fr_low, "favorable_ratio_ci_high": fr_high,
                "ci_excludes_1_favorable": sched_ci_excludes_1,
                "mme_ok": sched_mme_ok,
                "ci_halfwidth_pct": boot["ci_halfwidth_pct"], "sign_info": sign_info,
                "primary_used": primary_used, "invalidated": invalidated, "drift_info": drift_info,
                "ci_method": "paired_bootstrap_percentile_resample_matched_pair_indices_jointly"
            }
            sched_signs.append(sign_info["sign"])
            sched_favorable.append(sign_info["sign"] > 0)
        if per_schedule_fail or set(sched_results.keys()) != {"SCHEDULE_A", "SCHEDULE_B"}:
            # malformed/missing per-schedule evidence is a hard failure (F-004)
            raise AnalysisError(f"MALFORMED_OR_INCOMPLETE_SCHEDULE_EVIDENCE:{cell_id}:{metric}")

        # A6.2/A10.4: each schedule's CI must independently exclude 1.0 in favorable direction (same sign). No pooled CI may compensate.
        # Combined pooled bootstrap is descriptive only and is NOT used as a winner gate.
        all_rtf=[]; all_nrtf=[]; all_pair_ids=[]
        for sid in ["SCHEDULE_A","SCHEDULE_B"]:
            sr=sched_results[sid]
            for pid,r,n in zip(sr["pair_ids"], sr["rtf_medians"], sr["nrtf_medians"]):
                all_pair_ids.append(f"{sid}:{pid}")
                all_rtf.append(r); all_nrtf.append(n)
        boot = paired_bootstrap_ratio_ci(all_rtf, all_nrtf, resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
        fr = favorable_ratio(boot["ratio_hat"], metric)
        if metric in THROUGHPUT_METRICS:
            fr_low, fr_high = boot["ci_low"], boot["ci_high"]
        else:
            fr_low, fr_high = 1.0/boot["ci_high"], 1.0/boot["ci_low"]
        # C-R3.9 (F-C38-IR-001): A7 CI-halfwidth must be computed and gated PER SCHEDULE (A and B independently).
        # No pooled A+B halfwidth may determine acceptance. Pooled bootstrap remains descriptive only.
        a7_halfwidth_by_schedule = {}
        a7_halfwidth_fail_reasons = []
        a7_halfwidth_gate_pass = True
        for sid in ["SCHEDULE_A","SCHEDULE_B"]:
            sr = sched_results[sid]
            try:
                sboot = paired_bootstrap_ratio_ci(sr["rtf_medians"], sr["nrtf_medians"], resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
                hw = float(sboot["ci_halfwidth_pct"])
                hw_pass = hw <= float(cfg["statistical_rules"]["per_metric_pass_ci_halfwidth_pct_max"])
                a7_halfwidth_by_schedule[sid] = {
                    "ratio_hat": sboot["ratio_hat"], "ci_lower": sboot["ci_low"], "ci_upper": sboot["ci_high"],
                    "ci_halfwidth_pct": hw, "ci_halfwidth_pass": hw_pass, "n_pairs": sboot["n_pairs"],
                    "resamples": sboot["n_resamples"], "seed": sboot["seed"], "ci_level": sboot["ci_level"],
                    "method": sboot["method"], "estimand": sboot["estimand"]
                }
                # keep per-schedule record consistent
                sr["a7_ci_halfwidth"] = a7_halfwidth_by_schedule[sid]
                sr["ci_halfwidth_pct_schedule"] = hw
                sr["ci_halfwidth_pass_schedule"] = hw_pass
                if not hw_pass:
                    a7_halfwidth_gate_pass = False
                    a7_halfwidth_fail_reasons.append(f"A7_CI_HALF_WIDTH_GT_10PCT:{sid}")
            except Exception as e:
                a7_halfwidth_gate_pass = False
                a7_halfwidth_by_schedule[sid] = {
                    "ratio_hat": None, "ci_lower": None, "ci_upper": None,
                    "ci_halfwidth_pct": None, "ci_halfwidth_pass": False, "n_pairs": len(sr.get("rtf_medians",[])),
                    "error": str(e), "reason_code": "A7_CI_INVALID_OR_INSUFFICIENT"
                }
                sr["a7_ci_halfwidth"] = a7_halfwidth_by_schedule[sid]
                sr["ci_halfwidth_pct_schedule"] = None
                sr["ci_halfwidth_pass_schedule"] = False
                a7_halfwidth_fail_reasons.append(f"A7_CI_INVALID_OR_INSUFFICIENT:{sid}:{e}")
        # C-R2.2 A7/AC-07a-R: block-level CV <= 0.10. CV computed over block-level medians per tokenizer side across schedules.
        # C-R3.8 CV-A (approved, C-R3.7-AMEND-01 / DEC-C-R3.7-AMB002-CV): per-side, per-schedule block-level median CV, ddof=1.
        # All four combinations must pass: SCHEDULE_A/RTF, SCHEDULE_A/NRTF, SCHEDULE_B/RTF, SCHEDULE_B/NRTF.
        # No pooling across schedules. No ratio-CV. Missing/malformed/non-finite/zero-mean/insufficient => fail-closed.
        cv_by_schedule_side = {}
        cv_gate_pass = True
        cv_fail_reasons = []
        rtf_block_medians=[]; nrtf_block_medians=[]
        for sid in ["SCHEDULE_A","SCHEDULE_B"]:
            if sid not in sched_results or not isinstance(sched_results.get(sid), dict):
                cv_gate_pass=False
                cv_fail_reasons.append(f"CV_SCHEDULE_ERROR:{sid}:missing_schedule_result")
                cv_by_schedule_side[sid]={"RTF":{"cv_pct":None,"pass":False,"reason_code":"CV_SCHEDULE_ERROR"},"NRTF":{"cv_pct":None,"pass":False,"reason_code":"CV_SCHEDULE_ERROR"}}
                continue
            sr=sched_results[sid]
            if not isinstance(sr.get("rtf_medians"), list) or not isinstance(sr.get("nrtf_medians"), list):
                cv_gate_pass=False
                cv_fail_reasons.append(f"CV_SCHEDULE_ERROR:{sid}:medians_missing_or_malformed")
                cv_by_schedule_side[sid]={"RTF":{"cv_pct":None,"pass":False,"reason_code":"CV_SCHEDULE_ERROR"},"NRTF":{"cv_pct":None,"pass":False,"reason_code":"CV_SCHEDULE_ERROR"}}
                continue
            rtf_block_medians.extend(sr["rtf_medians"])
            nrtf_block_medians.extend(sr["nrtf_medians"])
            for side_name, vals in [("RTF", list(sr["rtf_medians"])), ("NRTF", list(sr["nrtf_medians"]))]:
                try:
                    cv_v = cv_pct(vals, ddof=1)
                    ok = cv_v <= float(cfg["statistical_rules"]["per_metric_pass_cv_pct_max"])
                    cv_by_schedule_side.setdefault(sid,{})[side_name]={"cv_pct":cv_v,"n":len(vals),"ddof":1,"pass":ok}
                    if not ok:
                        cv_gate_pass=False; cv_fail_reasons.append(f"CV_GT_10PCT:{sid}:{side_name}")
                except Exception as e:
                    cv_gate_pass=False
                    cv_by_schedule_side.setdefault(sid,{})[side_name]={"cv_pct":None,"n":len(vals),"ddof":1,"pass":False,"error":str(e),"reason_code":"CV_INVALID"}
                    cv_fail_reasons.append(f"CV_INVALID:{sid}:{side_name}:{e}")
        # Legacy descriptive fields only (not gating); retained for traceability/debug only.
        try:
            cv_rtf = cv_pct(rtf_block_medians); cv_nrtf = cv_pct(nrtf_block_medians); cv = max(cv_rtf, cv_nrtf)
        except Exception:
            cv_rtf=cv_nrtf=cv=None
        cv_method="cv_a_per_tokenizer_side_per_schedule_block_level_median_ddof1_all_four_required"

        per_schedule_ci_ok = all(bool(sched_results[sid]["ci_excludes_1_favorable"]) for sid in ["SCHEDULE_A","SCHEDULE_B"])
        per_schedule_mme_ok = all(bool(sched_results[sid]["mme_ok"]) for sid in ["SCHEDULE_A","SCHEDULE_B"])

        comparison_rows.append({
            "comparison_id": f"{cell_id}::{metric}",
            "cell_id": cell_id,
            "metric": metric,
            "schedules": sched_results,
            "same_favorable_direction_both_schedules": (sched_signs[0] == sched_signs[1] and sched_signs[0] in (1,-1)),
            "both_schedules_favorable": all(sched_favorable),
            "schedule_signs": {k:v["sign_info"]["sign"] for k,v in sched_results.items()},
            "per_schedule_ci_excludes_1": {k:v["ci_excludes_1_favorable"] for k,v in sched_results.items()},
            "per_schedule_mme_ok": {k:v["mme_ok"] for k,v in sched_results.items()},
            "per_schedule_ci_ok": per_schedule_ci_ok,
            "per_schedule_mme_ok_all": per_schedule_mme_ok,
            # C-R3.9 (F-C38-IR-001): per-schedule A7 halfwidth gate results (authoritative for pass/fail)
            "a7_halfwidth_by_schedule": a7_halfwidth_by_schedule,
            "per_schedule_ci_halfwidth_pass": {k: bool(a7_halfwidth_by_schedule[k]["ci_halfwidth_pass"]) for k in ["SCHEDULE_A","SCHEDULE_B"]},
            "a7_halfwidth_gate_pass": a7_halfwidth_gate_pass,
            "a7_halfwidth_fail_reasons": a7_halfwidth_fail_reasons,
            # combined pooled stats are DESCRIPTIVE ONLY (must not replace per-schedule A6.2/A10.4/A7 gates)
            "pooled_descriptive_only": {
                "ratio_hat": boot["ratio_hat"],
                "ratio_ci_low": boot["ci_low"],
                "ratio_ci_high": boot["ci_high"],
                "favorable_ratio": fr,
                "favorable_ratio_ci_low": fr_low,
                "favorable_ratio_ci_high": fr_high,
                "ci_halfwidth_pct": boot["ci_halfwidth_pct"],
                "note": "DESCRIPTIVE_ONLY_NOT_A_GATE_DO_NOT_USE_FOR_PASS_FAIL"
            },
            # legacy top-level fields retained as descriptive-only mirror for traceability
            "ratio_hat": boot["ratio_hat"],
            "ratio_ci_low": boot["ci_low"],
            "ratio_ci_high": boot["ci_high"],
            "favorable_ratio": fr,
            "favorable_ratio_ci_low": fr_low,
            "favorable_ratio_ci_high": fr_high,
            "ci_halfwidth_pct": boot["ci_halfwidth_pct"],
            "ci_halfwidth_pct_descriptive_pooled_only": boot["ci_halfwidth_pct"],
            "cv_pct": cv,
            "cv_rtf_pct": cv_rtf,
            "cv_nrtf_pct": cv_nrtf,
            "cv_method": cv_method,
            "cv_by_schedule_side": cv_by_schedule_side,
            "cv_gate_pass": cv_gate_pass,
            "cv_fail_reasons": cv_fail_reasons,
            "estimand": "ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))",
            "ci_method": "percentile_paired_bootstrap_joint_pairs_log_ratio_median;exp_endpoints",
            "p_values_computed": False,
            "holm_adjusted_p_values_computed": False,
            "holm_decision": "NOT_APPLICABLE_REMOVED_BY_C_R3_7_AMEND_01_HOLM_C",
            "alpha_decision_threshold_used": False,
            "holm_procedure_used": False,
            "cv_rtf_block_medians": rtf_block_medians,
            "cv_nrtf_block_medians": nrtf_block_medians,
            "p_value_gate_used": False,
            "n_pairs_total": len(all_pair_ids)
        })

    # Holm family must be complete for directly comparable warm cell-metric comparisons present; reject duplicates and missing schedules already handled.
    # detect duplicate comparison ids
    comp_ids=[r["comparison_id"] for r in comparison_rows]
    _req(len(comp_ids)==len(set(comp_ids)), "duplicate family membership detected")
    # If there are primary warm groups but some were excluded due to missing schedule/invalidity, family is incomplete.
    expected_keys = sorted(groups.keys())
    actual_keys = sorted([(r["cell_id"], r["metric"]) for r in comparison_rows])
    family_complete = (expected_keys == actual_keys) and len(exclusions)==0 or len([e for e in exclusions if e.get('reason') not in ('SECONDARY_CONTEXT_ONLY_EXCLUDED',) and not str(e.get('reason','')).startswith('COLD_')])==0
    # For safety: incomplete if any non-descriptive/non-secondary exclusion exists
    blocking_exclusions=[e for e in exclusions if e.get("reason")!="SECONDARY_CONTEXT_ONLY_EXCLUDED" and not (isinstance(e.get('metric'),str) and e.get('metric') in COLD_DESCRIPTIVE_METRICS and str(e.get('reason','')).startswith('COLD_'))]
    if blocking_exclusions:
        family_complete = False

    # C-R2.2 A10 winner predicate (frozen): PASS + paired-ratio CI excludes 1.0 in favorable direction
    # (expressed via favorable_ratio) + MME (point and CI lower >= 1.10) + same-sign CI-excludes-1.0 in both schedules
    # + all mandatory gates pass + warm winner-eligible metric only. No sign-test/other p-value gate is frozen by A10.
    # C-R2.2 COND-07-04 freezes Holm family/list/alpha/adjusted-p sequence in the plan lock/STATISTICAL_SUMMARY for
    # multiplicity reporting; it is not an A10 winner gate. C-R3.3 records family membership as a reporting obligation
    # and leaves inferential adjusted-p computation BLOCKED_PENDING_PROTOCOL_DEFINED_P_VALUE_SOURCE.
    for r in comparison_rows:
        # C-R3.9 HOLM-C cleanup (F-C38-IR-002): no holm_alpha/holm_family active metadata emitted.
        r["holm_adjusted_p_values_status"]="REMOVED_BY_C_R3_7_AMEND_01_HOLM_C"
        r["holm_adjusted_p_values"]=None
        r["p_values_computed"]=False
        r["holm_adjusted_p_values_computed"]=False
        r["alpha_decision_threshold_used"]=False
        r["holm_procedure_used"]=False
        r["winner_decision_uses_p_values"]=False

    mme_req=float(cfg["statistical_rules"]["mme_favorable_ratio_min"])
    for r in comparison_rows:
        r["cv_ok"] = bool(r.get("cv_gate_pass"))
        # C-R3.9 (F-C38-IR-001): A7 halfwidth pass requires BOTH schedules independently.
        a7_halfwidth_gate_pass = bool(r.get("a7_halfwidth_gate_pass"))
        per_metric_pass=(a7_halfwidth_gate_pass and r["cv_ok"])
        # A10.3/A6.2: EACH schedule must independently meet MME (point and CI lower >= 1.10) and CI excludes 1.0 in favorable direction.
        per_schedule_ci_ok = bool(r.get("per_schedule_ci_ok"))
        per_schedule_mme_ok = bool(r.get("per_schedule_mme_ok_all"))
        mme_ok = per_schedule_mme_ok
        ci_excludes_1 = per_schedule_ci_ok
        same_dir=r["same_favorable_direction_both_schedules"] and r["both_schedules_favorable"]
        gate_ok = gates_eval["all_pass"]
        r["per_metric_pass"]=per_metric_pass
        r["mme_ok"]=mme_ok
        r["ci_excludes_1"]=ci_excludes_1
        r["gates_pass"]=gate_ok
        r["p_value_gate_used"]=False
        # pooled CI must not compensate: winner_candidate uses per-schedule CI/MME/halfwidth only
        r["winner_candidate"]= bool(per_metric_pass and mme_ok and ci_excludes_1 and same_dir and gate_ok and family_complete)
        r["decision"]= "CANDIDATE" if r["winner_candidate"] else "NOT_DECLARED"
        r["decision_reasons"]=[]
        if not a7_halfwidth_gate_pass: r["decision_reasons"].append("A7_CI_HALF_WIDTH_PER_SCHEDULE_FAIL")
        if not r["cv_ok"]: r["decision_reasons"].append("CV_A_GATE_FAIL")
        if not per_metric_pass and not r["decision_reasons"]:
            r["decision_reasons"].append("PER_METRIC_PASS_FAIL")
        elif not per_metric_pass and "PER_METRIC_PASS_FAIL" not in r["decision_reasons"]:
            r["decision_reasons"].append("PER_METRIC_PASS_FAIL")
        if not per_schedule_mme_ok: r["decision_reasons"].append("MME_OR_CI_BOUND_FAIL_PER_SCHEDULE"); r["decision_reasons"].append("MME_OR_CI_BOUND_FAIL")
        if not per_schedule_ci_ok: r["decision_reasons"].append("CI_DOES_NOT_EXCLUDE_1_PER_SCHEDULE"); r["decision_reasons"].append("CI_DOES_NOT_EXCLUDE_1")
        if not same_dir: r["decision_reasons"].append("SCHEDULE_DIRECTION_FAIL")
        if not gate_ok: r["decision_reasons"].append("GATE_FAIL")
        if not family_complete: r["decision_reasons"].append("FAMILY_INCOMPLETE")

    overall_winner_candidate = bool(comparison_rows) and all(r["winner_candidate"] for r in comparison_rows) and family_complete and gates_eval["all_pass"]
    # Do not declare accepted overall winner; this is only decision record.
    overall_decision = "ALL_WARM_COMPARISONS_CANDIDATE_PENDING_INDEPENDENT_REVIEW" if overall_winner_candidate else "NOT_DECLARED"

    return {
        "schema":"phase10.workstream_c.run_002.analysis.v2_c_r3_9",
        "amendment_id":"C-R3.7-AMEND-01","protocol_owner_approval_status":"APPROVED_BY_PROTOCOL_OWNER",
        "estimand":"ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))",
        "a7_method":"percentile_paired_bootstrap_joint_pairs_log_ratio_median;exp_endpoints",
        "a7_halfwidth_gate_rule":"PER_SCHEDULE_INDEPENDENT_A_AND_B_BOTH_REQUIRED_NO_POOLED_GATE",
        "cv_rule":"cv_a_per_tokenizer_side_per_schedule_block_level_median_ddof1_all_four_required",
        "ambiguity_status":{"AMB-001":"RESOLVED_BY_PROTOCOL_OWNER_HOLM_C_NO_PVALUES_NO_HOLM_NO_ALPHA_GATE","AMB-002":"RESOLVED_BY_PROTOCOL_OWNER_CV_A_PER_SIDE_PER_SCHEDULE_DDOF1_ALL_FOUR_REQUIRED"},
        "run_id": input_data.get("run_id"),
        "execution_performed": False,
        "execution_authorized": False,
        "pilot_authorized": False,
        "run_002_authorization": "NONE",
        "gates": gates_eval,
        "family": {
            "name":"all_directly_comparable_warm_cell_metric_comparisons",
            "complete": family_complete,
            "expected_members":[{"cell_id":k[0],"metric":k[1]} for k in expected_keys],
            "actual_members":[{"cell_id":k[0],"metric":k[1]} for k in actual_keys],
            "blocking_exclusions": blocking_exclusions,
        },
        "comparisons": comparison_rows,
        "descriptive_or_excluded": metric_results + exclusions,
        "overall_decision": overall_decision,
        "overall_winner_candidate": overall_winner_candidate,
        "overall_winner_declared": False,
        "limitations":[
            "No execution performed.",
            "Drift inferential p-value method is PENDING_VALIDATED_METHOD_REQUIRED and not execution-usable; deterministic fitted percent-change rule only is implemented.",
            "Pending prelaunch numeric fields prevent execution.",
            "Pilot authorization NOT_GRANTED; RUN_002_AUTHORIZATION = NONE."
        ]
    }
