"""End-to-end C-R2.2 analysis orchestration for run_002 (C-R3.2).

Deterministic, synthetic-testable. No execution. No hidden defaults.
"""
from __future__ import annotations
from typing import Any, Dict, List, Sequence, Tuple
import math

from .run002_config import validate_config, unresolved_fields
from .run002_stats import (
    WINNER_FAMILY, COLD_DESCRIPTIVE_METRICS, THROUGHPUT_METRICS,
    median, ratio_hat_from_pairs, favorable_ratio, paired_bootstrap_ratio_ci,
    cv_pct, holm_adjust, sign_test_p_value_two_sided,
)
from .run002_drift import evaluate_probe_drift, classify_breach_sequence, sustained_above_threshold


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
    for k in ["block_id", "pair_id", "observations"]:
        _req(k in block, f"block missing {k}")
    obs = block["observations"]
    _req(isinstance(obs, list) and len(obs) > 0, f"block {block.get('block_id')} observations must be non-empty list")
    for i, v in enumerate(obs):
        _finite(v, f"observation[{i}]")
    if warm:
        _req("warmup_discarded" in block, "warm block missing warmup_discarded")
        wd = block["warmup_discarded"]
        _req(isinstance(wd, int) and wd >= 0, "warmup_discarded must be non-negative int")
        _req("wall_time_cap_reached" in block, "warm block missing wall_time_cap_reached")
        _req(isinstance(block["wall_time_cap_reached"], bool), "wall_time_cap_reached must be bool")
        # timer tick/probe metadata optional but if present validated
        if "timer_ticks" in block:
            ticks = block["timer_ticks"]
            _req(isinstance(ticks, list) and len(ticks) == len(obs), "timer_ticks must align with observations")
            for t in ticks:
                _req(isinstance(t, dict), "timer tick must be object")
                for k in ["scheduled_t_s", "actual_t_s", "missing"]:
                    _req(k in t, f"timer tick missing {k}")
                _finite(t["scheduled_t_s"], "scheduled_t_s")
                _finite(t["actual_t_s"], "actual_t_s")
                _req(isinstance(t["missing"], bool), "missing must be bool")


def _block_median(block: Dict[str, Any]) -> float:
    return median([float(v) for v in block["observations"]])


def _collect_pairs(rtf_blocks: Sequence[Dict[str, Any]], nrtf_blocks: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[float], List[float]]:
    rtf = {}
    nrtf = {}
    for b in rtf_blocks:
        _req(b["pair_id"] not in rtf, f"duplicate rtf pair_id {b['pair_id']}")
        rtf[b["pair_id"]] = _block_median(b)
    for b in nrtf_blocks:
        _req(b["pair_id"] not in nrtf, f"duplicate nrtf pair_id {b['pair_id']}")
        nrtf[b["pair_id"]] = _block_median(b)
    pair_ids = sorted(set(rtf) & set(nrtf))
    _req(len(pair_ids) >= 2, "need >=2 matched pairs")
    _req(set(rtf.keys()) == set(nrtf.keys()), "rtf/nrtf pair_id sets must match exactly")
    return pair_ids, [rtf[p] for p in pair_ids], [nrtf[p] for p in pair_ids]


def _compute_schedule_signs(metric: str, rtf_vals: Sequence[float], nrtf_vals: Sequence[float]) -> Dict[str, Any]:
    # Compute sign from observed paired differences in favorable direction.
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
    p = sign_test_p_value_two_sided(diffs)
    return {"sign": sign, "n_pairs": len(diffs), "n_favorable": pos, "n_unfavorable": neg, "n_ties": len(diffs)-pos-neg, "p_value_exact_sign_test_two_sided": p, "p_value_method": "exact_sign_test_binomial"}


def _validate_gates(gates: Dict[str, Any]) -> Dict[str, Any]:
    required = ["pre_launch", "post_run", "pre_analysis", "post_analysis"]
    _req(isinstance(gates, dict), "gates must be object")
    missing = [g for g in required if g not in gates]
    _req(not missing, f"missing gates: {missing}")
    outcomes = {}
    all_pass = True
    for g in required:
        rec = gates[g]
        _req(isinstance(rec, dict), f"gate {g} must be object")
        _req("pass" in rec, f"gate {g} missing pass")
        _req(isinstance(rec["pass"], bool), f"gate {g} pass must be bool")
        outcomes[g] = {"pass": rec["pass"], "details": rec.get("details")}
        if not rec["pass"]:
            all_pass = False
    return {"all_pass": all_pass, "gate_outcomes": outcomes, "missing": []}


def _validate_warm_cell_meta(cell: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    issues = []
    for k in ["cell_id", "cell_class", "metric", "variant", "rtf_blocks", "nrtf_blocks"]:
        if k not in cell:
            issues.append(f"missing:{k}")
    if issues:
        return issues
    cls = cell["cell_class"]
    metric = cell["metric"]
    variant = cell["variant"]
    if cls not in ("micro", "meso", "large"):
        issues.append("invalid_cell_class")
    if metric not in WINNER_FAMILY and metric not in COLD_DESCRIPTIVE_METRICS:
        issues.append("metric_not_allowed")
    primary = cfg["primary_mode_by_cell_class"].get(cls)
    if variant not in ("STEADY_STATE_WARM", "FRESH_PROCESS_WARM"):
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
            try:
                _validate_block(b, warm=True)
            except Exception as e:
                issues.append(f"{side}_invalid_block:{b.get('block_id')}:{e}")
                continue
            if b["warmup_discarded"] < min_warmup:
                issues.append(f"warmup_discarded_below_min:{b.get('block_id')}")
            if b.get("wall_time_cap_reached") is True and len(b.get("observations", [])) < int(cell.get("min_units_per_block", 1)):
                issues.append(f"wall_time_cap_before_floor:{b.get('block_id')}")
    # r_max/probe count boundary when steady state
    if variant == "STEADY_STATE_WARM" and isinstance(cell.get("steady_state_probes"), dict):
        p = cell["steady_state_probes"]
        try:
            idx = p.get("probe_indices", [])
            vals = p.get("probe_values", [])
            if len(idx) != len(vals):
                issues.append("probe_length_mismatch")
            if len(idx) < 2:
                issues.append("probe_count_below_2")
            r_max = p.get("r_max")
            if not isinstance(r_max, int) or r_max < 1:
                issues.append("r_max_invalid")
            if isinstance(r_max, int) and len(idx) > r_max:
                issues.append("probe_count_exceeds_r_max")
            pin = p.get("probe_interval_n")
            if not isinstance(pin, int) or pin < 1:
                issues.append("probe_interval_n_invalid")
        except Exception:
            issues.append("probe_validation_error")
    return issues


def analyze_run(input_data: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    validate_config(cfg, allow_pending_prelaunch=True, for_execution=False)
    _req(isinstance(input_data, dict), "input_data must be object")
    _req(input_data.get("run_id") == "run_002", "input run_id must be run_002")
    for k in ["schedules", "gates"]:
        _req(k in input_data, f"missing input field: {k}")

    gates_eval = _validate_gates(input_data["gates"])

    schedules = input_data["schedules"]
    _req(isinstance(schedules, dict), "schedules must be object")
    _req(set(schedules.keys()) == {"SCHEDULE_A", "SCHEDULE_B"}, "both SCHEDULE_A and SCHEDULE_B required")
    for sid in ["SCHEDULE_A", "SCHEDULE_B"]:
        _req(isinstance(schedules[sid], dict), f"{sid} must be object")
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
            exclusions.append({"schedule": c.get("schedule"), "cell_id": c.get("cell_id"), "metric": c.get("metric"), "reason": "INVALID_CELL", "issues": issues})
            continue
        metric = c["metric"]
        if metric in COLD_DESCRIPTIVE_METRICS:
            # descriptive only
            try:
                pair_ids, rtf_vals, nrtf_vals = _collect_pairs(c["rtf_blocks"], c["nrtf_blocks"])
                boot = paired_bootstrap_ratio_ci(rtf_vals, nrtf_vals, resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
                fr = favorable_ratio(metric, boot["ratio_hat"])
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
                        exclusions.append({"schedule": sid, "cell_id": cell_id, "metric": metric, "reason": "STATE_DRIFT_FALLBACK_MISSING_FRESH_PROCESS_EVIDENCE"})
                        per_schedule_fail = True
                        continue
                    analysis_blocks_rtf = fp.get("rtf_blocks")
                    analysis_blocks_nrtf = fp.get("nrtf_blocks")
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
            fr = favorable_ratio(metric, boot["ratio_hat"])
            if metric in THROUGHPUT_METRICS:
                fr_low, fr_high = boot["ci_low"], boot["ci_high"]
            else:
                fr_low, fr_high = 1.0/boot["ci_high"], 1.0/boot["ci_low"]
            sign_info = _compute_schedule_signs(metric, rtf_vals, nrtf_vals)
            sched_results[sid] = {
                "pair_ids": pair_ids, "rtf_medians": rtf_vals, "nrtf_medians": nrtf_vals,
                "ratio_hat": boot["ratio_hat"], "ratio_ci_low": boot["ci_low"], "ratio_ci_high": boot["ci_high"],
                "favorable_ratio": fr, "favorable_ratio_ci_low": fr_low, "favorable_ratio_ci_high": fr_high,
                "ci_halfwidth_pct": boot["ci_halfwidth_pct"], "sign_info": sign_info,
                "primary_used": primary_used, "invalidated": invalidated, "drift_info": drift_info
            }
            sched_signs.append(sign_info["sign"])
            sched_favorable.append(sign_info["sign"] > 0)
        if per_schedule_fail or set(sched_results.keys()) != {"SCHEDULE_A", "SCHEDULE_B"}:
            continue

        # aggregate per comparison (cell_id, metric) across schedules using combined paired evidence? C-R2.2 requires same favorable direction both schedules and Holm over family.
        # We evaluate each schedule and require both favorable; combined representative statistics use concatenated per-schedule block medians? No, keep paired by schedule and compute per-comparison using pooled matched pairs across schedules ONLY if same cell pairing - but not stated.
        # Conservative/deterministic: require both schedules pass and compute comparison p-value from combined within-schedule favorable diffs sign test over all matched pairs; ratio/CI from joint bootstrap over all matched pairs preserving schedule pairing by concatenation of pair-level medians with schedule-tagged pair ids.
        all_rtf=[]; all_nrtf=[]; all_diffs=[]; all_pair_ids=[]
        for sid in ["SCHEDULE_A","SCHEDULE_B"]:
            sr=sched_results[sid]
            for pid,r,n in zip(sr["pair_ids"], sr["rtf_medians"], sr["nrtf_medians"]):
                all_pair_ids.append(f"{sid}:{pid}")
                all_rtf.append(r); all_nrtf.append(n)
                all_diffs.append((r-n) if metric in THROUGHPUT_METRICS else (n-r))
        boot = paired_bootstrap_ratio_ci(all_rtf, all_nrtf, resamples=int(cfg["statistical_rules"]["bootstrap_resamples"]), seed=int(cfg["statistical_rules"]["bootstrap_seed"]), ci_level=float(cfg["statistical_rules"]["ci_level"]))
        fr = favorable_ratio(metric, boot["ratio_hat"])
        if metric in THROUGHPUT_METRICS:
            fr_low, fr_high = boot["ci_low"], boot["ci_high"]
        else:
            fr_low, fr_high = 1.0/boot["ci_high"], 1.0/boot["ci_low"]
        p_raw = sign_test_p_value_two_sided(all_diffs)
        cv = cv_pct([fr]) if len(all_pair_ids) < 2 else cv_pct([ (r/n if metric in THROUGHPUT_METRICS else n/r) for r,n in zip(all_rtf,all_nrtf) ])

        comparison_rows.append({
            "comparison_id": f"{cell_id}::{metric}",
            "cell_id": cell_id,
            "metric": metric,
            "schedules": sched_results,
            "same_favorable_direction_both_schedules": (sched_signs[0] == sched_signs[1] and sched_signs[0] in (1,-1)),
            "both_schedules_favorable": all(sched_favorable),
            "schedule_signs": {k:v["sign_info"]["sign"] for k,v in sched_results.items()},
            "ratio_hat": boot["ratio_hat"],
            "ratio_ci_low": boot["ci_low"],
            "ratio_ci_high": boot["ci_high"],
            "favorable_ratio": fr,
            "favorable_ratio_ci_low": fr_low,
            "favorable_ratio_ci_high": fr_high,
            "ci_halfwidth_pct": boot["ci_halfwidth_pct"],
            "cv_pct": cv,
            "p_value_raw": p_raw,
            "p_value_method": "exact_sign_test_binomial_on_paired_favorable_differences",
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

    pvals=[r["p_value_raw"] for r in comparison_rows]
    adj=holm_adjust(pvals) if pvals else []
    for r,a in zip(comparison_rows, adj):
        r["p_value_holm_adjusted"]=a
        r["holm_family"]="all_directly_comparable_warm_cell_metric_comparisons"
        r["holm_alpha"]=float(cfg["statistical_rules"]["holm_alpha"])

    # per-comparison decision
    mme=min(fr_req:=float(cfg["statistical_rules"]["mme_favorable_ratio_min"]), 999) # noop
    mme_req=float(cfg["statistical_rules"]["mme_favorable_ratio_min"])
    alpha=float(cfg["statistical_rules"]["holm_alpha"])
    for r in comparison_rows:
        per_metric_pass=(r["ci_halfwidth_pct"] <= float(cfg["statistical_rules"]["per_metric_pass_ci_halfwidth_pct_max"]) and r["cv_pct"] <= float(cfg["statistical_rules"]["per_metric_pass_cv_pct_max"]))
        mme_ok=(r["favorable_ratio"] >= mme_req and r["favorable_ratio_ci_low"] >= mme_req)
        ci_excludes_1 = r["favorable_ratio_ci_low"] > 1.0
        same_dir=r["same_favorable_direction_both_schedules"] and r["both_schedules_favorable"]
        holm_ok = r["p_value_holm_adjusted"] < alpha
        gate_ok = gates_eval["all_pass"]
        r["per_metric_pass"]=per_metric_pass
        r["mme_ok"]=mme_ok
        r["ci_excludes_1"]=ci_excludes_1
        r["holm_ok"]=holm_ok
        r["gates_pass"]=gate_ok
        r["winner_candidate"]= bool(per_metric_pass and mme_ok and ci_excludes_1 and same_dir and holm_ok and gate_ok and family_complete)
        r["decision"]= "CANDIDATE" if r["winner_candidate"] else "NOT_DECLARED"
        r["decision_reasons"]=[]
        if not per_metric_pass: r["decision_reasons"].append("PER_METRIC_PASS_FAIL")
        if not mme_ok: r["decision_reasons"].append("MME_OR_CI_BOUND_FAIL")
        if not ci_excludes_1: r["decision_reasons"].append("CI_DOES_NOT_EXCLUDE_1")
        if not same_dir: r["decision_reasons"].append("SCHEDULE_DIRECTION_FAIL")
        if not holm_ok: r["decision_reasons"].append("HOLM_FAIL")
        if not gate_ok: r["decision_reasons"].append("GATE_FAIL")
        if not family_complete: r["decision_reasons"].append("FAMILY_INCOMPLETE")

    overall_winner_candidate = bool(comparison_rows) and all(r["winner_candidate"] for r in comparison_rows) and family_complete and gates_eval["all_pass"]
    # Do not declare accepted overall winner; this is only decision record.
    overall_decision = "ALL_WARM_COMPARISONS_CANDIDATE_PENDING_INDEPENDENT_REVIEW" if overall_winner_candidate else "NOT_DECLARED"

    return {
        "schema":"phase10.workstream_c.run_002.analysis.v1",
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
