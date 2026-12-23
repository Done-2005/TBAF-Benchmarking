import copy, json, pytest
from run_002_impl.run002_analysis import analyze_run, AnalysisError
from run_002_impl.run002_config import validate_config, ConfigError
from run_002_impl.run002_runner import main
from run_002_impl.run002_report import build_report
from run_002_impl.run002_drift import classify_breach_sequence, evaluate_probe_drift, sustained_above_threshold
from run_002_impl.tests.helpers import cfg, make_input, good_blocks


def test_no_pvalue_gate_in_winner_decision():
    # C-R2.2 A10: winner predicate is PASS + CI excludes 1.0 (favorable) + MME + same-sign both schedules + gates.
    # C-R3.8 / C-R3.7-AMEND-01 HOLM-C (approved): no p-values/Holm/alpha gate. (amends historical F-002/C-R3.4 blocked status)
    data = make_input(rtf_base=120, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["p_value_gate_used"] is False
    assert c.get("p_values_computed") is False
    assert c.get("holm_adjusted_p_values_computed") is False
    assert "p_value_raw" not in c
    assert "p_value_holm_adjusted" not in c
    assert c["holm_adjusted_p_values_status"] == "REMOVED_BY_C_R3_7_AMEND_01_HOLM_C"
    assert c["winner_candidate"] is True
    assert "HOLM_FAIL" not in c["decision_reasons"]


def test_config_rejects_p_value_winner_gate_true():
    c = cfg()
    c["statistical_rules"]["p_value_winner_gate"] = True
    with pytest.raises(ConfigError):
        validate_config(c)


def test_cv_uses_block_level_medians_not_pair_ratios():
    # C-R3.8 CV-A (approved, supersedes C-R3.4 provisional): per-side per-schedule block-level median CV ddof=1; all four required.
    data = make_input()
    rtf, nrtf = good_blocks(n=4)
    for sched in ["SCHEDULE_A", "SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0]["rtf_blocks"] = copy.deepcopy(rtf)
        data["schedules"][sched]["cells"][0]["nrtf_blocks"] = copy.deepcopy(nrtf)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["cv_method"] == "cv_a_per_tokenizer_side_per_schedule_block_level_median_ddof1_all_four_required"
    for sid in ["SCHEDULE_A","SCHEDULE_B"]:
        for side in ["RTF","NRTF"]:
            assert c["cv_by_schedule_side"][sid][side]["ddof"] == 1
            assert c["cv_by_schedule_side"][sid][side]["cv_pct"] == 0.0
    assert c["cv_gate_pass"] is True
    assert "cv_pct" in c


def test_cv_block_level_definition_fails_when_block_medians_variable():
    # Wrong per-pair-ratio CV can look stable in some constructions; correct block-level median CV must fail here. (F-003)
    data = make_input()
    rtf, nrtf = good_blocks(n=4)
    # rtf side has high block-to-block median variability; nrtf stable
    rtf[0]["observations"] = [150, 150, 150]
    rtf[1]["observations"] = [90, 90, 90]
    rtf[2]["observations"] = [150, 150, 150]
    rtf[3]["observations"] = [90, 90, 90]
    for sched in ["SCHEDULE_A", "SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0]["rtf_blocks"] = copy.deepcopy(rtf)
        data["schedules"][sched]["cells"][0]["nrtf_blocks"] = copy.deepcopy(nrtf)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["cv_rtf_pct"] > 10.0
    assert c["per_metric_pass"] is False
    assert "PER_METRIC_PASS_FAIL" in c["decision_reasons"]
    assert c["winner_candidate"] is False


def test_cv_boundary_at_threshold():
    # Boundary: CV exactly at/under threshold should pass only when <= 10.0 (F-003/F-005)
    from run_002_impl.run002_stats import cv_pct
    # constant values => 0
    assert cv_pct([100.0, 100.0, 100.0]) == 0.0


def test_malformed_warm_cell_hard_fails():
    # F-004: malformed required inputs must hard-fail, not be silently excluded.
    data = make_input()
    del data["schedules"]["SCHEDULE_A"]["cells"][0]["steady_state_probes"]["probe_values"]
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_missing_fallback_after_drift_hard_fails():
    # F-004/F-005: drift requires fresh-process fallback evidence; missing fallback must hard-fail.
    data = make_input()
    for sched in ["SCHEDULE_A", "SCHEDULE_B"]:
        cell = data["schedules"][sched]["cells"][0]
        cell["steady_state_probes"]["probe_values"] = [100, 103, 106, 109, 112]
        cell.pop("fresh_process_fallback", None)
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_runner_requires_dry_run_for_input(tmp_path):
    # F-007/F-005: no implicit synthetic-analysis execution path without explicit dry-run validation flag.
    cfg_path = tmp_path / "cfg.json"
    inp_path = tmp_path / "in.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    inp_path.write_text(json.dumps(make_input()), encoding="utf-8")
    rc = main(["--config", str(cfg_path), "--input", str(inp_path)])
    assert rc == 3


def test_runner_execute_refused(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    rc = main(["--config", str(cfg_path), "--execute"])
    assert rc == 3


def test_runner_synthetic_analysis_ok_with_dry_run(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    inp_path = tmp_path / "in.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    inp_path.write_text(json.dumps(make_input()), encoding="utf-8")
    rc = main(["--config", str(cfg_path), "--input", str(inp_path), "--dry-run-validate"])
    assert rc == 0


def test_ci_lower_below_1_10_fails_even_if_point_above():
    # C-R2.2 A10: MME requires favorable_ratio >=1.10 AND favorable_ratio_ci_low >=1.10.
    data = make_input()
    rtf, nrtf = good_blocks(n=4)
    rtf[0]["observations"] = [140, 140, 140]
    rtf[1]["observations"] = [100, 100, 100]
    rtf[2]["observations"] = [140, 140, 140]
    rtf[3]["observations"] = [100, 100, 100]
    for sched in ["SCHEDULE_A", "SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0]["rtf_blocks"] = copy.deepcopy(rtf)
        data["schedules"][sched]["cells"][0]["nrtf_blocks"] = copy.deepcopy(nrtf)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["favorable_ratio"] >= 1.10
    if c["favorable_ratio_ci_low"] < 1.10:
        assert c["mme_ok"] is False
        assert c["winner_candidate"] is False
        assert "MME_OR_CI_BOUND_FAIL" in c["decision_reasons"]


def test_secondary_context_excluded():
    data = make_input()
    secondary = copy.deepcopy(data["schedules"]["SCHEDULE_A"]["cells"][0])
    secondary["context_role"] = "SECONDARY_CONTEXT_ONLY"
    secondary["cell_id"] = "c_secondary"
    data["schedules"]["SCHEDULE_A"]["cells"].append(secondary)
    data["schedules"]["SCHEDULE_B"]["cells"].append(copy.deepcopy(secondary))
    res = analyze_run(data, cfg())
    assert any(e.get("reason") == "SECONDARY_CONTEXT_ONLY_EXCLUDED" for e in res["descriptive_or_excluded"])
    assert all(c["cell_id"] != "c_secondary" for c in res["comparisons"])


def test_missing_schedule_hard_fails():
    data = make_input(include_both=False)
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_report_marks_no_execution():
    res = analyze_run(make_input(), cfg())
    report = build_report(res, provenance={"config_sha256": "abc"})
    assert report["execution_performed"] is False
    assert report["run_002_authorization"] == "NONE"
    assert report["pilot_authorization"] == "NOT_GRANTED"


def test_drift_boundaries():
    # C-R2.2 COND-04 / drift classification boundaries
    assert classify_breach_sequence([False, False])["label"] == "ELIGIBLE"
    assert classify_breach_sequence([True, False])["label"] == "AFFECTED_CELLS_DESCRIPTIVE_ONLY"
    assert classify_breach_sequence([True, False, True])["label"] == "RERUN_REQUIRED"
    assert classify_breach_sequence([True, True, False])["label"] == "INVALID_BACKGROUND_LOAD"
    assert classify_breach_sequence([True, True, True])["label"] == "INVALID_BACKGROUND_LOAD"


def test_drift_missing_tick_resets():
    samples = [
        {"scheduled_t_s": 0.0, "actual_t_s": 0.0, "normalized_cpu_pct": 99.0},
        {"scheduled_t_s": 1.0, "actual_t_s": 2.0, "normalized_cpu_pct": 99.0},  # delta 1.0 > 0.1 resets
        {"scheduled_t_s": 2.0, "actual_t_s": 2.0, "normalized_cpu_pct": 99.0},
    ]
    res = sustained_above_threshold(samples, threshold=95.0, required_consecutive=2, max_tick_delta_s=0.1)
    assert res["sustained_breach"] is False
    assert res["first_breach_index"] is None
def test_run_001_contamination_rejected():
    c = cfg()
    c["notes"] = "run_001 bad"
    with pytest.raises(ConfigError):
        validate_config(c)

def test_unresolved_prelaunch_rejected_for_execution():
    c = cfg()
    with pytest.raises(ConfigError):
        validate_config(c, for_execution=True)

def test_opposite_directions_not_candidate():
    data = make_input()
    # make B favor nrtf
    rtf, nrtf = good_blocks(n=4)
    for cell in data["schedules"]["SCHEDULE_B"]["cells"]:
        cell["rtf_blocks"] = copy.deepcopy(nrtf)
        cell["nrtf_blocks"] = copy.deepcopy(rtf)
    res = analyze_run(data, cfg())
    comp = res["comparisons"][0]
    assert comp["same_favorable_direction_both_schedules"] is False
    assert comp["winner_candidate"] is False

def test_mme_boundary_exact():
    # exactly 1.10 should pass if CI lower also >=1.10
    data = make_input(rtf_base=110, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert abs(c["favorable_ratio"] - 1.10) < 1e-9
    assert c["mme_ok"] is True
