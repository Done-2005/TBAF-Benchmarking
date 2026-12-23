import copy, json, pytest
from run_002_impl.run002_analysis import analyze_run, AnalysisError
from run_002_impl.run002_config import validate_config, ConfigError
from run_002_impl.run002_runner import main
from run_002_impl.run002_report import build_report
from run_002_impl.run002_drift import classify_breach_sequence, evaluate_probe_drift, sustained_above_threshold
from run_002_impl.tests.helpers import cfg, make_input, good_blocks


def test_both_schedules_ci_pass_candidate_possible():
    # both schedules independently favorable with clear margin
    data = make_input(rtf_base=130, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["per_schedule_ci_excludes_1"] == {"SCHEDULE_A": True, "SCHEDULE_B": True}
    assert c["per_schedule_mme_ok"] == {"SCHEDULE_A": True, "SCHEDULE_B": True}
    assert c["per_schedule_ci_ok"] is True
    assert c["per_schedule_mme_ok_all"] is True
    assert c["same_favorable_direction_both_schedules"] is True
    assert c["winner_candidate"] is True


def test_schedule_a_pass_schedule_b_ci_includes_1_no_winner():
    data = make_input(rtf_base=130, nrtf_base=100)
    # make schedule B include 1.0 by mixing values around parity (point may be >1 but CI includes 1)
    # SCHEDULE_B RTF values become [100,100,100,100] vs NRTF [100,100,100,100] -> ratio 1.0
    b = data["schedules"]["SCHEDULE_B"]["cells"][0]
    rtf,nrtf = good_blocks(rtf_base=100, nrtf_base=100, n=4)
    b["rtf_blocks"] = rtf
    b["nrtf_blocks"] = nrtf
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["schedules"]["SCHEDULE_A"]["ci_excludes_1_favorable"] is True
    assert c["schedules"]["SCHEDULE_B"]["ci_excludes_1_favorable"] is False
    assert c["per_schedule_ci_ok"] is False
    assert c["winner_candidate"] is False
    assert "CI_DOES_NOT_EXCLUDE_1_PER_SCHEDULE" in c["decision_reasons"]


def test_schedule_b_pass_schedule_a_ci_includes_1_no_winner():
    data = make_input(rtf_base=130, nrtf_base=100)
    a = data["schedules"]["SCHEDULE_A"]["cells"][0]
    rtf,nrtf = good_blocks(rtf_base=100, nrtf_base=100, n=4)
    a["rtf_blocks"] = rtf
    a["nrtf_blocks"] = nrtf
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["schedules"]["SCHEDULE_B"]["ci_excludes_1_favorable"] is True
    assert c["schedules"]["SCHEDULE_A"]["ci_excludes_1_favorable"] is False
    assert c["winner_candidate"] is False


def test_both_favorable_point_but_one_ci_includes_1_no_winner():
    # both have favorable point estimate (>1) but schedule B has wide spread crossing 1.0
    data = make_input(rtf_base=130, nrtf_base=100)
    b = data["schedules"]["SCHEDULE_B"]["cells"][0]
    # custom spread: favorable point but CI crosses 1.0
    rtf = []
    nrtf = []
    vals = [150,90,140,80]
    for i,v in enumerate(vals):
        rtf.append({"block_id":f"rtf_{i}","pair_id":f"p{i}","observations":[v,v,v],"warmup_discarded":5,"wall_time_cap_reached":False})
        nrtf.append({"block_id":f"nrtf_{i}","pair_id":f"p{i}","observations":[100,100,100],"warmup_discarded":5,"wall_time_cap_reached":False})
    b["rtf_blocks"]=rtf; b["nrtf_blocks"]=nrtf
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    # point estimate should be favorable-ish but CI may include 1.0
    assert c["schedules"]["SCHEDULE_B"]["favorable_ratio"] > 1.0
    assert c["schedules"]["SCHEDULE_B"]["ci_excludes_1_favorable"] is False
    assert c["winner_candidate"] is False


def test_pooled_ci_would_pass_but_one_schedule_fails_no_winner():
    # Schedule A strongly favorable, Schedule B exactly parity -> pooled can look favorable, but schedule B CI fails.
    data = make_input(rtf_base=140, nrtf_base=100)
    b = data["schedules"]["SCHEDULE_B"]["cells"][0]
    rtf,nrtf = good_blocks(rtf_base=100, nrtf_base=100, n=4)
    b["rtf_blocks"] = rtf
    b["nrtf_blocks"] = nrtf
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["pooled_descriptive_only"]["note"].startswith("DESCRIPTIVE_ONLY_NOT_A_GATE")
    # pooled may be >1.0 but must not grant winner because schedule B fails
    assert c["schedules"]["SCHEDULE_B"]["ci_excludes_1_favorable"] is False
    assert c["per_schedule_ci_ok"] is False
    assert c["winner_candidate"] is False


def test_opposite_schedule_directions_no_winner():
    data = make_input(rtf_base=130, nrtf_base=100)
    b = data["schedules"]["SCHEDULE_B"]["cells"][0]
    rtf,nrtf = good_blocks(rtf_base=80, nrtf_base=120, n=4)
    b["rtf_blocks"]=rtf; b["nrtf_blocks"]=nrtf
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["same_favorable_direction_both_schedules"] is False
    assert c["winner_candidate"] is False
    assert "SCHEDULE_DIRECTION_FAIL" in c["decision_reasons"]


def test_missing_schedule_hard_failure():
    data = make_input(rtf_base=130, nrtf_base=100)
    del data["schedules"]["SCHEDULE_B"]
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_incomplete_malformed_schedule_hard_failure():
    data = make_input(rtf_base=130, nrtf_base=100)
    # malformed observation in schedule B
    data["schedules"]["SCHEDULE_B"]["cells"][0]["rtf_blocks"][0]["observations"][0] = "bad"
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_per_schedule_ci_boundary_exact_1_0_fails():
    # exact parity gives ratio 1.0 and CI lower not > 1.0 => must fail
    data = make_input(rtf_base=100, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["schedules"]["SCHEDULE_A"]["favorable_ratio"] == 1.0
    assert c["schedules"]["SCHEDULE_A"]["ci_excludes_1_favorable"] is False
    assert c["winner_candidate"] is False


def test_per_schedule_mme_boundary_below_1_10_fails():
    # favorable but below 1.10
    data = make_input(rtf_base=109, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["schedules"]["SCHEDULE_A"]["mme_ok"] is False
    assert c["per_schedule_mme_ok_all"] is False
    assert c["winner_candidate"] is False
    assert "MME_OR_CI_BOUND_FAIL_PER_SCHEDULE" in c["decision_reasons"]


def test_no_pvalue_gate_in_winner_decision():
    # C-R3.8 / C-R3.7-AMEND-01 HOLM-C (approved): no p-values/Holm/alpha gate. Status is REMOVED, not blocked-pending-source.
    data = make_input(rtf_base=130, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["p_value_gate_used"] is False
    assert c.get("p_values_computed") is False
    assert c.get("holm_adjusted_p_values_computed") is False
    assert "p_value_raw" not in c
    assert "p_value_holm_adjusted" not in c
    assert c["holm_adjusted_p_values_status"] == "REMOVED_BY_C_R3_7_AMEND_01_HOLM_C"
    assert c["holm_decision"] == "NOT_APPLICABLE_REMOVED_BY_C_R3_7_AMEND_01_HOLM_C"


def test_config_rejects_p_value_winner_gate_true():
    c = cfg()
    c["statistical_rules"]["p_value_winner_gate"] = True
    with pytest.raises(ConfigError):
        validate_config(c)


def test_no_hidden_holm_reactivation():
    # analysis must not call holm adjustment for winner decisions
    import inspect, run_002_impl.run002_analysis as a
    src = inspect.getsource(a.analyze_run)
    assert "holm_adjust(" not in src
    # no p-value decision fields
    assert "p_value_raw" not in src
    assert "p_value_holm_adjusted" not in src


def test_cv_uses_block_level_medians_not_pair_ratios():
    # C-R3.8 CV-A (approved): per-side per-schedule block-level median CV ddof=1; all four required. No pooling.
    data = make_input(rtf_base=120, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["cv_method"] == "cv_a_per_tokenizer_side_per_schedule_block_level_median_ddof1_all_four_required"
    assert "cv_by_schedule_side" in c
    for sid in ["SCHEDULE_A","SCHEDULE_B"]:
        for side in ["RTF","NRTF"]:
            assert c["cv_by_schedule_side"][sid][side]["ddof"] == 1
            assert c["cv_by_schedule_side"][sid][side]["pass"] is True
    assert c["cv_gate_pass"] is True


def test_cv_zero_mean_fail_closed():
    from run_002_impl.run002_stats import cv_pct
    # zero mean is fail-closed (undefined CV) in current helper
    with pytest.raises(Exception):
        cv_pct([0.0, 0.0, 0.0])
    with pytest.raises(Exception):
        cv_pct([-1.0, 1.0])


def test_unknown_config_field_rejected():
    c = cfg()
    c["unexpected_field"] = "x"
    with pytest.raises(ConfigError):
        validate_config(c)


def test_probe_spacing_inconsistent_hard_fails():
    data = make_input(rtf_base=130, nrtf_base=100)
    # make it steady state to trigger probe checks
    for sched in data["schedules"].values():
        for cell in sched["cells"]:
            cell["variant"] = "STEADY_STATE_WARM"
            cell["steady_state_probes"] = {
                "probe_indices": [1, 2, 4],  # inconsistent spacing
                "probe_values": [100.0, 101.0, 102.0],
                "probe_interval_n": 1,
            }
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_missing_timer_ticks_when_required_hard_fails():
    data = make_input(rtf_base=130, nrtf_base=100)
    data["schedules"]["SCHEDULE_A"]["cells"][0]["timer_ticks_required"] = True
    # blocks don't have timer_ticks
    with pytest.raises(Exception):
        analyze_run(data, cfg())


def test_missing_drift_fallback_hard_fails():
    data = make_input(rtf_base=130, nrtf_base=100)
    # force drift in schedule A by making probes drift
    a = data["schedules"]["SCHEDULE_A"]["cells"][0]
    a["variant"] = "STEADY_STATE_WARM"
    a["steady_state_probes"] = {"probe_indices":[1,2,3,4,5], "probe_values":[100,120,140,160,180], "probe_interval_n":1}
    # no fresh_process_fallback
    a.pop("fresh_process_fallback", None)
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_runner_execute_refused(tmp_path):
    # --execute must be refused (default-deny)
    import subprocess, sys, os
    from pathlib import Path
    cfg_path = tmp_path/"cfg.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    impl = Path(__file__).resolve().parents[1]  # run_002_impl
    r = subprocess.run([sys.executable, 'run002_runner.py', '--config', str(cfg_path), '--execute'], cwd=str(impl), capture_output=True, text=True)
    assert r.returncode == 3
    assert 'EXECUTION_REFUSED' in (r.stdout + r.stderr)


def test_dry_run_validate_required_for_input(tmp_path):
    # --input without --dry-run-validate should be refused
    inp = tmp_path/"in.json"
    inp.write_text(json.dumps(make_input()), encoding="utf-8")
    cfg_path = tmp_path/"cfg.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    import subprocess, sys
    from pathlib import Path
    impl = Path(__file__).resolve().parents[1]  # run_002_impl
    r = subprocess.run([sys.executable, 'run002_runner.py', '--config', str(cfg_path), '--input', str(inp)], cwd=str(impl), capture_output=True, text=True)
    assert r.returncode == 3
    assert 'dry-run-validate' in (r.stdout + r.stderr).lower()


def test_dry_run_validate_accepts_synthetic_input(tmp_path):
    # build minimal config file
    cfg_path = tmp_path/"cfg.json"
    cfg_path.write_text(json.dumps(cfg()), encoding="utf-8")
    in_path = tmp_path/"in.json"
    in_path.write_text(json.dumps(make_input()), encoding="utf-8")
    import subprocess, sys
    from pathlib import Path
    impl = Path(__file__).resolve().parents[1]  # run_002_impl (C-R3.8 remediation copy)
    r = subprocess.run([sys.executable, 'run002_runner.py', '--dry-run-validate', '--config', str(cfg_path), '--input', str(in_path)], cwd=str(impl), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    assert out['status'] == 'SYNTHETIC_ANALYSIS_VALIDATED_ONLY'
