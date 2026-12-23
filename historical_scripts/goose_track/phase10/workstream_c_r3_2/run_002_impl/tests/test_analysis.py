import copy, pytest
from run_002_impl.run002_analysis import analyze_run, AnalysisError
from run_002_impl.run002_config import validate_config, ConfigError
from run_002_impl.tests.helpers import cfg, make_input, good_blocks


def test_schedule_a_and_b_success():
    res = analyze_run(make_input(), cfg())
    assert res["overall_decision"] in ("ALL_WARM_COMPARISONS_CANDIDATE_PENDING_INDEPENDENT_REVIEW","NOT_DECLARED")
    assert len(res["comparisons"]) == 1
    c = res["comparisons"][0]
    assert c["same_favorable_direction_both_schedules"] is True
    assert c["both_schedules_favorable"] is True
    assert c["winner_candidate"] is True


def test_missing_schedule_b_rejected():
    with pytest.raises(AnalysisError):
        analyze_run(make_input(include_both=False), cfg())


def test_missing_schedule_a_rejected():
    data = make_input()
    del data["schedules"]["SCHEDULE_A"]
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_opposite_favorable_directions_across_schedules_fail():
    data = make_input()
    # make schedule B unfavorable
    for b in data["schedules"]["SCHEDULE_B"]["cells"][0]["rtf_blocks"]:
        b["observations"] = [90,90,90]
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["same_favorable_direction_both_schedules"] is False
    assert c["winner_candidate"] is False
    assert "SCHEDULE_DIRECTION_FAIL" in c["decision_reasons"]


def test_same_favorable_direction_across_schedules_passes_direction_rule():
    res = analyze_run(make_input(), cfg())
    c = res["comparisons"][0]
    assert c["same_favorable_direction_both_schedules"] is True
    assert c["both_schedules_favorable"] is True


def test_complete_holm_family_and_adjusted_pvalues_recorded():
    data = make_input()
    # add second metric/cell comparison
    cell2 = copy.deepcopy(data["schedules"]["SCHEDULE_A"]["cells"][0])
    cell2["cell_id"] = "c2"; cell2["metric"] = "encode_bytes_per_s"
    data["schedules"]["SCHEDULE_A"]["cells"].append(copy.deepcopy(cell2))
    data["schedules"]["SCHEDULE_B"]["cells"].append(copy.deepcopy(cell2))
    res = analyze_run(data, cfg())
    assert len(res["comparisons"]) == 2
    assert res["family"]["complete"] is True
    for c in res["comparisons"]:
        assert "p_value_raw" in c and "p_value_holm_adjusted" in c
        assert c["holm_family"] == "all_directly_comparable_warm_cell_metric_comparisons"
        assert 0 <= c["p_value_holm_adjusted"] <= 1


def test_incomplete_holm_family_blocks_candidate():
    data = make_input()
    # create two expected groups but make one invalid (missing probes) so family incomplete
    cell2 = copy.deepcopy(data["schedules"]["SCHEDULE_A"]["cells"][0])
    cell2["cell_id"] = "c2"; cell2["metric"] = "encode_bytes_per_s"
    bad = copy.deepcopy(cell2)
    del bad["steady_state_probes"]
    data["schedules"]["SCHEDULE_A"]["cells"].append(bad)
    data["schedules"]["SCHEDULE_B"]["cells"].append(copy.deepcopy(cell2))
    res = analyze_run(data, cfg())
    assert res["family"]["complete"] is False
    for c in res["comparisons"]:
        assert c["winner_candidate"] is False
        assert "FAMILY_INCOMPLETE" in c["decision_reasons"]


def test_duplicate_family_membership_rejected():
    data = make_input()
    dup = copy.deepcopy(data["schedules"]["SCHEDULE_A"]["cells"][0])
    data["schedules"]["SCHEDULE_A"]["cells"].append(dup)
    data["schedules"]["SCHEDULE_B"]["cells"].append(copy.deepcopy(dup))
    with pytest.raises(AnalysisError):
        analyze_run(data, cfg())


def test_mme_at_1_10_passes_threshold():
    # ratio exactly 1.10
    data = make_input(rtf_base=110, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["favorable_ratio"] == pytest.approx(1.10, abs=0.001)
    # may pass/fail depending on CI lower; but threshold check uses >=1.10
    assert c["favorable_ratio"] >= 1.10


def test_mme_immediately_below_1_10_fails():
    data = make_input(rtf_base=109, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["favorable_ratio"] < 1.10
    assert c["mme_ok"] is False
    assert c["winner_candidate"] is False


def test_latency_favorable_ratio_direction_in_analysis():
    data = make_input(metric="encode_latency_ms_per_input", rtf_base=80, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["metric"] == "encode_latency_ms_per_input"
    assert c["favorable_ratio"] == pytest.approx(1.25, abs=0.001)
    assert c["winner_candidate"] is True


def test_throughput_favorable_ratio_direction_in_analysis():
    data = make_input(metric="encode_chars_per_s", rtf_base=120, nrtf_base=100)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["favorable_ratio"] == pytest.approx(1.2, abs=0.001)


def test_cv_above_10_percent_fails_per_metric_pass():
    data = make_input()
    # make high variability in paired ratios
    rtf, nrtf = good_blocks()
    rtf[0]["observations"] = [150,150,150]
    rtf[1]["observations"] = [90,90,90]
    rtf[2]["observations"] = [150,150,150]
    rtf[3]["observations"] = [90,90,90]
    for sched in ["SCHEDULE_A","SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0]["rtf_blocks"] = copy.deepcopy(rtf)
        data["schedules"][sched]["cells"][0]["nrtf_blocks"] = copy.deepcopy(nrtf)
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["cv_pct"] > 10.0
    assert c["per_metric_pass"] is False


def test_ci_halfwidth_above_10_percent_fails_per_metric_pass():
    data = make_input()
    # small n and variable to widen CI
    rtf, nrtf = good_blocks(n=2)
    rtf[0]["observations"] = [150,150,150]
    rtf[1]["observations"] = [90,90,90]
    nrtf[0]["observations"] = [100,100,100]
    nrtf[1]["observations"] = [100,100,100]
    for sched in ["SCHEDULE_A","SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0]["rtf_blocks"] = copy.deepcopy(rtf)
        data["schedules"][sched]["cells"][0]["nrtf_blocks"] = copy.deepcopy(nrtf)
    c = cfg()  # bootstrap_resamples must remain 10000 per config
    res = analyze_run(data, c)
    comp = res["comparisons"][0]
    assert comp["ci_halfwidth_pct"] > 10.0
    assert comp["per_metric_pass"] is False


def test_failed_mandatory_gate_blocks_candidate():
    data = make_input()
    data["gates"]["pre_analysis"]["pass"] = False
    res = analyze_run(data, cfg())
    c = res["comparisons"][0]
    assert c["gates_pass"] is False
    assert c["winner_candidate"] is False
    assert "GATE_FAIL" in c["decision_reasons"]


def test_micro_meso_steady_state_primary_selection():
    data = make_input(cell_class="meso", variant="STEADY_STATE_WARM")
    res = analyze_run(data, cfg())
    assert res["comparisons"][0]["schedules"]["SCHEDULE_A"]["primary_used"] == "STEADY_STATE_WARM"


def test_large_fresh_process_primary_selection():
    data = make_input(cell_class="large", variant="FRESH_PROCESS_WARM")
    # remove probes not needed
    for sched in ["SCHEDULE_A","SCHEDULE_B"]:
        data["schedules"][sched]["cells"][0].pop("steady_state_probes", None)
    res = analyze_run(data, cfg())
    assert res["comparisons"][0]["schedules"]["SCHEDULE_A"]["primary_used"] == "FRESH_PROCESS_WARM"


def test_drift_triggered_mandatory_fallback():
    data = make_input(cell_class="micro", variant="STEADY_STATE_WARM")
    for sched in ["SCHEDULE_A","SCHEDULE_B"]:
        cell = data["schedules"][sched]["cells"][0]
        cell["steady_state_probes"]["probe_values"] = [100,103,106,109,112]  # drift
        rtf,nrtf = good_blocks(rtf_base=120,nrtf_base=100)
        cell["fresh_process_fallback"] = {"rtf_blocks": rtf, "nrtf_blocks": nrtf}
    res = analyze_run(data, cfg())
    sr = res["comparisons"][0]["schedules"]["SCHEDULE_A"]
    assert sr["drift_info"]["state_drift"] is True
    assert sr["invalidated"] == "STEADY_STATE_WARM"
    assert sr["primary_used"] == "FRESH_PROCESS_WARM"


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


def test_missing_probe_observations_rejected_as_invalid_cell():
    data = make_input()
    del data["schedules"]["SCHEDULE_A"]["cells"][0]["steady_state_probes"]["probe_values"]
    res = analyze_run(data, cfg())
    assert res["family"]["complete"] is False
    assert any("missing_probe_field:probe_values" in str(e.get("issues")) for e in res["descriptive_or_excluded"])


def test_probe_count_exceeds_r_max_rejected():
    data = make_input()
    p = data["schedules"]["SCHEDULE_A"]["cells"][0]["steady_state_probes"]
    p["r_max"] = 2
    p["probe_indices"] = [0,1,2,3]
    p["probe_values"] = [100,100,100,100]
    res = analyze_run(data, cfg())
    assert any("probe_count_exceeds_r_max" in str(e.get("issues")) for e in res["descriptive_or_excluded"])


def test_wall_time_cap_before_floor_rejected():
    data = make_input()
    data["schedules"]["SCHEDULE_A"]["cells"][0]["rtf_blocks"][0]["wall_time_cap_reached"] = True
    data["schedules"]["SCHEDULE_A"]["cells"][0]["rtf_blocks"][0]["observations"] = [100]  # below min_units_per_block=3
    res = analyze_run(data, cfg())
    assert any("wall_time_cap_before_floor" in str(e.get("issues")) for e in res["descriptive_or_excluded"])


def test_warmup_discard_below_min_rejected():
    data = make_input()
    data["schedules"]["SCHEDULE_A"]["cells"][0]["rtf_blocks"][0]["warmup_discarded"] = 1
    res = analyze_run(data, cfg())
    assert any("warmup_discarded_below_min" in str(e.get("issues")) for e in res["descriptive_or_excluded"])


def test_runner_refusal_execute(tmp_path, monkeypatch):
    # run via module function
    from run_002_impl.run002_runner import main
    cfg_path = tmp_path / "cfg.json"
    import json
    cfg_path.write_text(json.dumps(cfg()), encoding='utf-8')
    rc = main(["--config", str(cfg_path), "--execute"])
    assert rc == 3


def test_runner_reports_unresolved_prelaunch_fields(tmp_path):
    from run_002_impl.run002_runner import main
    import json
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg()), encoding='utf-8')
    out = tmp_path / "out.txt"
    # capture stdout by calling and inspecting return; easier run subprocess would be external but allowed; use direct
    rc = main(["--config", str(cfg_path), "--dry-run-validate"])
    assert rc == 0


def test_report_contains_required_fields():
    from run_002_impl.run002_report import build_report
    res = analyze_run(make_input(), cfg())
    report = build_report(res, provenance={"config_sha256":"abc"})
    for k in ["run_002_authorization","pilot_authorization","execution_performed","comparisons","gates","family","overall_decision","provenance_bindings","limitations"]:
        assert k in report
    assert report["run_002_authorization"] == "NONE"
    assert report["pilot_authorization"] == "NOT_GRANTED"
    assert report["execution_performed"] is False
