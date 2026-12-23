import math, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from run002_stats import median, ratio_hat_from_pairs, paired_bootstrap_ratio_ci, cv_pct, StatsError
from run002_config import validate_config, ConfigError
from run002_report import build_report

def base_config():
    return {
        "schema":"phase10.workstream_c.run_002.config.v1","run_id":"run_002","status":"PREPARATION_ONLY","execution_authorized":False,"pilot_authorized":False,
        "primary_warm_variant_rule":"CELL_CLASS_AND_DRIFT_RULE_V1","primary_mode_by_cell_class":{"micro":"STEADY_STATE_WARM","meso":"STEADY_STATE_WARM","large":"FRESH_PROCESS_WARM"},
        "alternate_variant_policy":"SECONDARY_CONTEXT_ONLY_NON_POOLED_NON_WINNER",
        "schedules":["SCHEDULE_A","SCHEDULE_B"],"warm_variants":["STEADY_STATE_WARM","FRESH_PROCESS_WARM"],"cold_mode":"COLD_FRESH_PROCESS",
        "winner_family_warm_only":["encode_chars_per_s","encode_bytes_per_s","encode_docs_per_s","encode_latency_ms_per_input"],
        "cold_metrics_descriptive_only":["cold_import_time","cold_snapshot_load_time"],
        "statistical_rules":{
            "mme_favorable_ratio_min":1.10,"ci_level":0.95,"bootstrap_resamples":10000,"bootstrap_seed":20261205,
            "ci_method":"percentile","resampling_unit":"matched_pair_joint","same_sign_both_schedules_required":True,
            "p_value_winner_gate":False,
            "per_metric_pass_ci_halfwidth_pct_max":10.0,"per_metric_pass_cv_pct_max":10.0,
            "warm_df_floor":20,"warmup_units_min":5,"min_wall_time_per_unit_ms":10,"target_wall_time_per_unit_ms":50,
            "drift":{"threshold_pct":10.0,"alpha":0.05,"consecutive_breach_windows_required":2,"p_value_method":"PENDING_VALIDATED_METHOD_REQUIRED","inferential_p_value_usable_for_execution":False},
            "a7_ci_object":"paired_ratio_of_log_medians_exponentiated_median_of_matched_ratios",
            "a7_estimand":"ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))",
            "cv_rule":"per_side_per_schedule_block_level_median_ddof1_all_four_required",
            "cv_ddof":1,"cv_scope":"PER_SIDE_PER_SCHEDULE_NO_POOLING","cv_pooling_forbidden":True,
            "p_values_computed":False,"holm_adjusted_p_values_computed":False,"holm_decision_computed":False,
            "holm_procedure_used":False,"alpha_decision_threshold_used":False,"winner_decision_uses_p_values":False,
            "transparency_metric_scope":["encode_chars_per_s","encode_bytes_per_s","encode_docs_per_s","encode_latency_ms_per_input"]
        },
        "breach_classification":{"eligible":"N==0","affected_cells_descriptive_only":"N==1","rerun_required":"N==2 and C==1","invalid_background_load":"N>=3 or (N==2 and C==2)"},
        "gates":["pre_launch","post_run","pre_analysis","post_analysis"],"provenance_bindings":{},
        "fields":{"probe_interval_n":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","r_max":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","wall_time_cap_s":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","B_micro_meso":"REQUIRED_FROM_AUTHORIZED_PILOT","B_large":"REQUIRED_FROM_AUTHORIZED_PILOT","seed_A":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","seed_B":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","washout_duration_s":"REQUIRED_AT_FINAL_PRELAUNCH_LOCK","k_values":"REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK","unit_budget":"REQUIRED_FROM_PREFLIGHT_AT_FINAL_PRELAUNCH_LOCK"},
        "reject_run_001_config":True
    }

def test_ratio_hat_is_exp_median_log_ratios_not_ratio_of_independent_medians():
    rtf6=[1.0, 9.0, 100.0]; nrtf6=[1.0, 1.0, 100.0]
    rh6 = ratio_hat_from_pairs(rtf6,nrtf6)
    rom6 = median(rtf6)/median(nrtf6)
    assert math.isclose(rh6, 1.0, rel_tol=1e-12)
    assert math.isclose(rom6, 9.0, rel_tol=1e-12)
    assert abs(rh6-rom6) > 1.0

def test_bootstrap_joint_pairs_seed_deterministic_and_estimand():
    rtf=[100,110,120,130,140]; nrtf=[100,100,100,100,100]
    # C-R3.9 IR-004: strict_locked default enforces locked params; this unit test uses explicit non-strict mode for small-resample determinism check.
    a=paired_bootstrap_ratio_ci(rtf,nrtf,n_resamples=2000,seed=20261205,alpha=0.05,strict_locked=False)
    b=paired_bootstrap_ratio_ci(rtf,nrtf,n_resamples=2000,seed=20261205,alpha=0.05,strict_locked=False)
    assert a==b
    assert a['estimand']=='ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))'
    assert a['method']=='percentile_paired_bootstrap_joint_pairs_log_ratio_median;exp_endpoints'
    assert a['n_resamples']==2000 and a['seed']==20261205
    assert a['point']==math.exp(median([math.log(r/n) for r,n in zip(rtf,nrtf)]))

def test_ci_halfwidth_formula_and_10pct_boundary():
    out={"ci_upper":1.21,"ci_lower":0.99,"point":1.1}
    hw=((out['ci_upper']-out['ci_lower'])/2.0)/out['point']*100.0
    assert math.isclose(hw,10.0,rel_tol=1e-12)
    out2={"ci_upper":1.2101,"ci_lower":0.99,"point":1.1}
    hw2=((out2['ci_upper']-out2['ci_lower'])/2.0)/out2['point']*100.0
    assert hw2 > 10.0

def test_invalid_inputs_fail_closed():
    with pytest.raises(StatsError): ratio_hat_from_pairs([1,2],[1,0])
    with pytest.raises(StatsError): ratio_hat_from_pairs([1,-2],[1,1])
    with pytest.raises(StatsError): paired_bootstrap_ratio_ci([1,2,3],[1,2],n_resamples=1000)
    with pytest.raises(StatsError): paired_bootstrap_ratio_ci([1,2],[1,float('nan')],n_resamples=1000)

def test_cv_ddof1_and_boundary():
    vals=[10.0,12.0,14.0]
    mean=sum(vals)/3
    var=((10-mean)**2 + (12-mean)**2 + (14-mean)**2)/(3-1)
    expected=(math.sqrt(var)/abs(mean))*100
    assert math.isclose(cv_pct(vals, ddof=1), expected, rel_tol=1e-12)
    a=100-7.0710678118654755; b=100+7.0710678118654755
    assert math.isclose(cv_pct([a,b], ddof=1), 10.0, rel_tol=1e-9)
    assert cv_pct([a-0.1,b+0.1], ddof=1) > 10.0

def test_cv_fail_closed_zero_mean_insufficient_nonfinite():
    with pytest.raises(StatsError): cv_pct([-1.0,1.0], ddof=1)
    with pytest.raises(StatsError): cv_pct([1.0], ddof=1)
    with pytest.raises(StatsError): cv_pct([1.0,float('inf')], ddof=1)

def test_config_rejects_holm_pvalue_fields_and_requires_amended_flags():
    cfg=base_config(); cfg['statistical_rules']['p_values_computed']=True
    with pytest.raises(ConfigError): validate_config(cfg)
    cfg=base_config(); cfg['statistical_rules']['holm_decision_computed']=True
    with pytest.raises(ConfigError): validate_config(cfg)
    cfg=base_config(); cfg['statistical_rules']['alpha_decision_threshold_used']=True
    with pytest.raises(ConfigError): validate_config(cfg)
    # C-R3.9: legacy Holm metadata fields must be absent
    cfg=base_config(); cfg['statistical_rules']['holm_alpha']=0.05
    with pytest.raises(ConfigError): validate_config(cfg)
    cfg=base_config(); cfg['statistical_rules']['holm_family']='all_directly_comparable_warm_cell_metric_comparisons'
    with pytest.raises(ConfigError): validate_config(cfg)
    cfg=base_config(); validate_config(cfg)

def test_report_contains_amendment_and_no_execution_no_pvalues():
    # COND-RA-001: report builder requires canonical C-R3.9 analysis shape; use a valid canonical result.
    canonical = {
        "schema":"phase10.workstream_c.run_002.analysis.v2_c_r3_9",
        "run_id":"run_002","gates":{},"family":{},"comparisons":[],"descriptive_or_excluded":[],
        "overall_decision":"NO_WINNER_DECLARED","overall_winner_candidate":False,"overall_winner_declared":False,
        "limitations":[],"execution_performed":False,"execution_authorized":False,"pilot_authorized":False,
        "run_002_authorization":"NONE"
    }
    rep = build_report(canonical, provenance={"x":{"sha256":"abc"}})
    assert rep['execution_performed'] is False
    assert rep['pilot_authorization']=='NOT_GRANTED'
    assert rep['run_002_authorization']=='NONE'
    assert rep['amendment_id']=='C-R3.7-AMEND-01'
    assert rep['protocol_owner_approval_status']=='APPROVED_BY_PROTOCOL_OWNER'
    assert rep['holm_p_value_status']=='REMOVED_BY_C_R3_7_AMEND_01_HOLM_C_NO_PVALUES_COMPUTED'
    assert any('No p-values' in x for x in rep['limitations'])

def test_stats_module_has_no_winner_holm_usage_contract():
    src = (HERE / 'run002_stats.py').read_text(encoding='utf-8')
    assert 'Deprecated/non-authoritative' in src
    assert 'NOT used for C-R3.8 winner/decision logic' in src
    assert 'ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))' in src
    assert 'percentile_paired_bootstrap_joint_pairs_log_ratio_median;exp_endpoints' in src
