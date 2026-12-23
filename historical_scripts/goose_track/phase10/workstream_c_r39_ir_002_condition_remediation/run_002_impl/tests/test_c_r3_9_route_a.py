import copy, json, math, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run002_analysis import analyze_run, AnalysisError
from run002_config import validate_config, ConfigError
from run002_report import build_report
from run002_stats import paired_bootstrap_ratio_ci, cv_pct, median, StatsError
from tests.helpers import cfg, make_input, good_blocks


def _set_schedule(data, sched, rtf_vals, nrtf_vals):
    cell = data["schedules"][sched]["cells"][0]
    rtf=[]; nrtf=[]
    for i,(r,n) in enumerate(zip(rtf_vals,nrtf_vals)):
        rtf.append({"block_id":f"rtf_{i}","pair_id":f"p{i}","observations":[float(r)],"warmup_discarded":5,"wall_time_cap_reached":False})
        nrtf.append({"block_id":f"nrtf_{i}","pair_id":f"p{i}","observations":[float(n)],"warmup_discarded":5,"wall_time_cap_reached":False})
    cell["rtf_blocks"]=rtf; cell["nrtf_blocks"]=nrtf
    return data

def _stable():
    r=[120,121,119,120,120]; n=[100,100,100,100,100]; return r,n

# A-01 config nested wrong types / unknown nested keys
def test_a01_config_rejects_statistical_rules_wrong_type():
    c=cfg(); c['statistical_rules']=[]
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_drift_wrong_type():
    c=cfg(); c['statistical_rules']['drift']=None
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_breach_classification_wrong_type():
    c=cfg(); c['breach_classification']='bad'
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_unknown_nested_stats_key():
    c=cfg(); c['statistical_rules']['unexpected_nested']='x'
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_unknown_nested_drift_key():
    c=cfg(); c['statistical_rules']['drift']['extra']=1
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_unknown_nested_breach_key():
    c=cfg(); c['breach_classification']['extra']='x'
    with pytest.raises(ConfigError):
        validate_config(c)

def test_a01_config_rejects_gates_wrong_type():
    c=cfg(); c['gates']={'pre_launch':{}}
    with pytest.raises(ConfigError):
        validate_config(c)

# A-02 block/timer tick hardening
def test_a02_rejects_negative_timer_tick():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    b=data['schedules']['SCHEDULE_A']['cells'][0]['rtf_blocks'][0]
    b['timer_ticks']=[{'scheduled_t_s':-1.0,'actual_t_s':0.0,'missing':False}]
    b['observations']=[120.0]
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a02_rejects_unknown_timer_tick_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    b=data['schedules']['SCHEDULE_A']['cells'][0]['rtf_blocks'][0]
    b['timer_ticks']=[{'scheduled_t_s':0.0,'actual_t_s':0.0,'missing':False,'extra':1}]
    b['observations']=[120.0]
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a02_rejects_unknown_block_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['schedules']['SCHEDULE_A']['cells'][0]['rtf_blocks'][0]['extra']='x'
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

# A-03 cell/probe unknown keys / negative index
def test_a03_rejects_unknown_cell_key_typo():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['schedules']['SCHEDULE_A']['cells'][0]['obsevations_typo']=1
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a03_rejects_unknown_probe_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['schedules']['SCHEDULE_A']['cells'][0]['steady_state_probes']['extra']=1
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a03_rejects_negative_probe_index():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    p=data['schedules']['SCHEDULE_A']['cells'][0]['steady_state_probes']
    p['probe_indices']=[-2,-1,0,1,2]
    p['probe_values']=[100,100,100,100,100]
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

# A-04 gates unknown key / malformed record
def test_a04_rejects_unknown_gate_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['gates']['post_launch']={'pass':True}
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a04_rejects_unknown_gate_record_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['gates']['pre_launch']['extra']=True
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a04_rejects_gate_record_wrong_type():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['gates']['pre_launch']=[]
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

# A-05 unknown top-level input / unknown schedule key / bad id types
def test_a05_rejects_unknown_input_top_level_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['debug']=True
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a05_rejects_unknown_schedule_key():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['schedules']['SCHEDULE_A']['extra']=[]
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

def test_a05_rejects_non_string_pair_id():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    data['schedules']['SCHEDULE_A']['cells'][0]['rtf_blocks'][0]['pair_id']=1
    with pytest.raises(AnalysisError):
        analyze_run(data,cfg())

# A-06 bool-as-number rejection locked by tests
def test_a06_stats_reject_bool_observations():
    with pytest.raises(StatsError):
        median([True, False])
    with pytest.raises(StatsError):
        cv_pct([True, 2.0])

def test_a06_config_rejects_bool_numeric_field():
    c=cfg(); c['fields']['seed_A']=True
    with pytest.raises(ConfigError):
        validate_config(c)

# A-07 report malformed shape fail-closed (COND-RA-001 tightened)
def test_a07_report_rejects_non_dict():
    with pytest.raises(ValueError):
        build_report([], provenance={})

def test_a07_report_rejects_missing_required_canonical_field():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    res=analyze_run(data,cfg())
    bad=dict(res); bad.pop('comparisons')
    with pytest.raises(ValueError, match='missing required canonical field'):
        build_report(bad, provenance={})

def test_a07_report_rejects_malformed_comparisons_type():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    res=analyze_run(data,cfg())
    bad=dict(res); bad['comparisons']={}
    with pytest.raises(ValueError):
        build_report(bad, provenance={})

def test_a07_report_rejects_malformed_comparison_shape():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    res=analyze_run(data,cfg())
    bad=copy.deepcopy(res)
    bad['comparisons'][0].pop('a7_halfwidth_by_schedule')
    with pytest.raises(ValueError):
        build_report(bad, provenance={})

def test_a07_report_rejects_noncanonical_minimal_legacy_shape():
    # COND-RA-001: incomplete legacy-shaped dict is not a valid C-R3.9 canonical result.
    with pytest.raises(ValueError):
        build_report({"winner_decision":"NO_WINNER_DECLARED","per_metric_results":[]}, provenance={"x":{"sha256":"abc"}})

# regression: valid input still passes
def test_regression_valid_input_still_passes():
    data=make_input(); r,n=_stable(); _set_schedule(data,'SCHEDULE_A',r,n); _set_schedule(data,'SCHEDULE_B',r,n)
    res=analyze_run(data,cfg())
    assert res['overall_winner_candidate'] is False or isinstance(res['overall_winner_candidate'], bool)
    report=build_report(res, provenance={'x':1})
    assert report['schema']=='phase10.workstream_c.run_002.report.v2_c_r3_9'
    assert report['execution_performed'] is False
