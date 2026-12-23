import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from run_002_impl.run002_analysis import analyze_paired_metric, classify_breach


def test_cold_metric_is_descriptive_only():
    cell={
        'cell_id':'c1','metric':'cold_import_time',
        'rtf_blocks':[{'pair_id':'p1','units':[90]},{'pair_id':'p2','units':[91]}],
        'nrtf_blocks':[{'pair_id':'p1','units':[100]},{'pair_id':'p2','units':[100]}],
        'bootstrap_resamples':200,'bootstrap_seed':20261205,'ci_level':0.95
    }
    r=analyze_paired_metric(cell)
    assert r['status']=='DESCRIPTIVE_ONLY_COLD'
    assert r['winner_eligible'] is False
    assert r['winner_decision']=='NOT_EVALUATED_DESCRIPTIVE_ONLY_COLD'


def test_warm_candidate_requires_all_rules():
    cell={
        'cell_id':'c2','metric':'encode_chars_per_s',
        'rtf_blocks':[{'pair_id':'p1','units':[110,111,109]},{'pair_id':'p2','units':[112,113,111]}],
        'nrtf_blocks':[{'pair_id':'p1','units':[100,100,100]},{'pair_id':'p2','units':[100,100,100]}],
        'bootstrap_resamples':300,'bootstrap_seed':20261205,'ci_level':0.95,
        'cv_pct':2.0,'gate_fail':False,'schedule_signs':[1,1]
    }
    r=analyze_paired_metric(cell)
    assert r['status']=='WARM_INFERENTIAL_CANDIDATE'
    assert r['winner_eligible'] is True
    assert r['winner_decision']=='CANDIDATE'


def test_breach_classifier():
    windows=[
        {'mean_cpu_pct':1,'p95_cpu_pct':2,'max_cpu_pct':3},
        {'mean_cpu_pct':1,'p95_cpu_pct':2,'max_cpu_pct':3},
    ]
    assert classify_breach(windows)['label']=='ELIGIBLE'
