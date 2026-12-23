import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from run_002_impl.run002_drift import detect_state_drift, classify_breach_sequence, sustained_above_threshold


def test_no_drift_flat():
    r = detect_state_drift([0,1,2,3,4],[100,100,100,100,100], alpha=0.05, threshold_pct=10.0)
    assert r['state_drift'] is False


def test_drift_by_pct_change():
    r = detect_state_drift([0,1,2,3,4],[100,103,106,109,112], alpha=0.05, threshold_pct=10.0)
    assert r['state_drift'] is True


def test_breach_classification_exhaustive_cases():
    assert classify_breach_sequence([False,False])['label']=='ELIGIBLE'
    assert classify_breach_sequence([True,False,False])['label']=='AFFECTED_CELLS_DESCRIPTIVE_ONLY'
    assert classify_breach_sequence([True,True,False])['label']=='INVALID_BACKGROUND_LOAD'
    assert classify_breach_sequence([True,False,True])['label']=='RERUN_REQUIRED'
    assert classify_breach_sequence([True,True,True])['label']=='INVALID_BACKGROUND_LOAD'
    assert classify_breach_sequence([True,False,True,False,True])['label']=='INVALID_BACKGROUND_LOAD'


def test_sustained_requires_consecutive():
    samples = [
        {'scheduled_t_s':0,'actual_t_s':0.0,'normalized_cpu_pct':2.0,'missing':False},
        {'scheduled_t_s':1,'actual_t_s':1.0,'normalized_cpu_pct':2.0,'missing':False},
        {'scheduled_t_s':2,'actual_t_s':2.0,'normalized_cpu_pct':2.0,'missing':False},
        {'scheduled_t_s':3,'actual_t_s':3.0,'normalized_cpu_pct':2.0,'missing':False},
        {'scheduled_t_s':4,'actual_t_s':4.0,'normalized_cpu_pct':2.0,'missing':False},
    ]
    assert sustained_above_threshold(samples, threshold=1.0) is True
    samples2 = list(samples); samples2[2]['missing']=True
    assert sustained_above_threshold(samples2, threshold=1.0) is False
