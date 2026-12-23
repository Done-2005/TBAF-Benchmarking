import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from run_002_impl.run002_stats import ratio_hat_from_pairs, favorable_ratio, paired_bootstrap_ratio_ci, holm_adjust, same_sign, cv_pct


def test_throughput_direction():
    # RTF 120, NRTF 100 => RTF faster throughput => ratio_hat>1 and favorable>1
    rh = ratio_hat_from_pairs([120,120,120],[100,100,100])
    assert abs(rh - 1.2) < 1e-9
    assert abs(favorable_ratio('encode_chars_per_s', rh) - 1.2) < 1e-9


def test_latency_direction():
    # RTF latency 80ms, NRTF 100ms => RTF faster (lower latency) => ratio_hat 0.8, favorable 1.25
    rh = ratio_hat_from_pairs([80,80,80],[100,100,100])
    assert abs(rh - 0.8) < 1e-9
    assert abs(favorable_ratio('encode_latency_ms_per_input', rh) - 1.25) < 1e-9


def test_cold_is_not_winner_family_but_ratio_direction_defined():
    rh = ratio_hat_from_pairs([90,90],[100,100])  # lower cold time is better
    assert abs(favorable_ratio('cold_import_time', rh) - (1/0.9)) < 1e-9


def test_bootstrap_ci_deterministic():
    rtf=[110,112,111,109,113]
    nrtf=[100,100,100,100,100]
    a=paired_bootstrap_ratio_ci(rtf,nrtf,resamples=500,seed=20261205)
    b=paired_bootstrap_ratio_ci(rtf,nrtf,resamples=500,seed=20261205)
    assert a==b
    assert a['ci_low'] <= a['ratio_hat'] <= a['ci_high']


def test_holm_adjust():
    adj = holm_adjust([0.01,0.04,0.03,0.20])
    # sorted p: 0.01,0.03,0.04,0.20; adjusted: 0.04,0.08,0.08,0.20 then mapped
    assert len(adj)==4
    assert min(adj) >= 0.04 - 1e-9


def test_same_sign():
    assert same_sign([0.1,0.2]) is True
    assert same_sign([-0.1,-0.2]) is True
    assert same_sign([-0.1,0.2]) is False


def test_cv_pct():
    assert cv_pct([10,10,10]) == 0.0
