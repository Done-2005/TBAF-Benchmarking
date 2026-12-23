import pytest
from run_002_impl.run002_stats import favorable_ratio, ratio_hat_from_pairs, paired_bootstrap_ratio_ci, holm_adjust, sign_test_p_value_two_sided, cv_pct


def test_throughput_favorable_ratio_direction():
    rh = ratio_hat_from_pairs([120, 120], [100, 100])
    assert rh == pytest.approx(1.2)
    assert favorable_ratio("encode_chars_per_s", rh) == pytest.approx(1.2)


def test_latency_favorable_ratio_direction():
    rh = ratio_hat_from_pairs([80, 80], [100, 100])
    assert rh == pytest.approx(0.8)
    assert favorable_ratio("encode_latency_ms_per_input", rh) == pytest.approx(1.25)


def test_bootstrap_ci_deterministic():
    a = paired_bootstrap_ratio_ci([110,112,111,109],[100,100,100,100], resamples=200, seed=20261205, ci_level=0.95)
    b = paired_bootstrap_ratio_ci([110,112,111,109],[100,100,100,100], resamples=200, seed=20261205, ci_level=0.95)
    assert a == b
    assert a["ci_low"] <= a["ratio_hat"] <= a["ci_high"]


def test_holm_adjustment_behavior():
    # known example: p=[0.01,0.04,0.03,0.2] -> sorted indices by p: 0(0.01),2(0.03),1(0.04),3(0.2)
    # raw adjusted: 0.04, 0.09, 0.08, 0.2; monotonicity-enforced: 0.04,0.09,0.09,0.2
    p = [0.01, 0.04, 0.03, 0.2]
    adj = holm_adjust(p)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.2])


def test_sign_test_two_sided():
    # all positive differences => p = 2*(0.5^4)=0.125 for n=4
    p = sign_test_p_value_two_sided([1,2,3,4])
    assert p == pytest.approx(0.125)
    assert sign_test_p_value_two_sided([0,0,0]) == 1.0


def test_cv_boundaries():
    assert cv_pct([10,10,10]) == 0.0
    # values with known cv around 10%
    vals = [9, 10, 11]
    c = cv_pct(vals)
    assert c > 0
