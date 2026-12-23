import pytest
from run_002_impl.run002_drift import classify_breach_sequence, sustained_above_threshold, evaluate_probe_drift


def test_breach_classification_boundaries():
    assert classify_breach_sequence([False, False])["label"] == "ELIGIBLE"
    assert classify_breach_sequence([True, False, False])["label"] == "AFFECTED_CELLS_DESCRIPTIVE_ONLY"
    assert classify_breach_sequence([True, False, True])["label"] == "RERUN_REQUIRED"  # N==2 C==1
    assert classify_breach_sequence([True, True, False])["label"] == "INVALID_BACKGROUND_LOAD"  # N==2 C==2
    assert classify_breach_sequence([True, True, True])["label"] == "INVALID_BACKGROUND_LOAD"  # N>=3


def test_sustained_missing_tick_and_delta_boundary():
    base = [
        {"scheduled_t_s": 0, "actual_t_s": 0.0, "normalized_cpu_pct": 9.0, "missing": False},
        {"scheduled_t_s": 1, "actual_t_s": 1.0, "normalized_cpu_pct": 9.0, "missing": False},
        {"scheduled_t_s": 2, "actual_t_s": 2.0, "normalized_cpu_pct": 9.0, "missing": False},
        {"scheduled_t_s": 3, "actual_t_s": 3.0, "normalized_cpu_pct": 9.0, "missing": False},
        {"scheduled_t_s": 4, "actual_t_s": 4.0, "normalized_cpu_pct": 9.0, "missing": False},
    ]
    r = sustained_above_threshold(base, threshold=5.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert r["sustained_breach"] is True
    # missing tick breaks run
    b2 = [dict(x) for x in base]
    b2[2]["missing"] = True
    r2 = sustained_above_threshold(b2, threshold=5.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert r2["sustained_breach"] is False
    # delta exactly at boundary is allowed; beyond breaks
    b3 = [dict(x) for x in base]
    b3[2]["actual_t_s"] = 2.1  # float repr makes this slightly >0.1; use explicit boundary-safe value
    b3[2]["actual_t_s"] = 2.0 + 0.1
    # allow exact boundary by construction in function (<=). due float repr, treat as boundary case with epsilon-safe value
    b3[2]["actual_t_s"] = 2.0 + 0.1 - 1e-12
    assert sustained_above_threshold(b3, threshold=5.0, required_consecutive=5, max_tick_delta_s=0.1)["sustained_breach"] is True
    b4 = [dict(x) for x in base]
    b4[2]["actual_t_s"] = 2.0 + 0.1 + 1e-9
    assert sustained_above_threshold(b4, threshold=5.0, required_consecutive=5, max_tick_delta_s=0.1)["sustained_breach"] is False


def test_probe_drift_detected_and_no_drift():
    no = evaluate_probe_drift([0,1,2,3,4], [100,100,100,100,100], threshold_pct=10.0)
    assert no["state_drift"] is False
    assert no["p_value_method"] == "PENDING_VALIDATED_METHOD_REQUIRED"
    assert no["inferential_p_value_usable_for_execution"] is False
    drift = evaluate_probe_drift([0,1,2,3,4], [100,103,106,109,112], threshold_pct=10.0)
    assert drift["state_drift"] is True
    assert drift["fitted_pct_change"] > 10.0
