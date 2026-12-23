"""Drift and background-load classification for run_002.

Deterministic, synthetic-testable. No execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence
import math


class DriftError(ValueError):
    pass


def linear_slope(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        raise DriftError("need >=2 paired points")
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((x[i] - mx) * (y[i] - my) for i in range(n))
    den = sum((x[i] - mx) ** 2 for i in range(n))
    if den == 0:
        raise DriftError("zero variance x")
    return num / den


def slope_p_value_two_sided(x: Sequence[float], y: Sequence[float]) -> float:
    """Simple normal-approx p-value for slope (deterministic approximation for static checks).
    For production analysis, a vetted stats lib should be frozen in TOOL/ANALYSIS manifest.
    """
    if len(x) != len(y) or len(x) < 3:
        # not enough points for stable inference; caller should treat as no-slope-evidence
        return 1.0
    n = len(x)
    b = linear_slope(x, y)
    mx = sum(x) / n
    my = sum(y) / n
    intercept = my - b * mx
    resid = [y[i] - (intercept + b * x[i]) for i in range(n)]
    s2 = sum(r * r for r in resid) / (n - 2)
    sxx = sum((xi - mx) ** 2 for xi in x)
    if sxx == 0 or s2 == 0:
        return 1.0
    se = math.sqrt(s2 / sxx)
    z = abs(b / se)
    # two-sided normal approx
    p = math.erfc(z / math.sqrt(2))
    return min(1.0, max(0.0, p))


def detect_state_drift(probe_indices: Sequence[int], probe_values: Sequence[float], *, alpha: float = 0.05, threshold_pct: float = 10.0) -> Dict[str, object]:
    if len(probe_indices) != len(probe_values) or len(probe_indices) < 2:
        raise DriftError("need >=2 probes")
    x = [float(i) for i in probe_indices]
    y = [float(v) for v in probe_values]
    b = linear_slope(x, y)
    p = slope_p_value_two_sided(x, y)
    first = y[0]
    last = y[0] + b * (x[-1] - x[0])  # fitted first-to-last
    pct_change = abs((last - first) / first) * 100.0 if first != 0 else float('inf')
    drift = (p < alpha) or (pct_change > threshold_pct)
    return {
        "state_drift": bool(drift),
        "slope": b,
        "slope_p_value_approx": p,
        "fitted_pct_change": pct_change,
        "alpha": alpha,
        "threshold_pct": threshold_pct,
        "rule": "STATE_DRIFT when slope p<alpha OR fitted first-to-last probe change exceeds threshold_pct"
    }


def classify_breach_sequence(window_breached: Sequence[bool]) -> Dict[str, object]:
    n = sum(1 for b in window_breached if b)
    max_consecutive = 0
    cur = 0
    for b in window_breached:
        if b:
            cur += 1
            max_consecutive = max(max_consecutive, cur)
        else:
            cur = 0
    if n == 0:
        label = "ELIGIBLE"
    elif n == 1:
        label = "AFFECTED_CELLS_DESCRIPTIVE_ONLY"
    elif n >= 3:
        label = "INVALID_BACKGROUND_LOAD"
    elif n == 2 and max_consecutive == 2:
        label = "INVALID_BACKGROUND_LOAD"
    elif n == 2 and max_consecutive == 1:
        label = "RERUN_REQUIRED"
    else:
        label = "INVALID_BACKGROUND_LOAD"
    return {"N": n, "C": max_consecutive, "label": label}


def sustained_above_threshold(samples: Sequence[Dict[str, object]], *, threshold: float, required_consecutive: int = 5, max_tick_delta_s: float = 0.1) -> bool:
    # samples: [{scheduled_t_s, actual_t_s, normalized_cpu_pct, missing}]
    run = 0
    for s in sorted(samples, key=lambda r: float(r["scheduled_t_s"])):
        missing = bool(s.get("missing", False))
        actual = float(s["actual_t_s"])
        sched = float(s["scheduled_t_s"])
        if missing or abs(actual - sched) > max_tick_delta_s:
            run = 0
            continue
        if float(s["normalized_cpu_pct"]) > threshold:
            run += 1
            if run >= required_consecutive:
                return True
        else:
            run = 0
    return False
