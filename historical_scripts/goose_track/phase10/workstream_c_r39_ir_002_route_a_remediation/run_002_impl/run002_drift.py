"""Drift/background rules for run_002 (C-R3.2)."""
from __future__ import annotations
from typing import Any, Dict, Sequence
import math


class DriftError(ValueError):
    pass


def _finite(x: float) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise DriftError("non-finite value")
    return v


def classify_breach_sequence(window_breached: Sequence[bool]) -> Dict[str, object]:
    n = 0
    max_c = 0
    cur = 0
    for b in window_breached:
        if not isinstance(b, bool):
            raise DriftError("window_breached values must be bool")
        if b:
            n += 1
            cur += 1
            max_c = max(max_c, cur)
        else:
            cur = 0
    if n == 0:
        label = "ELIGIBLE"
    elif n == 1:
        label = "AFFECTED_CELLS_DESCRIPTIVE_ONLY"
    elif n >= 3:
        label = "INVALID_BACKGROUND_LOAD"
    elif n == 2 and max_c == 2:
        label = "INVALID_BACKGROUND_LOAD"
    elif n == 2 and max_c == 1:
        label = "RERUN_REQUIRED"
    else:
        label = "INVALID_BACKGROUND_LOAD"
    return {"N": n, "C": max_c, "label": label}


def sustained_above_threshold(
    samples: Sequence[Dict[str, object]],
    *,
    threshold: float,
    required_consecutive: int = 5,
    max_tick_delta_s: float = 0.1,
) -> Dict[str, object]:
    if required_consecutive < 1:
        raise DriftError("required_consecutive must be >=1")
    threshold = _finite(threshold)
    max_tick_delta_s = _finite(max_tick_delta_s)
    run = 0
    breached = False
    first_breach_index = None
    ordered = sorted(list(samples), key=lambda r: float(r["scheduled_t_s"]))
    for i, s in enumerate(ordered):
        for k in ("scheduled_t_s", "actual_t_s", "normalized_cpu_pct"):
            if k not in s:
                raise DriftError(f"missing sample field {k}")
        missing = bool(s.get("missing", False))
        sched = _finite(float(s["scheduled_t_s"]))
        actual = _finite(float(s["actual_t_s"]))
        cpu = _finite(float(s["normalized_cpu_pct"]))
        tick_ok = (not missing) and (abs(actual - sched) <= max_tick_delta_s)
        if not tick_ok:
            run = 0
            continue
        if cpu > threshold:
            run += 1
            if run >= required_consecutive and not breached:
                breached = True
                first_breach_index = i - required_consecutive + 1
        else:
            run = 0
    return {
        "sustained_breach": breached,
        "required_consecutive": required_consecutive,
        "threshold": threshold,
        "max_tick_delta_s": max_tick_delta_s,
        "first_breach_index": first_breach_index,
    }


def evaluate_probe_drift(
    probe_indices: Sequence[int],
    probe_values: Sequence[float],
    *,
    threshold_pct: float = 10.0,
) -> Dict[str, object]:
    """Deterministic probe-drift check.

    Method (fully specified, deterministic):
    - Requires >=2 probes.
    - Computes least-squares slope over probe indices.
    - Computes fitted first/last values on that line.
    - pct_change = abs((fitted_last-fitted_first)/fitted_first)*100.
    - Drift flag is True when pct_change > threshold_pct.

    Inferential p-value is NOT used because C-R2.2 acceptance evidence did not freeze
    a validated slope-p-value method for this implementation; config marks
    drift.p_value_method=PENDING_VALIDATED_METHOD_REQUIRED and
    drift.inferential_p_value_usable_for_execution=False. Execution decisions remain blocked.
    """
    if len(probe_indices) != len(probe_values) or len(probe_indices) < 2:
        raise DriftError("need >=2 probes")
    x = [_finite(float(i)) for i in probe_indices]
    y = [_finite(float(v)) for v in probe_values]
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    den = sum((xi - mx) ** 2 for xi in x)
    if den == 0:
        raise DriftError("zero variance probe indices")
    b = sum((x[i] - mx) * (y[i] - my) for i in range(n)) / den
    fitted_first = my + b * (x[0] - mx)
    fitted_last = my + b * (x[-1] - mx)
    if fitted_first == 0:
        pct_change = float("inf") if fitted_last != 0 else 0.0
    else:
        pct_change = abs((fitted_last - fitted_first) / fitted_first) * 100.0
    return {
        "state_drift": bool(pct_change > _finite(threshold_pct)),
        "method": "deterministic_fitted_percent_change_only",
        "p_value_method": "PENDING_VALIDATED_METHOD_REQUIRED",
        "p_value": None,
        "inferential_p_value_usable_for_execution": False,
        "slope": b,
        "fitted_first": fitted_first,
        "fitted_last": fitted_last,
        "fitted_pct_change": pct_change,
        "threshold_pct": float(threshold_pct),
    }
