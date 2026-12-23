"""Deterministic statistical helpers for run_002 (C-R3.2).

No execution. Pure calculations. Raw observations are not modified.
"""
from __future__ import annotations
import math, random
from typing import Dict, List, Sequence

THROUGHPUT_METRICS = {"encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s"}
LATENCY_METRICS = {"encode_latency_ms_per_input"}
COLD_DESCRIPTIVE_METRICS = {"cold_import_time", "cold_snapshot_load_time"}
WINNER_FAMILY = ["encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"]


class StatsError(ValueError):
    pass


def _finite(x: float) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise StatsError("non-finite value")
    return v


def median(values: Sequence[float]) -> float:
    vals = sorted(_finite(v) for v in values)
    if not vals:
        raise StatsError("median requires non-empty values")
    n = len(vals)
    m = n // 2
    return vals[m] if n % 2 == 1 else (vals[m - 1] + vals[m]) / 2.0


def ratio_hat_from_pairs(rtf_medians: Sequence[float], nrtf_medians: Sequence[float]) -> float:
    if len(rtf_medians) != len(nrtf_medians) or len(rtf_medians) < 2:
        raise StatsError("paired medians must have same length >=2")
    logs = []
    for r, n in zip(rtf_medians, nrtf_medians):
        r = _finite(r)
        n = _finite(n)
        if r <= 0 or n <= 0:
            raise StatsError("ratio inputs must be > 0")
        logs.append(math.log(r / n))
    return math.exp(median(logs))


def favorable_ratio(metric: str, ratio_hat: float) -> float:
    rh = _finite(ratio_hat)
    if rh <= 0:
        raise StatsError("ratio_hat must be > 0")
    if metric in THROUGHPUT_METRICS:
        return rh
    if metric in LATENCY_METRICS or metric in COLD_DESCRIPTIVE_METRICS:
        return 1.0 / rh
    raise StatsError(f"unknown metric class: {metric}")


def percentile(values: Sequence[float], p: float) -> float:
    vals = sorted(_finite(v) for v in values)
    if not vals:
        raise StatsError("percentile requires non-empty values")
    if p < 0 or p > 100:
        raise StatsError("percentile out of range")
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def paired_bootstrap_ratio_ci(
    rtf_medians: Sequence[float],
    nrtf_medians: Sequence[float],
    *,
    resamples: int = 10000,
    seed: int = 20261205,
    ci_level: float = 0.95,
) -> Dict[str, float]:
    if len(rtf_medians) != len(nrtf_medians) or len(rtf_medians) < 2:
        raise StatsError("need >=2 matched pairs")
    if resamples < 100:
        raise StatsError("resamples too small")
    if not (0 < ci_level < 1):
        raise StatsError("ci_level out of range")
    rng = random.Random(seed)
    n = len(rtf_medians)
    point = ratio_hat_from_pairs(rtf_medians, nrtf_medians)
    stats = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        rs = [rtf_medians[i] for i in idx]
        ns = [nrtf_medians[i] for i in idx]
        stats.append(ratio_hat_from_pairs(rs, ns))
    alpha = 1.0 - ci_level
    lo = percentile(stats, 100 * (alpha / 2.0))
    hi = percentile(stats, 100 * (1.0 - alpha / 2.0))
    halfwidth_pct = ((hi - lo) / 2.0) / point * 100.0
    return {
        "ratio_hat": point,
        "ci_low": lo,
        "ci_high": hi,
        "ci_halfwidth_pct": halfwidth_pct,
        "resamples": resamples,
        "seed": seed,
    }


def cv_pct(values: Sequence[float]) -> float:
    vals = [_finite(v) for v in values]
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    if mean == 0:
        raise StatsError("cv undefined for zero mean")
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return (math.sqrt(var) / abs(mean)) * 100.0


def sign_test_p_value_two_sided(differences: Sequence[float]) -> float:
    """Deterministic exact two-sided sign test (binomial, p=0.5) on paired differences.

    C-R3.3 NOTE: C-R2.2 A5/A10 do NOT freeze this test as a winner/decision gate.
    This helper is retained only as a non-decision descriptive diagnostic if explicitly
    requested by a future accepted protocol amendment. It MUST NOT be used as a winner
    PASS gate or as a substitute for the frozen CI/MME/schedule-direction/gate rules.
    """
    nz = [_finite(d) for d in differences if abs(_finite(d)) > 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    k_pos = sum(1 for d in nz if d > 0)
    k_neg = n - k_pos
    k = min(k_pos, k_neg)
    cdf = 0.0
    for i in range(0, k + 1):
        cdf += math.comb(n, i) * (0.5 ** n)
    p = 2.0 * cdf
    return min(1.0, max(0.0, p))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    vals = [_finite(p) for p in p_values]
    for p in vals:
        if p < 0 or p > 1:
            raise StatsError("p-values must be in [0,1]")
    m = len(vals)
    if m == 0:
        return []
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed, start=1):
        val = min(1.0, (m - rank + 1) * p)
        val = max(val, prev)
        adjusted[idx] = val
        prev = val
    return adjusted


def same_sign(values: Sequence[float]) -> bool:
    vals = [_finite(v) for v in values]
    if not vals:
        return False
    return all(v > 0 for v in vals) or all(v < 0 for v in vals)
