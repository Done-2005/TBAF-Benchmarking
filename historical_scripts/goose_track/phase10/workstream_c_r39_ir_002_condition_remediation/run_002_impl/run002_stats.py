"""Deterministic statistical helpers for run_002 (C-R3.9, C-R3.7-AMEND-01).

No execution. Pure calculations. Raw observations are not modified.

C-R3.8 correction A (approved): paired-ratio estimand is
  log_ratio_p = log(m_rtf_p / m_nrtf_p)
  ratio_hat = exp(median(log_ratio_p))
This is the exponentiated median of matched log-ratios (median of matched positive ratios).
It is NOT the ratio of two independent block-level medians.

C-R3.8 correction B/C-R3.9 HOLM-C cleanup: no p-values, no Holm adjusted-p, no Holm
winner/alpha decision. holm_adjust retained only as deprecated/non-authoritative helper (not used).
"""
from __future__ import annotations
import math, random
from typing import Dict, List, Sequence

THROUGHPUT_METRICS = {"encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s"}
LATENCY_METRICS = {"encode_latency_ms_per_input"}
COLD_DESCRIPTIVE_METRICS = {"cold_import_time", "cold_snapshot_load_time"}
WINNER_FAMILY = ["encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"]
TRANSPARENCY_METRIC_SCOPE = list(WINNER_FAMILY)

class StatsError(ValueError):
    pass

def _finite(x: float) -> float:
    # A-06: reject bool (subclass of int) as numeric input.
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise StatsError("non-finite value")
    v = float(x)
    if not math.isfinite(v):
        raise StatsError("non-finite value")
    return v

def median(values: Sequence[float]) -> float:
    vals = sorted(_finite(v) for v in values)
    if not vals:
        raise StatsError("median requires non-empty values")
    n = len(vals); m = n // 2
    return vals[m] if n % 2 == 1 else (vals[m - 1] + vals[m]) / 2.0

def paired_log_ratios(rtf_medians: Sequence[float], nrtf_medians: Sequence[float]) -> List[float]:
    if len(rtf_medians) != len(nrtf_medians):
        raise StatsError("paired medians length mismatch")
    if len(rtf_medians) < 2:
        raise StatsError("paired medians length mismatch or <2")
    out: List[float] = []
    for r, n in zip(rtf_medians, nrtf_medians):
        rv = _finite(r); nv = _finite(n)
        if rv <= 0 or nv <= 0:
            raise StatsError("non-positive median in ratio")
        out.append(math.log(rv / nv))
    return out

def ratio_hat_from_pairs(rtf_medians: Sequence[float], nrtf_medians: Sequence[float]) -> float:
    logs = paired_log_ratios(rtf_medians, nrtf_medians)
    return math.exp(median(logs))

def paired_bootstrap_ratio_ci(
    rtf_medians: Sequence[float], nrtf_medians: Sequence[float], *, n_resamples: int = 10000,
    resamples: int = None, seed: int = 20261205, alpha: float = 0.05, ci_level: float = None,
    strict_locked: bool = True,
) -> Dict[str, object]:
    # C-R3.8 correction A: ratio_hat = exp(median(log(m_rtf_p/m_nrtf_p))).
    # Joint matched-pair percentile bootstrap on log-ratio median; exponentiate endpoints.
    # C-R3.9 (F-C38-IR-004): strict_locked enforces approved locked parameters by default.
    if resamples is not None:
        n_resamples = int(resamples)
    if ci_level is not None:
        alpha = 1.0 - float(ci_level)
    logs = paired_log_ratios(rtf_medians, nrtf_medians)
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool):
        raise StatsError("n_resamples must be int")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise StatsError("seed must be int")
    if strict_locked:
        if n_resamples != 10000:
            raise StatsError("n_resamples must be locked to 10000")
        if int(seed) != 20261205:
            raise StatsError("seed must be locked to 20261205")
        if abs(float(alpha) - 0.05) > 1e-12:
            raise StatsError("alpha/ci_level must be locked to 0.05/0.95")
    else:
        if n_resamples < 1000:
            raise StatsError("n_resamples must be >=1000")
    if not (0 < alpha < 1):
        raise StatsError("alpha invalid")
    rng = random.Random(int(seed))
    n = len(logs)
    point_log = median(logs)
    point = math.exp(point_log)
    stats: List[float] = []
    for _ in range(n_resamples):
        sample = [logs[rng.randrange(n)] for _ in range(n)]
        stats.append(median(sample))
    stats.sort()
    lo_idx = max(0, min(len(stats) - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(len(stats) - 1, int(math.ceil((1 - alpha / 2.0) * n_resamples)) - 1))
    ci_lower = math.exp(stats[lo_idx]); ci_upper = math.exp(stats[hi_idx])
    if point <= 0 or not math.isfinite(point):
        raise StatsError("invalid ratio_hat")
    ci_halfwidth_pct = ((ci_upper - ci_lower) / 2.0) / point * 100.0
    return {"point": point, "ratio_hat": point, "point_log_median": point_log,
        "ci_lower": ci_lower, "ci_upper": ci_upper, "ci_low": ci_lower, "ci_high": ci_upper,
        "ci_halfwidth_pct": ci_halfwidth_pct, "n_resamples": n_resamples, "resamples": n_resamples,
        "seed": int(seed), "alpha": alpha, "ci_level": 1.0 - alpha, "n_pairs": n,
        "method": "percentile_paired_bootstrap_joint_pairs_log_ratio_median;exp_endpoints",
        "estimand": "ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p)))"}

def cv_pct(values: Sequence[float], *, ddof: int = 1) -> float:
    """CV% = (sample_std(ddof) / abs(mean)) * 100. Fail-closed (C-R3.8 CV-A)."""
    if ddof != 1:
        raise StatsError("ddof must be 1 for CV-A")
    vals = [_finite(v) for v in values]
    if len(vals) < 2:
        raise StatsError("cv requires >=2 observations")
    mean = sum(vals) / len(vals)
    if abs(mean) == 0.0:
        raise StatsError("cv undefined for zero mean")
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - ddof)
    if var < 0:
        raise StatsError("negative variance")
    cv = (math.sqrt(var) / abs(mean)) * 100.0
    if not math.isfinite(cv):
        raise StatsError("non-finite cv")
    return cv

def sign_test_pvalue_greater(deltas: Sequence[float]) -> float:
    """Deprecated/non-authoritative. NOT used for C-R3.8 winner/decision logic (HOLM-C)."""
    signs = [1 if _finite(d) > 0 else (-1 if d < 0 else 0) for d in deltas]
    signs = [s for s in signs if s != 0]
    n = len(signs); k = sum(1 for s in signs if s > 0)
    if n == 0: return 1.0
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, max(0.0, p))

def holm_adjust(p_values: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Deprecated/non-authoritative. NOT used for C-R3.8 winner/decision logic (HOLM-C)."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items); prev = 0.0; out: Dict[str, Dict[str, float]] = {}
    for i, (k, pv) in enumerate(items, start=1):
        adj = min(1.0, max(0.0, max(prev, (m - i + 1) * pv))); prev = adj
        out[k] = {"p_raw": pv, "p_holm_adjusted": adj, "rank": i, "m": m}
    return out

def ratio_direction(metric: str) -> str:
    if metric in THROUGHPUT_METRICS: return "higher_is_better"
    if metric in LATENCY_METRICS: return "lower_is_better"
    return "unknown"

def favorable_ratio(ratio_hat: float, metric: str) -> float:
    r = _finite(ratio_hat)
    if r <= 0: raise StatsError("ratio must be positive")
    if metric in THROUGHPUT_METRICS: return r
    if metric in LATENCY_METRICS: return 1.0 / r
    raise StatsError(f"unknown metric direction: {metric}")

