"""Deterministic statistical helpers for run_002 (synthetic-fixture testable).

No benchmark execution. No I/O beyond explicit calls.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


THROUGHPUT_METRICS = {"encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s"}
LATENCY_METRICS = {"encode_latency_ms_per_input"}
COLD_DESCRIPTIVE_METRICS = {"cold_import_time", "cold_snapshot_load_time"}
WINNER_FAMILY = ["encode_chars_per_s", "encode_bytes_per_s", "encode_docs_per_s", "encode_latency_ms_per_input"]


class StatsError(ValueError):
    pass


def median(values: Sequence[float]) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        raise StatsError("median requires non-empty values")
    n = len(vals)
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def ratio_hat_from_pairs(rtf_medians: Sequence[float], nrtf_medians: Sequence[float]) -> float:
    if len(rtf_medians) != len(nrtf_medians) or not rtf_medians:
        raise StatsError("paired medians must be same non-zero length")
    d = [math.log(r / n) for r, n in zip(rtf_medians, nrtf_medians)]
    return math.exp(median(d))


def favorable_ratio(metric: str, ratio_hat: float) -> float:
    if ratio_hat <= 0:
        raise StatsError("ratio_hat must be > 0")
    if metric in THROUGHPUT_METRICS:
        return ratio_hat
    if metric in LATENCY_METRICS or metric in COLD_DESCRIPTIVE_METRICS:
        return 1.0 / ratio_hat
    raise StatsError(f"unknown metric class for {metric}")


def percentile(values: Sequence[float], p: float) -> float:
    vals = sorted(float(v) for v in values)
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
    return {"ratio_hat": point, "ci_low": lo, "ci_high": hi, "ci_halfwidth_pct": halfwidth_pct, "resamples": resamples, "seed": seed}


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed, start=1):
        val = min(1.0, (m - rank + 1) * p)
        val = max(val, prev)
        adjusted[idx] = val
        prev = val
    # monotonicity pass in original order not required beyond Holm step-down; keep Holm adjusted
    return adjusted


def same_sign(values: Sequence[float]) -> bool:
    if not values:
        return False
    pos = all(v > 0 for v in values)
    neg = all(v < 0 for v in values)
    return pos or neg


def cv_pct(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    if mean == 0:
        raise StatsError("cv undefined for zero mean")
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return (math.sqrt(var) / abs(mean)) * 100.0
