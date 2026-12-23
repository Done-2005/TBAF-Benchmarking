"""Bounded Workstream C monitoring infrastructure (C-R3.9 delegated approval).

DEFAULT DENY: no live capture/benchmark execution. This module provides
structures and deterministic/synthetic-testable helpers for monotonic sampling,
collector status handling, JSONL evidence output, and manifests.

It does NOT modify run002_drift semantics. Evaluator-compatible samples use:
  scheduled_t_s, actual_t_s, normalized_cpu_pct, missing (bool).
Tick/scheduling error is abs(actual_t_s - scheduled_t_s) (per-sample), not
consecutive-sample interval deviation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
import hashlib
import json
import math
import time

APPROVED_MAX_TICK_DELTA_S = 0.100
SAMPLE_INTERVAL_S = 1.0

class MonitoringError(ValueError):
    pass

def _finite(name: str, v: Any) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
        raise MonitoringError(f"{name} must be finite number")
    return float(v)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)

@dataclass
class MetricReading:
    status: str  # OK | UNAVAILABLE | ERROR
    value: Optional[float] = None
    unit: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

def metric_ok(value: float, unit: str) -> MetricReading:
    return MetricReading(status='OK', value=_finite('metric.value', value), unit=unit)

def metric_unavailable(reason: str, unit: Optional[str] = None) -> MetricReading:
    return MetricReading(status='UNAVAILABLE', value=None, unit=unit, error=reason)

def metric_error(reason: str, unit: Optional[str] = None) -> MetricReading:
    return MetricReading(status='ERROR', value=None, unit=unit, error=reason)

def normalize_metric(reading: MetricReading, *, name: str) -> Dict[str, Any]:
    if reading.status not in ('OK', 'UNAVAILABLE', 'ERROR'):
        raise MonitoringError(f'{name}.status invalid')
    if reading.status == 'OK':
        if reading.value is None:
            raise MonitoringError(f'{name} OK requires value')
        _finite(f'{name}.value', reading.value)
    else:
        # preserve unavailable/error without coercing to zero
        if reading.value is not None:
            raise MonitoringError(f'{name} non-OK value must be null')
    return reading.to_dict()

Collector = Callable[[], MetricReading]

def _safe_collect(name: str, collector: Optional[Collector], unit: Optional[str]=None) -> MetricReading:
    if collector is None:
        return metric_unavailable(f'{name}_collector_not_configured', unit)
    try:
        r = collector()
        if not isinstance(r, MetricReading):
            raise MonitoringError(f'{name} collector returned non-MetricReading')
        return r
    except Exception as e:
        return metric_error(f'{type(e).__name__}:{e}', unit)

def collect_sample(
    *,
    sequence_index: int,
    scheduled_t_s: float,
    collector_map: Dict[str, Optional[Collector]],
    monotonic_now: Callable[[], float] = time.monotonic,
    perf_now: Callable[[], float] = time.perf_counter,
    utc_now: Callable[[], str] = utc_now_iso,
    missing: bool = False,
    missing_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect one scheduled sample. Uses injected clocks/collectors for tests.

    Returns record compatible with run002_drift.sustained_above_threshold via
    scheduled_t_s/actual_t_s/normalized_cpu_pct/missing. Also carries status-rich
    metrics and actual_end_t_s for overhead calculation.
    """
    _finite('scheduled_t_s', scheduled_t_s)
    if sequence_index < 0:
        raise MonitoringError('sequence_index must be >=0')
    actual_start = _finite('actual_start_t_s', monotonic_now())
    actual_perf_start = _finite('actual_perf_start_s', perf_now())
    ts_utc = utc_now()
    metrics: Dict[str, Any] = {}
    for name in ('cpu_total_pct', 'memory_used_pct', 'disk_read_bytes_per_s', 'disk_write_bytes_per_s', 'disk_util_pct', 'gpu_util_pct', 'gpu_memory_util_pct'):
        metrics[name] = normalize_metric(_safe_collect(name, collector_map.get(name), None), name=name)
    process_count = _safe_collect('process_count', collector_map.get('process_count'), 'count')
    metrics['process_count'] = normalize_metric(process_count, name='process_count')
    actual_end = _finite('actual_end_t_s', monotonic_now())
    actual_perf_end = _finite('actual_perf_end_s', perf_now())

    cpu = metrics['cpu_total_pct']
    normalized_cpu_pct: Optional[float] = None
    if (not missing) and cpu['status'] == 'OK' and cpu['value'] is not None:
        normalized_cpu_pct = float(cpu['value'])

    rec: Dict[str, Any] = {
        'sequence_index': int(sequence_index),
        'scheduled_t_s': float(scheduled_t_s),
        'actual_t_s': float(actual_start),
        'actual_start_t_s': float(actual_start),
        'actual_end_t_s': float(actual_end),
        'actual_perf_start_s': float(actual_perf_start),
        'actual_perf_end_s': float(actual_perf_end),
        'timestamp_utc': ts_utc,
        'tick_delta_s': float(actual_start - float(scheduled_t_s)),
        'abs_tick_delta_s': abs(float(actual_start - float(scheduled_t_s))),
        'overhead_s': float(actual_end - actual_start),
        'missing': bool(missing),
        'missing_reason': missing_reason,
        'collector_errors': sorted([k for k,v in metrics.items() if v.get('status') == 'ERROR']),
        'metrics': metrics,
        # evaluator-compat field: present/finite when sample is usable; None when unavailable/missing
        'normalized_cpu_pct': normalized_cpu_pct,
    }
    # evaluator compatibility: sustained_above_threshold requires normalized_cpu_pct present+finite.
    # For missing or cpu-unavailable/error samples, set to 0.0 but mark missing/evaluator_eligible=false
    # so callers do not feed them as valid tick-ok cpu samples.
    if rec['normalized_cpu_pct'] is None:
        rec['normalized_cpu_pct'] = 0.0
        rec['cpu_metric_usable'] = False
    else:
        rec['cpu_metric_usable'] = True
    rec['evaluator_reset_event'] = bool(
        rec['missing']
        or rec['metrics']['cpu_total_pct']['status'] != 'OK'
        or rec['abs_tick_delta_s'] > APPROVED_MAX_TICK_DELTA_S
    )
    rec['evaluator_eligible_sample'] = (not rec['evaluator_reset_event'])
    return rec

def sample_to_drift_input(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Map a monitoring record to run002_drift.sustained_above_threshold input.

    Preserves exact evaluator field names/meaning. Caller decides whether to
    include non-eligible samples; evaluator itself resets on missing/tick delta.
    """
    for k in ('scheduled_t_s','actual_t_s','normalized_cpu_pct'):
        if k not in rec:
            raise MonitoringError(f'missing drift field {k}')
    return {
        'scheduled_t_s': float(rec['scheduled_t_s']),
        'actual_t_s': float(rec['actual_t_s']),
        'normalized_cpu_pct': float(rec['normalized_cpu_pct']),
        'missing': bool(rec.get('missing', False)),
    }

def write_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + '\n')
            n += 1
    return n

def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')

def build_manifest(paths: Sequence[Path], base_dir: Path) -> str:
    lines = []
    for p in sorted(paths, key=lambda x: x.relative_to(base_dir).as_posix()):
        rel = p.relative_to(base_dir).as_posix()
        lines.append(f'{sha256_file(p)}  {rel}')
    return '\n'.join(lines) + ('\n' if lines else '')

def write_manifest(manifest_path: Path, files: Sequence[Path]) -> str:
    base = manifest_path.parent
    manifest = build_manifest(files, base)
    manifest_path.write_text(manifest, encoding='utf-8', newline='\n')
    return sha256_bytes(manifest.encode('utf-8'))

def assert_no_live_execution(*, execute_live_capture: bool, authorization_token: Optional[str]) -> None:
    """Default-deny guard for any live capture path."""
    if not execute_live_capture:
        raise MonitoringError('LIVE_CAPTURE_REFUSED: execute_live_capture=False (default deny)')
    # Even if requested, require explicit token; this task does not authorize live capture.
    if authorization_token != 'WORKSTREAM_C_LIVE_CAPTURE_AUTHORIZED_BY_EXPLICIT_PROTOCOL_OWNER_RECORD':
        raise MonitoringError('LIVE_CAPTURE_REFUSED: missing explicit live-capture authorization token')

def summarize_samples(records: Sequence[Dict[str, Any]], *, max_tick_delta_s: float = APPROVED_MAX_TICK_DELTA_S) -> Dict[str, Any]:
    if not records:
        return {'n': 0}
    tick = [float(r['abs_tick_delta_s']) for r in records if not r.get('missing')]
    overhead = [float(r['overhead_s']) for r in records if not r.get('missing')]
    missing = [r for r in records if r.get('missing')]
    reset = [r for r in records if r.get('evaluator_reset_event')]
    def pct(vals, p):
        if not vals: return None
        s=sorted(vals)
        if len(s)==1: return s[0]
        k=(len(s)-1)*(p/100.0); f=math.floor(k); c=math.ceil(k)
        if f==c: return s[int(k)]
        return s[f] + (s[c]-s[f])*(k-f)
    def stats(vals):
        if not vals: return None
        s=sorted(vals)
        mean=sum(s)/len(s)
        var=sum((x-mean)**2 for x in s)/len(s) if len(s)>1 else 0.0
        return {'n':len(s),'min':s[0],'max':s[-1],'mean':mean,'median':pct(s,50),'p95':pct(s,95),'p99':pct(s,99),'max_abs':max(abs(x) for x in s),'stddev':math.sqrt(var)}
    return {
        'n_scheduled': len(records),
        'n_missing': len(missing),
        'n_collected': len(records)-len(missing),
        'n_evaluator_reset_events': len(reset),
        'n_tick_exceedances_gt_max_tick_delta_s': sum(1 for r in records if (not r.get('missing')) and float(r['abs_tick_delta_s']) > max_tick_delta_s),
        'tick_abs_delta_s': stats(tick),
        'overhead_s': stats(overhead),
        'collector_error_count': sum(len(r.get('collector_errors',[])) for r in records),
    }


def classify_quiet_window(records, *, max_tick_delta_s=APPROVED_MAX_TICK_DELTA_S, calibration_pass):
    # Classify quiet-window evidence per approved delegated rules.
    # Evaluator-eligible PASS requires zero evaluator-reset events and calibration PASS.
    # Any evaluator-reset event => INCONCLUSIVE_FOR_SUSTAINED_EVALUATION.
    summary = summarize_samples(records, max_tick_delta_s=max_tick_delta_s)
    n = summary.get('n_scheduled', 0)
    reset_events = summary.get('n_evaluator_reset_events', 0)
    missing_clock = sum(1 for r in records if r.get('missing') or r.get('actual_t_s') is None)
    tick_exceed = summary.get('n_tick_exceedances_gt_max_tick_delta_s', 0)
    gap_gt_5 = sum(1 for r in records if (not r.get('missing')) and float(r.get('abs_tick_delta_s', 0.0)) > 5.0)
    reasons = []
    if not calibration_pass:
        reasons.append('CALIBRATION_NOT_PASS')
    if gap_gt_5 > 0:
        reasons.append('GAP_GT_5S_INVALIDATED')
    if missing_clock > 0:
        reasons.append('MISSING_CLOCK_TIMESTAMP_OR_SAMPLE')
    if tick_exceed > 0:
        reasons.append('TICK_DELTA_EXCEEDS_APPROVED_MAX')
    if reset_events > 0 and 'EVALUATOR_RESET_EVENT' not in reasons:
        reasons.append('EVALUATOR_RESET_EVENT')
    if gap_gt_5 > 0:
        status = 'INVALIDATED'
    elif (not calibration_pass) or reset_events > 0 or missing_clock > 0 or tick_exceed > 0:
        status = 'INCONCLUSIVE_FOR_SUSTAINED_EVALUATION'
    elif n == 0:
        status = 'BLOCKED_INCONCLUSIVE'
        reasons.append('NO_SAMPLES')
    else:
        status = 'PASS_EVALUATOR_ELIGIBLE'
    return {
        'status': status,
        'evaluator_eligible': status == 'PASS_EVALUATOR_ELIGIBLE',
        'reasons': reasons,
        'summary': summary,
        'approved_max_tick_delta_s': max_tick_delta_s,
        'calibration_pass': bool(calibration_pass),
    }


def make_process_snapshot(*, timestamp_utc, monotonic_s, total_process_count, top_cpu, top_memory, collector_status='OK', error=None):
    if collector_status not in ('OK','UNAVAILABLE','ERROR'):
        raise MonitoringError('collector_status invalid')
    return {
        'timestamp_utc': timestamp_utc,
        'monotonic_s': _finite('monotonic_s', monotonic_s),
        'total_process_count': total_process_count,
        'top_cpu': top_cpu,
        'top_memory': top_memory,
        'collector_status': collector_status,
        'error': error,
        'limitation': '30s process snapshots cannot prove absence of short-lived activity between snapshots'
    }
