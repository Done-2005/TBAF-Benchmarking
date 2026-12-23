"""Workstream C calibration helpers (delegated approval, bounded).

Computes per-run and aggregate calibration statistics and validates against the
explicitly approved thresholds. No live capture, no execution.

Approved binding (delegated): evaluator max_tick_delta_s = 0.100s.
Calibration PASS requires max abs scheduling error <= 0.100s and p95 <= 0.050s,
zero missing clock timestamps, zero tick-delta exceedances > approved binding.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence
import math

from run002_monitoring import APPROVED_MAX_TICK_DELTA_S, summarize_samples

class CalibrationError(ValueError):
    pass

APPROVED_CALIBRATION = {
    'runs_required': 3,
    'samples_per_run': 120,
    'interval_s': 1.0,
    'clock_resolution_target_s': 0.001,
    'cross_check_error_max_s_formula': 'max(0.005*delta_ref_s, 0.250s)',
    'cross_check_error_max_s_default_60s': 0.300,
    'overhead_p95_max_s': 0.200,
    'overhead_max_max_s': 0.500,
    'max_abs_tick_delta_s': APPROVED_MAX_TICK_DELTA_S,
    'p95_abs_tick_delta_s': 0.050,
    'missing_clock_timestamps_allowed': 0,
    'tick_exceedances_gt_binding_allowed': 0,
}

def _finite(name: str, v: Any) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
        raise CalibrationError(f'{name} must be finite number')
    return float(v)

def cross_check_error_s(delta_mono_s: float, delta_perf_s: float) -> float:
    dm = _finite('delta_mono_s', delta_mono_s)
    dp = _finite('delta_perf_s', delta_perf_s)
    return abs(dm - dp)

def cross_check_pass(delta_ref_s: float, delta_mono_s: float, delta_perf_s: float) -> Dict[str, Any]:
    ref = _finite('delta_ref_s', delta_ref_s)
    err = cross_check_error_s(delta_mono_s, delta_perf_s)
    limit = max(0.005 * ref, 0.250)
    return {'delta_ref_s': ref, 'delta_mono_s': float(delta_mono_s), 'delta_perf_s': float(delta_perf_s), 'error_s': err, 'limit_s': limit, 'pass': err <= limit}

def validate_run_records(records: Sequence[Dict[str, Any]], *, expected_samples: int = 120, max_tick_delta_s: float = APPROVED_MAX_TICK_DELTA_S) -> Dict[str, Any]:
    if len(records) != expected_samples:
        return {'status': 'FAIL', 'reason': f'expected_{expected_samples}_samples_got_{len(records)}'}
    missing_clock = 0
    exceed = 0
    for r in records:
        for k in ('scheduled_t_s','actual_t_s','actual_start_t_s','actual_end_t_s','abs_tick_delta_s','overhead_s'):
            if k not in r or r[k] is None or (isinstance(r[k], bool)) or not isinstance(r[k], (int,float)) or not math.isfinite(float(r[k])):
                missing_clock += 1
                break
        if (not r.get('missing', False)) and float(r.get('abs_tick_delta_s', float('inf'))) > max_tick_delta_s:
            exceed += 1
    summary = summarize_samples(records, max_tick_delta_s=max_tick_delta_s)
    tick = summary['tick_abs_delta_s'] or {}
    over = summary['overhead_s'] or {}
    p95_tick = tick.get('p95')
    max_tick = tick.get('max_abs')
    p95_over = over.get('p95')
    max_over = over.get('max')
    checks = {
        'missing_clock_timestamps_zero': missing_clock == 0,
        'tick_exceedances_zero': exceed == 0,
        'max_abs_tick_delta_s_le_binding': (max_tick is not None and max_tick <= max_tick_delta_s),
        'p95_abs_tick_delta_s_le_0_050s': (p95_tick is not None and p95_tick <= 0.050),
        'overhead_p95_le_0_200s': (p95_over is not None and p95_over <= 0.200),
        'overhead_max_le_0_500s': (max_over is not None and max_over <= 0.500),
        'no_missing_samples': summary['n_missing'] == 0,
    }
    status = 'PASS' if all(checks.values()) else 'FAIL'
    return {
        'status': status,
        'checks': checks,
        'missing_clock_timestamps': missing_clock,
        'tick_exceedances_gt_binding': exceed,
        'summary': summary,
        'approved_binding_max_tick_delta_s': max_tick_delta_s,
    }

def validate_calibration_runs(run_results: Sequence[Dict[str, Any]], *, min_runs: int = 3) -> Dict[str, Any]:
    if len(run_results) < min_runs:
        return {'status': 'INCONCLUSIVE', 'reason': f'requires_{min_runs}_runs_got_{len(run_results)}', 'runs': list(run_results)}
    failed = [i for i,r in enumerate(run_results) if r.get('status') != 'PASS']
    return {
        'status': 'PASS' if not failed else 'FAIL',
        'n_runs': len(run_results),
        'failed_run_indices': failed,
        'per_run_primary': list(run_results),
        'pooled_descriptive_only': 'NOT_COMPUTED_NO_RESCUE',
        'approved_thresholds': APPROVED_CALIBRATION,
    }
