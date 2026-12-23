"""Collector coordinator for 1-second Workstream C monitoring (bounded).

Deterministic/synthetic-testable coordinator. No live periodic monitoring is started
by this module. Real backends must be injected; validation uses mocks.

Responsibilities:
- 1s monotonic schedule.
- In-process CPU/memory collectors (injected callables).
- Persistent disk worker (30s not needed; 1s cadence but non-blocking/staleness-aware).
- Process snapshot worker on 30s cadence only.
- GPU collector optional/bounded with explicit availability.
- Do not let slow optional collector silently block the entire 1s schedule.
- Preserve scheduled sample; record status/timing/lateness; do not reuse stale data.
- Distinguish scheduling error from consecutive-sample interval.
- Compatible with run002_drift.py sample shape.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence
import time

from run002_monitoring import (
    APPROVED_MAX_TICK_DELTA_S, MetricReading, metric_ok, metric_unavailable, metric_error,
    collect_sample, summarize_samples,
)
from run002_persistent_collectors import DiskCounterWorker, ProcessSnapshotWorker, GpuCollectorWorker, AsyncLatestResultWorker, AsyncProcessSnapshotCache

CollectorFn = Callable[[], MetricReading]


def _reading_or_unavailable(name: str, fn: Optional[CollectorFn], *, unit: Optional[str]=None) -> MetricReading:
    if fn is None:
        return metric_unavailable(f'{name}_not_configured', unit)
    try:
        r = fn()
        if not isinstance(r, MetricReading):
            return metric_error(f'{name}_invalid_return_type', unit)
        return r
    except Exception as e:
        return metric_error(f'{type(e).__name__}:{e}', unit)


def _is_fresh(sample_monotonic_s: float, produced_monotonic_s: Optional[float], max_age_s: float) -> bool:
    if produced_monotonic_s is None:
        return False
    age = sample_monotonic_s - produced_monotonic_s
    return age >= 0 and age <= max_age_s


def _timed_reading(name: str, fn: Optional[CollectorFn], *, unit: Optional[str], perf_now: Callable[[], float]):
    if fn is None:
        return metric_unavailable(f'{name}_not_configured', unit), 0.0
    t0 = perf_now()
    try:
        r = fn()
        dt_ms = (perf_now() - t0) * 1000.0
        if not isinstance(r, MetricReading):
            return metric_error(f'{name}_invalid_return_type', unit), dt_ms
        return r, dt_ms
    except Exception as e:
        dt_ms = (perf_now() - t0) * 1000.0
        return metric_error(f'{type(e).__name__}:{e}', unit), dt_ms


def collect_coordinated_sample(
    *,
    sequence_index: int,
    scheduled_t_s: float,
    monotonic_now: Callable[[], float],
    perf_now: Callable[[], float],
    utc_now: Callable[[], str],
    cpu_collector: Optional[CollectorFn],
    memory_used_pct_collector: Optional[CollectorFn],
    disk_worker: Optional[Any] = None,
    gpu_worker: Optional[Any] = None,
    process_worker: Optional[Any] = None,
    process_snapshot_every_n_samples: int = 30,
    max_cached_result_age_s: float = 0.2,
    max_collector_duration_s: float | None = None,
    max_disk_age_s: float = 2.0,
    max_gpu_age_s: float = 5.0,
    max_process_snapshot_age_s: float = 90.0,
) -> Dict[str, Any]:
    # Collect one 1-second sample. Optional workers are polled via latest-result cache only.
    # Non-blocking contract: this function never waits for disk/gpu/process snapshot worker I/O.
    # It reads latest cached worker result/health. If result is stale/missing/timed out by
    # freshness boundary, metric is UNAVAILABLE with explicit reason; stale data is never
    # returned as fresh OK.
    # max_cached_result_age_s: maximum acceptable cached-result age in seconds, measured at
    # sample time (monotonic sample time minus produced monotonic time). This is a freshness/age
    # bound, NOT an operation timeout. Operation timeouts are configured separately on workers.
    # max_collector_duration_s is accepted as a deprecated alias for max_cached_result_age_s.
    if max_collector_duration_s is not None:
        max_cached_result_age_s = float(max_collector_duration_s)
    t0 = monotonic_now()
    sample_perf_start = perf_now()
    # in-process fast collectors (measured)
    cpu, cpu_ms = _timed_reading('cpu_total_pct', cpu_collector, unit='pct', perf_now=perf_now)
    mem, mem_ms = _timed_reading('memory_used_pct', memory_used_pct_collector, unit='pct', perf_now=perf_now)
    per_coll = {
        'cpu_total_pct': {'duration_ms': float(cpu_ms), 'status': cpu.status, 'measured': True, 'source': 'in_process_callable_perf_counter'},
        'memory_used_pct': {'duration_ms': float(mem_ms), 'status': mem.status, 'measured': True, 'source': 'in_process_callable_perf_counter'},
    }

    # disk (persistent worker, non-blocking latest-result only)
    disk_read = metric_unavailable('disk_not_configured','bytes_per_s')
    disk_write = metric_unavailable('disk_not_configured','bytes_per_s')
    disk_util = metric_unavailable('disk_not_configured','pct')
    disk_meta: Dict[str, Any] = {'status': 'UNAVAILABLE', 'stale': None, 'duration_ms': 0.0, 'worker_health': None}
    if disk_worker is not None:
        latest = disk_worker.latest() if hasattr(disk_worker, 'latest') else None
        produced = (latest or {}).get('produced_monotonic_s', disk_worker.health.last_success_monotonic_s)
        age_s = None if produced is None else (t0 - float(produced))
        stale = not _is_fresh(t0, produced, min(max_disk_age_s, max_cached_result_age_s if max_cached_result_age_s > 0 else max_disk_age_s))
        if latest is None or stale:
            stale_reason = f'stale_or_unavailable_disk_data_age_s={age_s}'
            disk_read = metric_unavailable(stale_reason,'bytes_per_s')
            disk_write = metric_unavailable(stale_reason,'bytes_per_s')
            disk_util = metric_unavailable(stale_reason,'pct')
            disk_meta = {'status':'STALE_OR_UNAVAILABLE','stale':True,'age_s':age_s,'duration_ms':0.0,'measured':True,'worker_health':disk_worker.health.to_dict(),'produced_monotonic_s':produced}
            per_coll['disk_worker'] = {'duration_ms': 0.0, 'status': 'STALE_OR_UNAVAILABLE', 'measured': True, 'source':'latest_cache_nonblocking', 'age_s': age_s}
        else:
            d = latest.get('metrics') or {}
            disk_read = d.get('disk_read_bytes_per_s', metric_unavailable('disk_read_missing','bytes_per_s'))
            disk_write = d.get('disk_write_bytes_per_s', metric_unavailable('disk_write_missing','bytes_per_s'))
            disk_util = d.get('disk_util_pct', metric_unavailable('disk_util_missing','pct'))
            disk_meta = {'status':'OK','stale':False,'age_s':age_s,'duration_ms':0.0,'measured':True,'worker_health':disk_worker.health.to_dict(),'produced_monotonic_s':produced,'worker_last_duration_ms':disk_worker.health.last_duration_ms}
            per_coll['disk_worker'] = {'duration_ms': float(disk_worker.health.last_duration_ms or 0.0), 'status': 'OK_CACHED', 'measured': True, 'source':'latest_cache_nonblocking', 'age_s': age_s}
    else:
        per_coll['disk_worker'] = {'duration_ms': 0.0, 'status': 'UNAVAILABLE', 'measured': True, 'source':'not_configured'}

    # gpu optional (non-blocking latest-result only)
    gpu_util = metric_unavailable('gpu_not_configured','pct')
    gpu_mem = metric_unavailable('gpu_not_configured','pct')
    gpu_meta: Dict[str, Any] = {'status':'UNAVAILABLE','stale':None,'duration_ms':0.0,'worker_health':None}
    if gpu_worker is not None:
        latest = gpu_worker.latest() if hasattr(gpu_worker, 'latest') else None
        produced = (latest or {}).get('produced_monotonic_s', gpu_worker.health.last_success_monotonic_s)
        age_s = None if produced is None else (t0 - float(produced))
        stale = not _is_fresh(t0, produced, min(max_gpu_age_s, max_cached_result_age_s if max_cached_result_age_s > 0 else max_gpu_age_s))
        if latest is None or stale:
            stale_reason = f'stale_or_unavailable_gpu_data_age_s={age_s}'
            gpu_util = metric_unavailable(stale_reason,'pct')
            gpu_mem = metric_unavailable(stale_reason,'pct')
            gpu_meta = {'status':'STALE_OR_UNAVAILABLE','stale':True,'age_s':age_s,'duration_ms':0.0,'measured':True,'worker_health':gpu_worker.health.to_dict(),'produced_monotonic_s':produced}
            per_coll['gpu_worker'] = {'duration_ms': 0.0, 'status': 'STALE_OR_UNAVAILABLE', 'measured': True, 'source':'latest_cache_nonblocking', 'age_s': age_s}
        else:
            g = latest.get('metrics') or {}
            gpu_util = g.get('gpu_util_pct', metric_unavailable('gpu_util_missing','pct'))
            gpu_mem = g.get('gpu_memory_util_pct', metric_unavailable('gpu_mem_missing','pct'))
            gpu_meta = {'status':'OK','stale':False,'age_s':age_s,'duration_ms':0.0,'measured':True,'worker_health':gpu_worker.health.to_dict(),'produced_monotonic_s':produced,'worker_last_duration_ms':gpu_worker.health.last_duration_ms}
            per_coll['gpu_worker'] = {'duration_ms': float(gpu_worker.health.last_duration_ms or 0.0), 'status': 'OK_CACHED', 'measured': True, 'source':'latest_cache_nonblocking', 'age_s': age_s}
    else:
        per_coll['gpu_worker'] = {'duration_ms': 0.0, 'status': 'UNAVAILABLE', 'measured': True, 'source':'not_configured'}

    collector_map = {
        'cpu_total_pct': lambda: cpu,
        'memory_used_pct': lambda: mem,
        'disk_read_bytes_per_s': lambda: disk_read,
        'disk_write_bytes_per_s': lambda: disk_write,
        'disk_util_pct': lambda: disk_util,
        'gpu_util_pct': lambda: gpu_util,
        'gpu_memory_util_pct': lambda: gpu_mem,
        'process_count': None,
    }
    rec = collect_sample(
        sequence_index=sequence_index,
        scheduled_t_s=scheduled_t_s,
        collector_map=collector_map,
        monotonic_now=monotonic_now,
        perf_now=perf_now,
        utc_now=utc_now,
        missing=False,
    )
    rec['per_collector_overhead'] = per_coll
    rec['disk_worker'] = disk_meta
    rec['gpu_worker'] = gpu_meta
    rec['sample_collection_duration_ms'] = (monotonic_now() - t0) * 1000.0
    rec['schedule_lateness_s'] = float(rec['actual_t_s']) - float(scheduled_t_s)
    rec['abs_schedule_error_s'] = abs(rec['schedule_lateness_s'])
    # preserve approved evaluator-reset semantics
    # preserve monitoring.py evaluator reset semantics (missing/cpu not OK/tick delta)
    rec['evaluator_reset_event'] = bool(
        rec.get('missing')
        or rec.get('metrics', {}).get('cpu_total_pct', {}).get('status') != 'OK'
        or rec['abs_tick_delta_s'] > APPROVED_MAX_TICK_DELTA_S
    )
    rec['evaluator_eligible_sample'] = not rec['evaluator_reset_event']

    # process snapshot (non-blocking): request snapshot on due tick, read latest cache only.
    snapshot = None
    process_meta: Dict[str, Any] = {'status': 'NOT_CONFIGURED', 'due': False, 'stale': None, 'age_s': None}
    due = process_worker is not None and process_snapshot_every_n_samples > 0 and ((sequence_index + 1) % process_snapshot_every_n_samples == 0)
    if process_worker is not None:
        if due and hasattr(process_worker, 'request_snapshot'):
            # handoff: request only; never wait for completion on 1s path.
            req = process_worker.request_snapshot(timestamp_utc=rec['timestamp_utc'], monotonic_s=float(rec['actual_t_s']))
            process_meta['request'] = req
        latest_snap = process_worker.latest() if hasattr(process_worker, 'latest') else None
        produced = (latest_snap or {}).get('produced_monotonic_s')
        age_s = None if produced is None else (t0 - float(produced))
        stale = (latest_snap is None) or (not _is_fresh(t0, produced, max_process_snapshot_age_s))
        status = 'NO_RESULT_YET' if latest_snap is None else (latest_snap.get('collector_status') or latest_snap.get('status') or 'UNKNOWN')
        if stale and latest_snap is not None:
            status = f'STALE_{status}'
        process_meta = {
            **process_meta,
            'status': status,
            'due': bool(due),
            'stale': stale,
            'age_s': age_s,
            'produced_monotonic_s': produced,
            'worker_health': process_worker.health.to_dict() if hasattr(process_worker, 'health') else None,
            'in_progress': bool(getattr(process_worker, 'in_progress', False)),
        }
        # expose latest snapshot record for observability, but never as a fresh synchronous result
        # when stale/unavailable; caller can distinguish via status/stale/age.
        snapshot = latest_snap
        rec['process_snapshot_latest'] = latest_snap
    else:
        rec['process_snapshot_latest'] = None
    rec['process_snapshot_due'] = bool(due)
    rec['process_snapshot_meta'] = process_meta
    per_coll['process_snapshot_worker'] = {
        'duration_ms': 0.0, 'status': process_meta.get('status'), 'measured': True,
        'source': 'async_cache_nonblocking', 'age_s': process_meta.get('age_s'), 'due': bool(due),
    }
    return {'record': rec, 'process_snapshot': snapshot if (due and snapshot is not None and not process_meta.get('stale')) else None}


def run_coordinated_schedule(
    *,
    scheduled_times_s: Sequence[float],
    monotonic_now: Callable[[], float],
    sleep_fn: Callable[[float], None],
    perf_now: Callable[[], float],
    utc_now: Callable[[], str],
    cpu_collector: Optional[CollectorFn],
    memory_used_pct_collector: Optional[CollectorFn],
    disk_worker: Optional[Any] = None,
    gpu_worker: Optional[Any] = None,
    process_worker: Optional[Any] = None,
    process_snapshot_every_n_samples: int = 30,
    max_cached_result_age_s: float = 0.2,
    max_collector_duration_s: float | None = None,
    max_disk_age_s: float = 2.0,
    max_gpu_age_s: float = 5.0,
    max_process_snapshot_age_s: float = 90.0,
) -> Dict[str, Any]:
    records=[]
    snapshots=[]
    for i, sched in enumerate(scheduled_times_s):
        now = float(monotonic_now())
        delay = float(sched) - now
        if delay > 0:
            sleep_fn(delay)
        out = collect_coordinated_sample(
            sequence_index=i,
            scheduled_t_s=float(sched),
            monotonic_now=monotonic_now,
            perf_now=perf_now,
            utc_now=utc_now,
            cpu_collector=cpu_collector,
            memory_used_pct_collector=memory_used_pct_collector,
            disk_worker=disk_worker,
            gpu_worker=gpu_worker,
            process_worker=process_worker,
            process_snapshot_every_n_samples=process_snapshot_every_n_samples,
            max_cached_result_age_s=max_cached_result_age_s,
            max_collector_duration_s=max_collector_duration_s,
            max_disk_age_s=max_disk_age_s,
            max_gpu_age_s=max_gpu_age_s,
            max_process_snapshot_age_s=max_process_snapshot_age_s,
        )
        records.append(out['record'])
        if out['process_snapshot'] is not None:
            snapshots.append(out['process_snapshot'])
    return {
        'records': records,
        'process_snapshots': snapshots,
        'summary': summarize_samples(records, max_tick_delta_s=APPROVED_MAX_TICK_DELTA_S),
    }
