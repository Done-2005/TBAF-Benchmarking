import json, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run002_monitoring import metric_ok, metric_unavailable, metric_error
from run002_persistent_collectors import DiskCounterWorker, ProcessSnapshotWorker, GpuCollectorWorker
from run002_collector_coordinator import collect_coordinated_sample, run_coordinated_schedule
from run002_drift import sustained_above_threshold
from run002_persistent_collectors import AsyncLatestResultWorker, AsyncProcessSnapshotCache


def test_disk_worker_cooked_success_and_separation():
    vals = iter([
        {'disk_read_bytes_per_s': 100.0, 'disk_write_bytes_per_s': 200.0, 'disk_util_pct': 10.0, 'disk_util_note':'derived_not_saturation'},
        {'disk_read_bytes_per_s': 150.0, 'disk_write_bytes_per_s': 250.0, 'disk_util_pct': 11.0, 'disk_util_note':'derived_not_saturation'},
    ])
    w = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: next(vals), stop_fn=lambda: None, monotonic_now=lambda: 1.0)
    w.start()
    a = w.collect()
    b = w.collect()
    assert a['disk_read_bytes_per_s'].status == 'OK' and a['disk_read_bytes_per_s'].value == 100.0
    assert a['disk_write_bytes_per_s'].status == 'OK' and a['disk_write_bytes_per_s'].value == 200.0
    assert a['disk_util_pct'].status == 'OK' and a['disk_util_pct'].error == 'derived_not_saturation'
    assert b['disk_read_bytes_per_s'].value == 150.0
    assert b['disk_write_bytes_per_s'].value == 250.0


def test_disk_worker_raw_cumulative_delta_and_init():
    t = {'v': 0.0}
    vals = iter([
        {'read_bytes_total': 1000.0, 'write_bytes_total': 2000.0, 'sample_monotonic_s': 0.0, 'disk_util_pct': 5.0},
        {'read_bytes_total': 1300.0, 'write_bytes_total': 2600.0, 'sample_monotonic_s': 1.0, 'disk_util_pct': 6.0},
    ])
    w = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: next(vals), stop_fn=lambda: None)
    w.start()
    a = w.collect()
    b = w.collect()
    assert a['disk_read_bytes_per_s'].status == 'UNAVAILABLE'
    assert 'initializing' in (a['disk_read_bytes_per_s'].error or '')
    assert b['disk_read_bytes_per_s'].status == 'OK'
    assert b['disk_read_bytes_per_s'].value == pytest.approx(300.0)
    assert b['disk_write_bytes_per_s'].value == pytest.approx(600.0)


def test_disk_counter_reset_rollover_and_missing_and_malformed():
    vals = iter([
        {'read_bytes_total': 1000.0, 'write_bytes_total': 2000.0, 'sample_monotonic_s': 0.0},
        {'read_bytes_total': 900.0, 'write_bytes_total': 1900.0, 'sample_monotonic_s': 1.0}, # reset
    ])
    w = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: next(vals), stop_fn=lambda: None)
    w.start(); w.collect(); r = w.collect()
    assert r['disk_read_bytes_per_s'].status == 'ERROR'
    assert 'rollover' in (r['disk_read_bytes_per_s'].error or '')
    # missing
    w2 = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: {'disk_read_bytes_per_s': None, 'disk_write_bytes_per_s': 1.0}, stop_fn=lambda: None)
    w2.start(); r2 = w2.collect()
    assert r2['disk_read_bytes_per_s'].status == 'UNAVAILABLE'
    # malformed
    w3 = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: [1,2,3], stop_fn=lambda: None)
    w3.start(); r3 = w3.collect()
    assert r3['disk_read_bytes_per_s'].status == 'ERROR'


def test_worker_timeout_restart_and_shutdown():
    state = {'n':0,'stopped':0}
    def start(): state['n'] += 1
    def read():
        raise TimeoutError('late')
    w = DiskCounterWorker(start_fn=start, read_fn=read, stop_fn=lambda: state.__setitem__('stopped', state['stopped']+1), monotonic_now=lambda: 0.0)
    w.start()
    r = w.read()
    assert r['status'] == 'ERROR'
    assert 'timeout' in r['error']
    w.restart()
    assert state['n'] == 2
    assert w.health.restarts == 1
    w.stop()
    assert state['stopped'] >= 1
    assert w.health.status in ('STOPPED','ERROR')


def test_process_snapshot_cadence_and_failure(monkeypatch):
    # 30s cadence => snapshots only on samples 30,60...
    now = {'t': 0.0}
    def mono(): return now['t']
    def sleep(dt): now['t'] += dt
    def perf(): return now['t']
    snap_calls = {'n':0}
    def read_snap():
        snap_calls['n'] += 1
        return {'total_process_count': 10, 'top_cpu':[{'pid':1,'name':'a','memory_bytes':100,'cpu_pct':None,'cpu_pct_status':'UNAVAILABLE'}], 'top_memory':[{'pid':1,'name':'a','memory_bytes':100,'cpu_pct':None,'cpu_pct_status':'UNAVAILABLE'}]}
    pw = ProcessSnapshotWorker(start_fn=lambda: None, read_fn=read_snap, stop_fn=lambda: None, monotonic_now=mono)
    cache = AsyncProcessSnapshotCache(pw, monotonic_now=mono, utc_now=lambda:'2026-12-10T00:00:00Z')
    cache.start()
    out = run_coordinated_schedule(
        scheduled_times_s=[float(i) for i in range(60)], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(5.0,'pct'), memory_used_pct_collector=lambda: metric_ok(50.0,'pct'),
        disk_worker=None, gpu_worker=None, process_worker=cache, process_snapshot_every_n_samples=30,
        max_process_snapshot_age_s=120.0,
    )
    deadline = __import__('time').time() + 1.0
    while __import__('time').time() < deadline and cache.completed_count < 1:
        __import__('time').sleep(0.01)
    cache.stop(timeout_s=1.0)
    due = [r for r in out['records'] if r['process_snapshot_due']]
    assert len(due) == 2
    assert due[0]['sequence_index'] == 29
    assert due[1]['sequence_index'] == 59
    assert cache.completed_count >= 1
    latest = cache.latest()
    assert latest is not None
    assert latest['collector_status'] == 'OK'
    assert latest['total_process_count'] == 10

def test_slow_optional_collector_does_not_block_scheduler_and_stale_not_reused():
    now = {'t': 100.0}
    def mono(): return now['t']
    def sleep(dt): now['t'] += dt
    def perf(): return now['t']
    # disk worker: produce a good reading but with an old success timestamp (stale) via async cache.
    dw = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: {'disk_read_bytes_per_s': 10.0, 'disk_write_bytes_per_s': 20.0, 'disk_util_pct': None}, stop_fn=lambda: None, monotonic_now=lambda: 0.0)
    dw.start(); dw.collect()  # last_success_monotonic_s becomes 0.0 (stale relative to t=100)
    disk_async = AsyncLatestResultWorker(dw, monotonic_now=lambda: 0.0, poll_interval_s=999)
    disk_async._latest = {'produced_monotonic_s': 0.0, 'metrics': dw.collect(), 'status': 'OK', 'worker_health': dw.health.to_dict()}  # stale cached result
    def slow_gpu():
        now['t'] += 0.5
        return {'gpu_util_pct': 1.0, 'gpu_memory_util_pct': 1.0, 'gpu_memory_used_bytes': 1.0, 'gpu_memory_total_bytes': 2.0}
    gw = GpuCollectorWorker(start_fn=lambda: None, read_fn=slow_gpu, stop_fn=lambda: None, monotonic_now=mono)
    gw.start()
    gpu_async = AsyncLatestResultWorker(gw, monotonic_now=mono, poll_interval_s=0.01)
    # no start: simulate unavailable/stale gpu cache path (non-blocking)
    out = run_coordinated_schedule(
        scheduled_times_s=[100.0,101.0,102.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(5.0,'pct'), memory_used_pct_collector=lambda: metric_ok(50.0,'pct'),
        disk_worker=disk_async, gpu_worker=gpu_async, process_worker=None, process_snapshot_every_n_samples=30,
    )
    recs = out['records']
    assert len(recs) == 3
    # stale disk data must not be reused as OK measurement
    assert recs[0]['metrics']['disk_read_bytes_per_s']['status'] == 'UNAVAILABLE'
    assert 'stale' in (recs[0]['metrics']['disk_read_bytes_per_s']['error'] or '')
    # schedule still produced samples
    assert recs[1]['scheduled_t_s'] == 101.0
    assert recs[2]['scheduled_t_s'] == 102.0

def test_evaluator_compatibility_after_optimization():
    now = {'t': 0.0}
    def mono(): return now['t']
    def sleep(dt): now['t'] += dt
    def perf(): return now['t']
    out = run_coordinated_schedule(
        scheduled_times_s=[0.0,1.0,2.0,3.0,4.0,5.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda:'2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(90.0,'pct'), memory_used_pct_collector=lambda: metric_ok(10.0,'pct'),
        disk_worker=None, gpu_worker=None, process_worker=None,
    )
    samples = [{'scheduled_t_s':r['scheduled_t_s'],'actual_t_s':r['actual_t_s'],'normalized_cpu_pct':r['normalized_cpu_pct'],'missing':r['missing']} for r in out['records']]
    drift = sustained_above_threshold(samples, threshold=80.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert drift['sustained_breach'] is True
    assert out['summary']['n_evaluator_reset_events'] == 0
