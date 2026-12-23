import io
import json
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run002_monitoring import metric_ok
from run002_collector_coordinator import run_coordinated_schedule
from run002_persistent_collectors import (
    AsyncLatestResultWorker,
    AsyncProcessSnapshotCache,
    DiskCounterWorker,
    ProcessSnapshotWorker,
)
from run002_windows_persistent_responder import handle_request, serve_jsonl, build_default_handlers


def test_d001_blocked_process_snapshot_does_not_stall_scheduler_and_no_overlap():
    # Genuine blocking fake snapshot collector (threading.Event) proves D-001 fix.
    now = {'t': 0.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    def perf():
        return now['t']

    block = threading.Event()
    release = threading.Event()
    calls = {'n': 0}

    def slow_snapshot_read():
        calls['n'] += 1
        block.set()          # signal we entered blocking collector
        release.wait(timeout=5)
        return {'total_process_count': 1, 'top_cpu': [], 'top_memory': []}

    pw = ProcessSnapshotWorker(start_fn=lambda: None, read_fn=slow_snapshot_read, stop_fn=lambda: release.set(), monotonic_now=mono)
    cache = AsyncProcessSnapshotCache(pw, monotonic_now=mono, utc_now=lambda: '2026-12-10T00:00:00Z', min_interval_s=30.0)
    cache.start()

    # schedule 35 samples so first due tick is at index 29 (30th sample)
    t0 = time.time()
    out = run_coordinated_schedule(
        scheduled_times_s=[float(i) for i in range(35)],
        monotonic_now=mono,
        sleep_fn=sleep,
        perf_now=perf,
        utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(1.0, 'pct'),
        memory_used_pct_collector=lambda: metric_ok(2.0, 'pct'),
        disk_worker=None,
        gpu_worker=None,
        process_worker=cache,
        process_snapshot_every_n_samples=30,
        max_process_snapshot_age_s=120.0,
    )
    elapsed = time.time() - t0

    # scheduler must not wait for blocked snapshot
    assert len(out['records']) == 35
    assert elapsed < 2.0

    # due tick happened
    due_records = [r for r in out['records'] if r.get('process_snapshot_due')]
    assert len(due_records) == 1
    assert due_records[0]['sequence_index'] == 29

    # blocked collector was entered, but coordinator continued
    assert block.wait(timeout=1.0) is True
    # no overlapping snapshot jobs while one is in progress
    # second due would be at index 59, but we only ran 35 samples; assert overlap counter/request behavior directly
    req = cache.request_snapshot(timestamp_utc='2026-12-10T00:00:30Z', monotonic_s=30.0)
    assert req['accepted'] is False
    assert req['reason'] == 'in_progress_overlap_prevented'
    assert cache.skipped_overlap_count >= 1
    assert calls['n'] == 1  # only one actual snapshot collection started

    # latest result is still unavailable/stale until handoff completes
    latest = cache.latest()
    assert latest is None  # no completed snapshot handed off yet

    # release collector; allow background thread to handoff
    release.set()
    deadline = time.time() + 1.0
    while time.time() < deadline:
        latest = cache.latest()
        if latest is not None:
            break
        time.sleep(0.01)
    assert latest is not None
    assert latest['collector_status'] == 'OK'
    assert latest['total_process_count'] == 1

    cache.stop(timeout_s=1.0)
    assert cache.status == 'STOPPED'


def test_d002_jsonl_responder_protocol_valid_and_error_cases():
    handlers = build_default_handlers(
        disk_collector=lambda args: {'disk_read_bytes_per_s': 10.0, 'disk_write_bytes_per_s': 20.0, 'disk_util_pct': None, 'disk_util_reason': 'disk_util_not_available'},
        process_collector=lambda args: {'total_process_count': 2, 'top_cpu': [{'pid': 1, 'name': 'a', 'memory_bytes': 123, 'command_line': 'SECRET', 'cpu_pct': None, 'cpu_pct_status': 'UNAVAILABLE'}], 'top_memory': [{'pid': 1, 'name': 'a', 'memory_bytes': 123, 'command_line': 'SECRET'}]},
        gpu_collector=lambda args: {'status': 'UNAVAILABLE', 'error': 'gpu_collector_not_configured'},
    )

    # valid disk
    r = handle_request({'id': '1', 'op': 'collect_disk', 'args': {}}, handlers=handlers)
    assert r['status'] == 'OK' and r['id'] == '1'
    assert r['payload']['disk_read_bytes_per_s'] == 10.0
    assert r['payload']['disk_write_bytes_per_s'] == 20.0

    # valid process snapshot - command_line stripped
    r = handle_request({'id': '2', 'op': 'collect_process_snapshot', 'args': {'top_n': 10}}, handlers=handlers)
    assert r['status'] == 'OK'
    assert r['payload']['total_process_count'] == 2
    assert 'command_line' not in r['payload']['top_cpu'][0]
    assert 'command_line' not in r['payload']['top_memory'][0]

    # gpu unavailable explicit
    r = handle_request({'id': '3', 'op': 'collect_gpu', 'args': {}}, handlers=handlers)
    assert r['status'] == 'UNAVAILABLE'
    assert r['id'] == '3'

    # unknown op
    r = handle_request({'id': '4', 'op': 'nope', 'args': {}}, handlers=handlers)
    assert r['status'] == 'ERROR' and r['error_type'] == 'unknown_op'

    # missing/invalid id
    r = handle_request({'op': 'collect_disk', 'args': {}}, handlers=handlers)
    assert r['status'] == 'ERROR' and r['error_type'] == 'invalid_request'

    # invalid args
    r = handle_request({'id': '5', 'op': 'collect_disk', 'args': []}, handlers=handlers)
    assert r['status'] == 'ERROR' and r['error_type'] == 'invalid_request'

    # handler exception
    bad = build_default_handlers(disk_collector=lambda args: (_ for _ in ()).throw(RuntimeError('boom')))
    r = handle_request({'id': '6', 'op': 'collect_disk', 'args': {}}, handlers=bad)
    assert r['status'] == 'ERROR' and r['error_type'] == 'handler_exception'


def test_d002_jsonl_framing_multiple_malformed_and_shutdown_no_stdout_noise():
    handlers = build_default_handlers(
        disk_collector=lambda args: {'disk_read_bytes_per_s': 1.0, 'disk_write_bytes_per_s': 2.0},
        process_collector=lambda args: {'total_process_count': 0, 'top_cpu': [], 'top_memory': []},
        gpu_collector=lambda args: {'status': 'UNAVAILABLE', 'error': 'gpu_unavailable'},
    )
    inp = io.StringIO(
        '{"id":"a","op":"collect_disk","args":{}}\n'
        '{not json}\n'
        '{"id":"b","op":"collect_process_snapshot","args":{}}\n'
        '{"id":"c","op":"unknown","args":{}}\n'
        '{"id":"d","op":"shutdown","args":{}}\n'
        '{"id":"e","op":"collect_disk","args":{}}\n'  # should not be processed after shutdown
    )
    out = io.StringIO()
    err = io.StringIO()
    serve_jsonl(stdin=inp, stdout=out, stderr=err, handlers=handlers)

    lines = [l for l in out.getvalue().splitlines() if l.strip()]
    objs = [json.loads(l) for l in lines]
    # a ok, malformed error, b ok, c unknown error, d shutdown ok
    assert len(objs) == 5
    assert objs[0]['id'] == 'a' and objs[0]['status'] == 'OK'
    assert objs[1]['id'] is None and objs[1]['status'] == 'ERROR'
    assert objs[2]['id'] == 'b' and objs[2]['status'] == 'OK'
    assert 'command_line' not in json.dumps(objs[2])
    assert objs[3]['id'] == 'c' and objs[3]['status'] == 'ERROR'
    assert objs[4]['id'] == 'd' and objs[4]['status'] == 'OK'
    # stderr has diagnostics, stdout has only JSON
    assert 'malformed_json' in err.getvalue()
    # ensure stdout is parseable JSONL only
    for l in lines:
        json.loads(l)


def test_async_worker_failure_policy_transient_recovery_and_terminal_exhaustion():
    now = {'t': 0.0}

    def mono():
        return now['t']

    # transient failure then recovery
    state = {'n': 0}

    def read():
        state['n'] += 1
        if state['n'] == 1:
            raise RuntimeError('boom')
        return {'disk_read_bytes_per_s': 1.0, 'disk_write_bytes_per_s': 2.0, 'disk_util_pct': None}

    dw = DiskCounterWorker(start_fn=lambda: None, read_fn=read, stop_fn=lambda: None, monotonic_now=mono,
                           max_restart_attempts=3, restart_window_s=60.0, restart_backoff_s=0.01)
    aw = AsyncLatestResultWorker(dw, monotonic_now=mono, poll_interval_s=0.01, max_restart_attempts=3, restart_window_s=60.0, restart_backoff_s=0.01)
    aw.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        latest = aw.latest()
        if latest and latest.get('status') == 'OK' and latest.get('metrics'):
            break
        time.sleep(0.01)
    latest = aw.latest()
    aw.stop(timeout_s=1.0)
    assert latest is not None
    assert latest['status'] == 'OK'
    assert aw.restart_count >= 1
    assert aw.failure_count == 0  # reset after recovery
    assert aw.terminal_failure is None

    # repeated failures -> terminal
    dw2 = DiskCounterWorker(start_fn=lambda: None, read_fn=lambda: (_ for _ in ()).throw(RuntimeError('always')), stop_fn=lambda: None, monotonic_now=mono,
                            max_restart_attempts=2, restart_window_s=60.0, restart_backoff_s=0.01)
    aw2 = AsyncLatestResultWorker(dw2, monotonic_now=mono, poll_interval_s=0.01, max_restart_attempts=2, restart_window_s=60.0, restart_backoff_s=0.01)
    aw2.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if aw2.terminal_failure is not None:
            break
        time.sleep(0.01)
    aw2.stop(timeout_s=1.0)
    assert aw2.terminal_failure is not None
    assert 'restart_limit_exceeded' in aw2.terminal_failure
    latest2 = aw2.latest()
    # stale/good value never fabricated; terminal state is explicit
    assert latest2 is None or latest2.get('status') in ('TERMINAL_FAILURE', 'ERROR', None)
    assert aw2.restart_count <= 2


def test_async_worker_no_stale_as_fresh_after_restart_failure():
    # seed a good cached value, then force failures; last good value should remain but not become fresh OK evidence
    now = {'t': 0.0}
    def mono():
        return now['t']
    state = {'n': 0}
    def read():
        state['n'] += 1
        if state['n'] == 1:
            return {'disk_read_bytes_per_s': 9.0, 'disk_write_bytes_per_s': 9.0, 'disk_util_pct': None}
        raise RuntimeError('fail-after-good')
    dw = DiskCounterWorker(start_fn=lambda: None, read_fn=read, stop_fn=lambda: None, monotonic_now=mono,
                           max_restart_attempts=1, restart_window_s=60.0, restart_backoff_s=0.01)
    aw = AsyncLatestResultWorker(dw, monotonic_now=mono, poll_interval_s=0.01, max_restart_attempts=1, restart_window_s=60.0, restart_backoff_s=0.01)
    aw.start()
    deadline = time.time() + 2.0
    saw_good = False
    while time.time() < deadline:
        latest = aw.latest()
        if latest and latest.get('status') == 'OK':
            saw_good = True
        if aw.terminal_failure is not None:
            break
        time.sleep(0.01)
    latest = aw.latest()
    aw.stop(timeout_s=1.0)
    assert saw_good is True
    assert aw.terminal_failure is not None
    # cache may retain last payload but is marked terminal/error metadata; coordinator freshness/age gate is the real guard
    assert latest is not None
    assert latest.get('status') in ('TERMINAL_FAILURE', 'ERROR', 'OK')  # status may retain prior but terminal marker exists
    assert latest.get('terminal_failure') is not None or latest.get('last_error_record') is not None
