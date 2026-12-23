import json, sys, threading, time
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run002_monitoring import metric_ok, metric_unavailable
from run002_persistent_collectors import (
    PersistentJsonlSubprocessSession, SessionProtocolError, PersistentWorker,
    AsyncLatestResultWorker, DiskCounterWorker, ProcessSnapshotWorker,
)
from run002_collector_coordinator import run_coordinated_schedule
from run002_drift import sustained_above_threshold


class FakeStdout:
    def __init__(self, lines=None, hang=False):
        self.lines = list(lines or [])
        self.i = 0
        self.hang = hang

    def readline(self):
        if self.hang:
            time.sleep(10)
            return ''
        if self.i < len(self.lines):
            v = self.lines[self.i]
            self.i += 1
            return v
        time.sleep(0.02)
        return ''


class FakeStderr:
    def __init__(self, lines=None):
        self.lines = list(lines or [])
        self.i = 0

    def readline(self):
        if self.i < len(self.lines):
            v = self.lines[self.i]
            self.i += 1
            return v
        return ''


class FakeStdin:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, s):
        self.writes.append(s)

    def flush(self):
        return None

    def close(self):
        self.closed = True


class FakePopenProc:
    def __init__(self, stdout_lines=None, stderr_lines=None, hang_stdout=False, rc=None):
        self.stdin = FakeStdin()
        self.stdout = FakeStdout(stdout_lines or [], hang=hang_stdout)
        self.stderr = FakeStderr(stderr_lines or [])
        self._rc = rc
        self.killed = False
        self.terminated = False

    def poll(self):
        return self._rc

    def kill(self):
        self.killed = True
        self._rc = -9

    def terminate(self):
        self.terminated = True
        self._rc = -15


def test_session_framing_partial_multiple_and_ignores_unrelated_id():
    # Echo proc: emits an unrelated JSON line then the matching response; supports multiple requests.
    class EchoProc:
        def __init__(self):
            self.stdin = self
            self.stdout = self
            self.stderr = FakeStderr([])
            self._rc = None
            self._buf = ''
            self._out = []
            self.killed = False
            self.terminated = False

        def write(self, s):
            self._buf += s

        def flush(self):
            while '\n' in self._buf:
                line, self._buf = self._buf.split('\n', 1)
                if not line:
                    continue
                obj = json.loads(line)
                # unrelated/stale message first (must be ignored by request())
                self._out.append(json.dumps({"id": "other", "status": "OK", "payload": {"ignored": True}}) + '\n')
                self._out.append(json.dumps({"id": obj['id'], "status": "OK", "payload": {"echo": obj['op'], "args": obj.get('args')}}) + '\n')

        def readline(self):
            if self._out:
                return self._out.pop(0)
            if self._rc is not None:
                return ''
            time.sleep(0.05)
            return '\n'

        def poll(self):
            return self._rc

        def kill(self):
            self.killed = True
            self._rc = -9

        def terminate(self):
            self.terminated = True
            self._rc = -15

        def close(self):
            return None

    sess = PersistentJsonlSubprocessSession(popen_factory=lambda cmd: EchoProc(), max_read_s=1.0, max_stop_s=1.0,
                                            max_restart_attempts=3, restart_backoff_s=0.01)
    sess.start()
    r1 = sess.request('collect_disk', {'a': 1})
    r2 = sess.request('collect_disk', {'a': 2})
    assert r1['status'] == 'OK' and r1['payload']['echo'] == 'collect_disk'
    assert r2['status'] == 'OK' and r2['payload']['echo'] == 'collect_disk'
    assert r1['id'] != r2['id']
    sess.stop()


def test_session_malformed_json_and_child_exit_fail_explicitly():
    proc = FakePopenProc(stdout_lines=['{not json}\n'], stderr_lines=['bad\n'])
    sess = PersistentJsonlSubprocessSession(popen_factory=lambda cmd: proc, max_read_s=0.5, max_stop_s=0.5, restart_backoff_s=0.01)
    sess.start()
    with pytest.raises(SessionProtocolError):
        sess.request('collect_disk')
    assert 'malformed_json' in (sess.last_error or '')
    sess.stop()

    class ExitProc(FakePopenProc):
        def __init__(self):
            super().__init__(stdout_lines=[], stderr_lines=[])
            self._rc = 1

    sess2 = PersistentJsonlSubprocessSession(popen_factory=lambda cmd: ExitProc(), max_read_s=0.2, max_stop_s=0.2, restart_backoff_s=0.01)
    sess2.start()
    with pytest.raises((SessionProtocolError, TimeoutError)):
        sess2.request('collect_disk')
    sess2.stop()


def test_read_timeout_and_stop_timeout_enforced():
    hang = FakePopenProc(stdout_lines=[], hang_stdout=True)
    sess = PersistentJsonlSubprocessSession(popen_factory=lambda cmd: hang, max_read_s=0.05, max_stop_s=0.1, restart_backoff_s=0.01)
    sess.start()
    t0 = time.time()
    with pytest.raises(TimeoutError):
        sess.request('collect_disk')
    assert time.time() - t0 < 1.0
    sess.stop(timeout_s=0.1)

    def start():
        return None

    def read():
        return {'x': 1}

    def stop():
        time.sleep(10)

    w = PersistentWorker('t', start_fn=start, read_fn=read, stop_fn=stop, monotonic_now=time.monotonic, max_stop_duration_s=0.05)
    w.start()
    t0 = time.time()
    w.stop()
    dt = time.time() - t0
    assert dt < 1.0
    assert w.health.status in ('ERROR', 'STOPPED')


def test_restart_backoff_and_exhaustion():
    attempts = {'n': 0}

    def start():
        attempts['n'] += 1

    def read():
        raise RuntimeError('boom')

    def stop():
        return None

    w = PersistentWorker('r', start_fn=start, read_fn=read, stop_fn=stop, monotonic_now=time.monotonic,
                         max_read_duration_s=0.1, max_stop_duration_s=0.1, max_restart_attempts=2, restart_backoff_s=0.01, restart_window_s=60.0)
    w.start()
    w.read()
    w.restart()
    w.restart()
    with pytest.raises(RuntimeError):
        w.restart()
    assert w.terminal_failure is not None
    assert 'restart_limit_exceeded' in w.terminal_failure
    assert w.health.restarts == 2


def test_no_stale_measurement_becomes_fresh_ok():
    now = {'t': 100.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    def perf():
        return now['t']

    dw = DiskCounterWorker(start_fn=lambda: None,
                           read_fn=lambda: {'disk_read_bytes_per_s': 10.0, 'disk_write_bytes_per_s': 20.0, 'disk_util_pct': None},
                           stop_fn=lambda: None, monotonic_now=lambda: 0.0)
    dw.start()
    dw.collect()  # last success at 0.0
    asyncw = AsyncLatestResultWorker(dw, monotonic_now=lambda: 0.0, poll_interval_s=999)
    # do not start async loop; fabricate stale cache entry
    asyncw._latest = {'produced_monotonic_s': 0.0, 'metrics': dw.collect(), 'status': 'OK', 'worker_health': dw.health.to_dict()}

    out = run_coordinated_schedule(
        scheduled_times_s=[100.0, 101.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(5.0, 'pct'), memory_used_pct_collector=lambda: metric_ok(50.0, 'pct'),
        disk_worker=asyncw, gpu_worker=None, process_worker=None, process_snapshot_every_n_samples=30)
    for rec in out['records']:
        assert rec['metrics']['disk_read_bytes_per_s']['status'] == 'UNAVAILABLE'
        assert 'stale' in (rec['metrics']['disk_read_bytes_per_s']['error'] or '')


def test_blocked_optional_collector_does_not_stall_scheduler():
    # genuinely blocking fake collector in background worker; scheduler reads cache only
    block = threading.Event()

    def slow_read():
        block.wait(timeout=5)
        return {'disk_read_bytes_per_s': 1.0, 'disk_write_bytes_per_s': 2.0, 'disk_util_pct': None}

    dw = DiskCounterWorker(start_fn=lambda: None, read_fn=slow_read, stop_fn=lambda: block.set(), monotonic_now=time.monotonic,
                           max_read_duration_s=10.0)
    asyncw = AsyncLatestResultWorker(dw, monotonic_now=time.monotonic, poll_interval_s=0.05)
    asyncw.start()
    time.sleep(0.1)  # allow worker thread to enter blocking read

    now = {'t': 0.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    def perf():
        return now['t']

    t0 = time.time()
    out = run_coordinated_schedule(
        scheduled_times_s=[0.0, 1.0, 2.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(1.0, 'pct'), memory_used_pct_collector=lambda: metric_ok(2.0, 'pct'),
        disk_worker=asyncw, gpu_worker=None, process_worker=None, process_snapshot_every_n_samples=30)
    elapsed = time.time() - t0
    asyncw.stop(timeout_s=0.5)
    block.set()

    assert len(out['records']) == 3
    assert elapsed < 2.0  # scheduler not stalled by blocked background read
    assert out['records'][0]['metrics']['disk_read_bytes_per_s']['status'] in ('UNAVAILABLE', 'ERROR')


def test_process_snapshot_30s_cadence_and_minimization():
    from run002_persistent_collectors import AsyncProcessSnapshotCache
    now = {'t': 0.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    def perf():
        return now['t']

    pw = ProcessSnapshotWorker(start_fn=lambda: None,
                               read_fn=lambda: {'total_process_count': 1,
                                                'top_cpu': [{'pid': 1, 'name': 'x', 'memory_bytes': 1, 'command_line': 'SECRET'}],
                                                'top_memory': []},
                               stop_fn=lambda: None)
    cache = AsyncProcessSnapshotCache(pw, monotonic_now=mono, utc_now=lambda: '2026-12-10T00:00:00Z')
    cache.start()
    out = run_coordinated_schedule(
        scheduled_times_s=[float(i) for i in range(60)], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_ok(1.0, 'pct'), memory_used_pct_collector=lambda: metric_ok(2.0, 'pct'),
        disk_worker=None, gpu_worker=None, process_worker=cache, process_snapshot_every_n_samples=30,
        max_process_snapshot_age_s=120.0)
    # allow async worker to complete requested snapshot (real thread, fake schedule clock)
    deadline = __import__('time').time() + 1.0
    while __import__('time').time() < deadline and cache.completed_count < 1:
        __import__('time').sleep(0.01)
    cache.stop(timeout_s=1.0)
    # due ticks happened at 30 and 60 samples (indices 29,59)
    due = [r for r in out['records'] if r['process_snapshot_due']]
    assert len(due) == 2
    latest = cache.latest()
    assert latest is not None
    assert latest['collector_status'] == 'OK'
    for row in latest.get('top_cpu', []):
        assert 'command_line' not in row


def test_cpu_memory_durations_measured_not_hardcoded():
    now = {'t': 0.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    perf_state = {'t': 0.0}

    def perf():
        perf_state['t'] += 0.005
        return perf_state['t']

    def cpu():
        perf_state['t'] += 0.001
        return metric_ok(1.0, 'pct')

    def mem():
        return metric_ok(2.0, 'pct')

    out = run_coordinated_schedule(
        scheduled_times_s=[0.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=cpu, memory_used_pct_collector=mem, disk_worker=None, gpu_worker=None, process_worker=None)
    rec = out['records'][0]
    assert rec['per_collector_overhead']['cpu_total_pct']['measured'] is True
    assert rec['per_collector_overhead']['cpu_total_pct']['duration_ms'] > 0.0
    assert rec['per_collector_overhead']['memory_used_pct']['measured'] is True
    assert rec['per_collector_overhead']['memory_used_pct']['duration_ms'] >= 0.0


def test_missing_metrics_not_coerced_to_zero_and_evaluator_compat():
    now = {'t': 0.0}

    def mono():
        return now['t']

    def sleep(dt):
        now['t'] += dt

    def perf():
        return now['t']

    out = run_coordinated_schedule(
        scheduled_times_s=[0.0, 1.0, 2.0, 3.0, 4.0], monotonic_now=mono, sleep_fn=sleep, perf_now=perf, utc_now=lambda: '2026-12-10T00:00:00Z',
        cpu_collector=lambda: metric_unavailable('no_cpu', 'pct'), memory_used_pct_collector=lambda: metric_ok(1.0, 'pct'),
        disk_worker=None, gpu_worker=None, process_worker=None)
    for rec in out['records']:
        assert rec['metrics']['cpu_total_pct']['status'] == 'UNAVAILABLE'
        assert rec['metrics']['cpu_total_pct']['value'] is None
        assert rec['evaluator_reset_event'] is True
    samples = [{'scheduled_t_s': r['scheduled_t_s'], 'actual_t_s': r['actual_t_s'], 'normalized_cpu_pct': r['normalized_cpu_pct'], 'missing': r['missing']} for r in out['records']]
    drift = sustained_above_threshold(samples, threshold=80.0, required_consecutive=5, max_tick_delta_s=0.1)
    assert drift['sustained_breach'] is False
