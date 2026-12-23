"""Persistent/bounded collector workers for Workstream C (bounded implementation).

No live periodic monitoring is started by importing this module. All workers use
injected sources/clocks for deterministic synthetic tests. Real OS backends are
adapter-shaped but not executed during validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import json
import queue
import subprocess
import threading
import time
import uuid

from run002_monitoring import MetricReading, metric_ok, metric_unavailable, metric_error, _finite


class SessionProtocolError(RuntimeError):
    pass


class PersistentJsonlSubprocessSession:
    """Bounded persistent JSONL subprocess/session abstraction.

    Protocol (newline-delimited JSON):
      request:  {"id":"<uuid>","op":"collect","args":{...}}
      response: {"id":"<uuid>","status":"OK","payload":{...}}
                {"id":"<uuid>","status":"ERROR","error":"..."}

    - persistent child process / injected fake process; no per-sample process creation by this class
    - handles partial reads/buffering/multiple messages/malformed JSON/unexpected EOF/child exit/stderr
    - enforces bounded read/request timeout and bounded shutdown
    - never returns stale cached response as fresh success for a request id
    - deterministic cleanup
    """

    def __init__(self, *, command: Optional[List[str]] = None, popen_factory: Optional[Callable[..., Any]] = None,
                 monotonic_now: Callable[[], float] = time.monotonic, max_read_s: float = 2.0, max_stop_s: float = 2.0,
                 max_restart_attempts: int = 3, restart_backoff_s: float = 0.25, restart_window_s: float = 60.0,
                 name: str = 'jsonl_session'):
        self.command = command or ['powershell', '-NoProfile', '-NonInteractive', '-Command', '-']
        self._popen_factory = popen_factory
        self._mono = monotonic_now
        self.max_read_s = float(max_read_s)
        self.max_stop_s = float(max_stop_s)
        self.max_restart_attempts = int(max_restart_attempts)
        self.restart_backoff_s = float(restart_backoff_s)
        self.restart_window_s = float(restart_window_s)
        self.name = name
        self.proc = None
        self._stdout_queue: "queue.Queue[Any]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.started = False
        self.restart_count = 0
        self.restart_timestamps: List[float] = []
        self.last_error: Optional[str] = None
        self.stderr_lines: List[str] = []
        self.start_count = 0

    def _default_popen(self, command):
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    def start(self) -> None:
        if self.started:
            return
        factory = self._popen_factory or self._default_popen
        self.proc = factory(self.command)
        self._stop_event = threading.Event()
        self._stdout_queue = queue.Queue()
        self.stderr_lines = []
        self._reader_thread = threading.Thread(target=self._reader_loop, name=f'{self.name}-stdout', daemon=True)
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(target=self._stderr_loop, name=f'{self.name}-stderr', daemon=True)
        self._stderr_thread.start()
        self.started = True
        self.start_count += 1
        self.last_error = None

    def _reader_loop(self) -> None:
        try:
            stdout = getattr(self.proc, 'stdout', None)
            if stdout is None:
                self._stdout_queue.put(('error', 'missing_stdout'))
                return
            for line in iter(stdout.readline, ''):
                if self._stop_event.is_set():
                    break
                line = line.rstrip('\n').rstrip('\r')
                if line == '':
                    continue
                try:
                    obj = json.loads(line)
                    self._stdout_queue.put(('msg', obj))
                except Exception as e:
                    self._stdout_queue.put(('error', f'malformed_json:{e}'))
            self._stdout_queue.put(('eof', 'stdout_eof'))
        except Exception as e:
            self._stdout_queue.put(('error', f'reader_exception:{type(e).__name__}:{e}'))

    def _stderr_loop(self) -> None:
        try:
            stderr = getattr(self.proc, 'stderr', None)
            if stderr is None:
                return
            for line in iter(stderr.readline, ''):
                if self._stop_event.is_set():
                    break
                s = line.rstrip('\n').rstrip('\r')
                if s:
                    self.stderr_lines.append(s[:500])
                    if len(self.stderr_lines) > 200:
                        self.stderr_lines = self.stderr_lines[-200:]
        except Exception:
            pass

    def _check_child_alive(self) -> None:
        if self.proc is None:
            raise SessionProtocolError('process_not_started')
        poll = getattr(self.proc, 'poll', None)
        if poll is not None:
            rc = poll()
            if rc is not None:
                raise SessionProtocolError(f'child_exited:{rc}')

    def request(self, op: str, args: Optional[Dict[str, Any]] = None, *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        if not self.started or self.proc is None:
            raise SessionProtocolError('session_not_started')
        self._check_child_alive()
        timeout = self.max_read_s if timeout_s is None else float(timeout_s)
        req_id = str(uuid.uuid4())
        msg = {'id': req_id, 'op': op, 'args': args or {}}
        line = json.dumps(msg, separators=(',', ':'), ensure_ascii=False) + '\n'
        stdin = getattr(self.proc, 'stdin', None)
        if stdin is None:
            raise SessionProtocolError('missing_stdin')
        try:
            stdin.write(line)
            stdin.flush()
        except Exception as e:
            self.last_error = f'write_failed:{type(e).__name__}:{e}'
            raise SessionProtocolError(self.last_error)
        deadline = self._mono() + timeout
        while True:
            remaining = deadline - self._mono()
            if remaining <= 0:
                self.last_error = f'read_timeout:{timeout}s'
                raise TimeoutError(self.last_error)
            try:
                kind, payload = self._stdout_queue.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                poll = getattr(self.proc, 'poll', None)
                if poll is not None and poll() is not None:
                    self.last_error = f'child_exited:{poll()}'
                    raise SessionProtocolError(self.last_error)
                continue
            if kind == 'msg':
                if not isinstance(payload, dict):
                    self.last_error = 'invalid_response_not_object'
                    raise SessionProtocolError(self.last_error)
                if payload.get('id') != req_id:
                    continue  # stale/unrelated response; never treat as fresh success
                if 'status' not in payload:
                    self.last_error = 'invalid_response_missing_status'
                    raise SessionProtocolError(self.last_error)
                return payload
            if kind == 'eof':
                self.last_error = 'unexpected_eof'
                raise SessionProtocolError(self.last_error)
            if kind == 'error':
                self.last_error = str(payload)
                raise SessionProtocolError(self.last_error)

    def stop(self, *, timeout_s: Optional[float] = None) -> None:
        timeout = self.max_stop_s if timeout_s is None else float(timeout_s)
        self._stop_event.set()
        proc = self.proc
        self.started = False
        if proc is None:
            return
        try:
            stdin = getattr(proc, 'stdin', None)
            if stdin:
                try:
                    stdin.close()
                except Exception:
                    pass
        except Exception:
            pass
        t0 = self._mono()
        poll = getattr(proc, 'poll', None)
        while True:
            rc = poll() if poll is not None else 0
            if rc is not None:
                break
            if self._mono() - t0 > timeout:
                for meth in ('kill', 'terminate'):
                    fn = getattr(proc, meth, None)
                    if fn:
                        try:
                            fn()
                        except Exception:
                            pass
                break
            time.sleep(0.01)
        for t in (self._reader_thread, self._stderr_thread):
            if t is not None:
                t.join(timeout=max(0.0, timeout - (self._mono() - t0)))
        for stream_name in ('stdout', 'stderr'):
            sobj = getattr(proc, stream_name, None)
            if sobj:
                try:
                    sobj.close()
                except Exception:
                    pass
        self.proc = None

    def restart(self, *, reason: str = 'restart') -> None:
        now = self._mono()
        self.restart_timestamps = [t for t in self.restart_timestamps if now - t <= self.restart_window_s]
        if len(self.restart_timestamps) >= self.max_restart_attempts:
            self.last_error = f'restart_limit_exceeded:{self.max_restart_attempts}/{self.restart_window_s}s'
            raise SessionProtocolError(self.last_error)
        self.restart_timestamps.append(now)
        self.restart_count += 1
        backoff = min(self.restart_backoff_s * (2 ** max(0, len(self.restart_timestamps) - 1)), 5.0)
        try:
            self.stop(timeout_s=self.max_stop_s)
        except Exception:
            pass
        if backoff > 0:
            time.sleep(min(backoff, 0.01) if self._popen_factory is not None else backoff)
        self.start()
        self.last_error = None


@dataclass
class CollectorHealth:
    name: str
    status: str = 'NOT_STARTED'  # NOT_STARTED|OK|UNAVAILABLE|ERROR|STOPPED
    restarts: int = 0
    last_success_monotonic_s: Optional[float] = None
    last_error: Optional[str] = None
    last_duration_ms: Optional[float] = None
    last_lateness_s: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'status': self.status,
            'restarts': self.restarts,
            'last_success_monotonic_s': self.last_success_monotonic_s,
            'last_error': self.last_error,
            'last_duration_ms': self.last_duration_ms,
            'last_lateness_s': self.last_lateness_s,
            'notes': list(self.notes),
        }


class PersistentWorker:
    """Generic persistent worker wrapper with enforced bounded lifecycle controls."""

    def __init__(self, name: str, *, start_fn: Optional[Callable[[], None]] = None,
                 read_fn: Optional[Callable[[], Any]] = None,
                 stop_fn: Optional[Callable[[], None]] = None,
                 monotonic_now: Callable[[], float] = time.monotonic,
                 max_read_duration_s: float = 2.0,
                 max_stop_duration_s: float = 2.0,
                 max_restart_attempts: int = 3,
                 restart_backoff_s: float = 0.25,
                 restart_window_s: float = 60.0):
        self.name = name
        self._start_fn = start_fn
        self._read_fn = read_fn
        self._stop_fn = stop_fn
        self._mono = monotonic_now
        self.max_read_duration_s = float(max_read_duration_s)
        self.max_stop_duration_s = float(max_stop_duration_s)
        self.max_restart_attempts = int(max_restart_attempts)
        self.restart_backoff_s = float(restart_backoff_s)
        self.restart_window_s = float(restart_window_s)
        self.health = CollectorHealth(name=name)
        self._started = False
        self.last_good_payload: Any = None
        self.last_good_monotonic_s: Optional[float] = None
        self._restart_timestamps: List[float] = []
        self.terminal_failure: Optional[str] = None
        self._latest: Optional[Dict[str, Any]] = None
        self._latest_lock = threading.Lock()
        self._popen_factory = None

    def start(self) -> None:
        if self._start_fn is None:
            self.health.status = 'UNAVAILABLE'
            self.health.last_error = 'no_start_fn_configured'
            return
        try:
            self._start_fn()
            self._started = True
            self.health.status = 'OK'
        except Exception as e:
            self.health.status = 'ERROR'
            self.health.last_error = f'start:{type(e).__name__}:{e}'

    def _run_with_timeout(self, fn: Callable[[], Any], timeout_s: float):
        result = {'done': False, 'value': None, 'error': None}

        def target():
            try:
                result['value'] = fn()
                result['done'] = True
            except Exception as e:
                result['error'] = e
                result['done'] = True

        t = threading.Thread(target=target, name=f'{self.name}-call', daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        if not result['done']:
            return {'ok': False, 'timeout': True, 'error': f'timeout_after_{timeout_s}s', 'value': None}
        if result['error'] is not None:
            return {'ok': False, 'timeout': isinstance(result['error'], TimeoutError), 'error': result['error'], 'value': None}
        return {'ok': True, 'timeout': False, 'error': None, 'value': result['value']}

    def read(self) -> Dict[str, Any]:
        if self.terminal_failure:
            return {'status': 'ERROR', 'error': self.terminal_failure, 'value': None, 'terminal': True}
        if not self._started:
            return {'status': 'UNAVAILABLE', 'error': 'worker_not_started', 'value': None}
        if self._read_fn is None:
            return {'status': 'UNAVAILABLE', 'error': 'no_read_fn_configured', 'value': None}
        t0 = self._mono()
        out = self._run_with_timeout(self._read_fn, self.max_read_duration_s)
        dt = (self._mono() - t0) * 1000.0
        if not out['ok']:
            err = out['error']
            if out['timeout']:
                msg = f'timeout:{err}'
            elif isinstance(err, Exception):
                msg = f'read:{type(err).__name__}:{err}'
            else:
                msg = f'read:{err}'
            self.health.status = 'ERROR'
            self.health.last_error = msg
            self.health.last_duration_ms = dt
            return {'status': 'ERROR', 'error': msg, 'duration_ms': dt, 'value': None, 'timeout': bool(out['timeout'])}
        value = out['value']
        self.health.status = 'OK'
        self.health.last_success_monotonic_s = self._mono()
        self.health.last_duration_ms = dt
        self.health.last_error = None
        self.last_good_payload = value
        self.last_good_monotonic_s = self.health.last_success_monotonic_s
        return {'status': 'OK', 'value': value, 'duration_ms': dt, 'error': None}

    def restart(self) -> None:
        now = self._mono()
        self._restart_timestamps = [t for t in self._restart_timestamps if now - t <= self.restart_window_s]
        if len(self._restart_timestamps) >= self.max_restart_attempts:
            self.terminal_failure = f'restart_limit_exceeded:{self.max_restart_attempts}/{self.restart_window_s}s'
            self.health.status = 'ERROR'
            self.health.last_error = self.terminal_failure
            raise RuntimeError(self.terminal_failure)
        self._restart_timestamps.append(now)
        self.health.restarts += 1
        backoff = min(self.restart_backoff_s * (2 ** max(0, len(self._restart_timestamps) - 1)), 5.0)
        try:
            if self._stop_fn and self._started:
                out = self._run_with_timeout(self._stop_fn, self.max_stop_duration_s)
                if not out['ok']:
                    self.health.last_error = f'stop_during_restart:{out["error"]}'
        except Exception:
            pass
        self._started = False
        if backoff > 0:
            time.sleep(min(backoff, 0.01) if getattr(self, '_popen_factory', None) is not None else backoff)
        self.start()

    def stop(self) -> None:
        try:
            if self._stop_fn and self._started:
                out = self._run_with_timeout(self._stop_fn, self.max_stop_duration_s)
                if not out['ok']:
                    self.health.status = 'ERROR'
                    self.health.last_error = f'stop:{out["error"]}'
                    return
        finally:
            self._started = False
            if self.health.status not in ('ERROR',):
                self.health.status = 'STOPPED'

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._latest_lock:
            return dict(self._latest) if isinstance(self._latest, dict) else self._latest

    def _set_latest(self, value: Dict[str, Any]) -> None:
        with self._latest_lock:
            self._latest = dict(value)


class AsyncLatestResultWorker:
    """Runs collect() in a background thread and exposes latest result cache.

    Scheduler reads latest() only (non-blocking). Worker thread may block/fail; cache
    keeps last good result with timestamp and health. Stale results are never marked fresh.

    Failure policy (bounded):
    - on collect/read exception or explicit ERROR result: record failure and apply bounded restart
      (max_restart_attempts within restart_window_s, exponential backoff capped).
    - no overlapping jobs: single loop/thread; no per-failure thread creation.
    - on restart exhaustion: mark terminal failure and stop polling; latest remains last known
      (stale) result with terminal status metadata.
    - recovery: if a collect/read succeeds after transient failure, failure streak resets.
    """

    def __init__(self, worker: PersistentWorker, *, monotonic_now: Callable[[], float] = time.monotonic,
                 poll_interval_s: float = 1.0, max_restart_attempts: int = 3, restart_window_s: float = 60.0,
                 restart_backoff_s: float = 0.25, max_backoff_s: float = 5.0):
        self.worker = worker
        self._mono = monotonic_now
        self.poll_interval_s = float(poll_interval_s)
        self.max_restart_attempts = int(max_restart_attempts)
        self.restart_window_s = float(restart_window_s)
        self.restart_backoff_s = float(restart_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None
        self.health = worker.health
        self.failure_count = 0
        self.restart_count = 0
        self.restart_timestamps: List[float] = []
        self.last_failure_reason: Optional[str] = None
        self.terminal_failure: Optional[str] = None
        self.status = 'NOT_STARTED'

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.terminal_failure = None
        self.status = 'STARTING'
        self.worker.start()
        self._thread = threading.Thread(target=self._loop, name=f'{self.worker.name}-async', daemon=True)
        self._thread.start()
        self.status = 'RUNNING'

    def _record_failure(self, reason: str) -> Dict[str, Any]:
        self.failure_count += 1
        self.last_failure_reason = str(reason)
        now = self._mono()
        self.restart_timestamps = [t for t in self.restart_timestamps if now - t <= self.restart_window_s]
        action = {'action': 'restart', 'reason': reason}
        if len(self.restart_timestamps) >= self.max_restart_attempts:
            self.terminal_failure = f'restart_limit_exceeded:{self.max_restart_attempts}/{self.restart_window_s}s:last={reason}'
            self.status = 'TERMINAL_FAILURE'
            action = {'action': 'terminal', 'reason': self.terminal_failure}
            return action
        self.restart_timestamps.append(now)
        self.restart_count += 1
        backoff = min(self.restart_backoff_s * (2 ** max(0, len(self.restart_timestamps) - 1)), self.max_backoff_s)
        action['backoff_s'] = backoff
        try:
            self.worker.restart()
        except Exception as e:
            self.terminal_failure = f'restart_failed:{type(e).__name__}:{e}'
            self.status = 'TERMINAL_FAILURE'
            action = {'action': 'terminal', 'reason': self.terminal_failure}
            return action
        return action

    def _set_latest(self, rec: Dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(rec)

    def _loop(self) -> None:
        while not self._stop.is_set():
            rec: Dict[str, Any]
            failure_reason = None
            try:
                if hasattr(self.worker, 'collect'):
                    metrics = self.worker.collect()  # background thread only
                    has_error = isinstance(metrics, dict) and any(getattr(v, 'status', None) == 'ERROR' for v in metrics.values() if hasattr(v, 'status'))
                    status = 'ERROR' if has_error else 'OK'
                    rec = {'produced_monotonic_s': self._mono(), 'metrics': metrics, 'status': status, 'worker_health': self.worker.health.to_dict()}
                    if status == 'ERROR':
                        failure_reason = 'collect_returned_error_metrics'
                else:
                    raw = self.worker.read()
                    status = raw.get('status')
                    rec = {'produced_monotonic_s': self._mono(), 'raw': raw, 'status': status, 'worker_health': self.worker.health.to_dict()}
                    if status != 'OK':
                        failure_reason = f"read_status:{status}:{raw.get('error')}"
            except Exception as e:
                failure_reason = f'{type(e).__name__}:{e}'
                rec = {'produced_monotonic_s': self._mono(), 'metrics': None, 'status': 'ERROR', 'error': failure_reason, 'worker_health': self.worker.health.to_dict()}

            if failure_reason is None:
                self.failure_count = 0
                self.last_failure_reason = None
                self.status = 'OK'
                self._set_latest(rec)
            else:
                # keep previous good cached result as-is (stale by age at read time); publish error metadata separately
                rec['failure_reason'] = failure_reason
                rec['stale_cached_value_retained'] = self._latest is not None
                self._set_latest({**(self._latest or {}), 'last_error_record': rec, 'last_error_monotonic_s': rec.get('produced_monotonic_s'), 'status': self._latest.get('status', 'ERROR') if isinstance(self._latest, dict) else 'ERROR', 'worker_health': rec.get('worker_health')})
                action = self._record_failure(failure_reason)
                rec['restart_action'] = action
                if action.get('action') == 'terminal':
                    with self._lock:
                        base = dict(self._latest) if isinstance(self._latest, dict) else {}
                        base['terminal_failure'] = self.terminal_failure
                        base['status'] = 'TERMINAL_FAILURE'
                        base['worker_health'] = self.worker.health.to_dict()
                        self._latest = base
                    break
                backoff = float(action.get('backoff_s') or 0.0)
                end_backoff = time.monotonic() + backoff
                while not self._stop.is_set() and time.monotonic() < end_backoff:
                    time.sleep(0.01)
                continue

            end = time.monotonic() + self.poll_interval_s
            while not self._stop.is_set() and time.monotonic() < end:
                time.sleep(0.01)
        if not self._stop.is_set() and self.terminal_failure:
            self.status = 'TERMINAL_FAILURE'
        elif self._stop.is_set():
            self.status = 'STOPPED'

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._latest) if isinstance(self._latest, dict) else self._latest

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=timeout_s)
        try:
            self.worker.stop()
        finally:
            self._thread = None
            if self.status != 'TERMINAL_FAILURE':
                self.status = 'STOPPED'


class DiskCounterWorker(PersistentWorker):
    # Persistent disk counter worker.
    # Supports cooked bytes/sec mode OR raw cumulative mode (read_bytes_total/write_bytes_total/sample_monotonic_s).
    # Negative delta/reset/rollover => ERROR (never fake zero). Missing => UNAVAILABLE. Malformed => ERROR.
    # No per-sample PowerShell startup by design (persistent worker/session).

    def __init__(self, **kwargs):
        super().__init__('disk_counter_worker', **kwargs)
        self._prev_raw = None

    def collect(self):
        raw = self.read()
        if raw['status'] != 'OK':
            err = raw.get('error') or 'disk_worker_unavailable'
            mk = metric_unavailable if raw['status'] == 'UNAVAILABLE' else metric_error
            return {
                'disk_read_bytes_per_s': mk(err, 'bytes_per_s'),
                'disk_write_bytes_per_s': mk(err, 'bytes_per_s'),
                'disk_util_pct': mk(err, 'pct'),
            }
        payload = raw.get('value')
        if not isinstance(payload, dict):
            self.health.status = 'ERROR'
            self.health.last_error = 'malformed_disk_payload'
            return {
                'disk_read_bytes_per_s': metric_error('malformed_disk_payload', 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_error('malformed_disk_payload', 'bytes_per_s'),
                'disk_util_pct': metric_error('malformed_disk_payload', 'pct'),
            }
        if 'read_bytes_total' in payload or 'write_bytes_total' in payload:
            return self._collect_raw(payload)
        return self._collect_cooked(payload)

    def _collect_cooked(self, payload):
        out = {}
        for key in ('disk_read_bytes_per_s', 'disk_write_bytes_per_s'):
            if key not in payload or payload[key] is None:
                out[key] = metric_unavailable(f'{key}_missing', 'bytes_per_s')
                continue
            try:
                v = _finite(key, payload[key])
            except Exception as e:
                out[key] = metric_error(f'{key}_invalid:{e}', 'bytes_per_s')
                continue
            if v < 0:
                out[key] = metric_error(f'{key}_negative_counter_reset_or_rollover', 'bytes_per_s')
                continue
            out[key] = metric_ok(v, 'bytes_per_s')
        out['disk_util_pct'] = self._parse_util(payload)
        return out

    def _collect_raw(self, payload):
        try:
            t = _finite('sample_monotonic_s', payload.get('sample_monotonic_s'))
            rtot = _finite('read_bytes_total', payload.get('read_bytes_total'))
            wtot = _finite('write_bytes_total', payload.get('write_bytes_total'))
        except Exception as e:
            return {
                'disk_read_bytes_per_s': metric_error(f'raw_disk_invalid:{e}', 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_error(f'raw_disk_invalid:{e}', 'bytes_per_s'),
                'disk_util_pct': self._parse_util(payload),
            }
        if self._prev_raw is None:
            self._prev_raw = {'t': t, 'r': rtot, 'w': wtot}
            return {
                'disk_read_bytes_per_s': metric_unavailable('initializing_first_disk_baseline', 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_unavailable('initializing_first_disk_baseline', 'bytes_per_s'),
                'disk_util_pct': self._parse_util(payload),
            }
        dt = t - self._prev_raw['t']
        dr = rtot - self._prev_raw['r']
        dw = wtot - self._prev_raw['w']
        self._prev_raw = {'t': t, 'r': rtot, 'w': wtot}
        if dt <= 0:
            return {
                'disk_read_bytes_per_s': metric_error('disk_non_positive_time_delta', 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_error('disk_non_positive_time_delta', 'bytes_per_s'),
                'disk_util_pct': self._parse_util(payload),
            }
        out = {}
        for key, dv in (('disk_read_bytes_per_s', dr), ('disk_write_bytes_per_s', dw)):
            if dv < 0:
                out[key] = metric_error(f'{key}_negative_counter_reset_or_rollover', 'bytes_per_s')
            else:
                out[key] = metric_ok(dv / dt, 'bytes_per_s')
        out['disk_util_pct'] = self._parse_util(payload)
        return out

    def _parse_util(self, payload):
        if 'disk_util_pct' not in payload or payload['disk_util_pct'] is None:
            reason = payload.get('disk_util_reason') or 'disk_util_not_available'
            return metric_unavailable(reason, 'pct')
        try:
            u = _finite('disk_util_pct', payload['disk_util_pct'])
            if u < 0 or u > 100:
                return metric_error('disk_util_out_of_range', 'pct')
            note = payload.get('disk_util_note')
            return MetricReading(status='OK', value=u, unit='pct', error=note)
        except Exception as e:
            return metric_error(f'disk_util_invalid:{e}', 'pct')


class ProcessSnapshotWorker(PersistentWorker):
    """Process snapshot worker for 30s cadence. Not for per-1s sampling."""

    def __init__(self, **kwargs):
        super().__init__('process_snapshot_worker', **kwargs)

    def collect_snapshot(self, *, timestamp_utc: str, monotonic_s: float) -> Dict[str, Any]:
        raw = self.read()
        base = {
            'timestamp_utc': timestamp_utc,
            'monotonic_s': monotonic_s,
            'limitation': '30s process snapshots cannot prove absence of short-lived activity between snapshots',
            'worker_health': self.health.to_dict(),
        }
        if raw['status'] != 'OK':
            return {**base, 'collector_status': raw['status'], 'error': raw.get('error'), 'total_process_count': None, 'top_cpu': [], 'top_memory': []}
        payload = raw.get('value')
        if not isinstance(payload, dict):
            return {**base, 'collector_status': 'ERROR', 'error': 'malformed_process_snapshot_payload', 'total_process_count': None, 'top_cpu': [], 'top_memory': []}

        def sanitize(rows):
            out = []
            for r in (rows or []):
                if not isinstance(r, dict):
                    continue
                # minimize: no command_line or other sensitive fields
                out.append({
                    'pid': r.get('pid'),
                    'name': r.get('name'),
                    'memory_bytes': r.get('memory_bytes'),
                    'memory_status': r.get('memory_status', 'UNAVAILABLE' if r.get('memory_bytes') is None else 'OK'),
                    'cpu_pct': r.get('cpu_pct'),
                    'cpu_pct_status': r.get('cpu_pct_status', 'UNAVAILABLE'),
                })
            return out

        return {
            **base,
            'collector_status': 'OK',
            'error': None,
            'total_process_count': payload.get('total_process_count'),
            'top_cpu': sanitize(payload.get('top_cpu')),
            'top_memory': sanitize(payload.get('top_memory')),
            'collection_duration_ms': raw.get('duration_ms'),
        }


class AsyncProcessSnapshotCache:
    """Background process-snapshot cache; coordinator requests due snapshots and reads latest only.

    Non-blocking contract for coordinator:
    - request_snapshot() enqueues/flags a due snapshot request and returns immediately.
    - latest() returns last completed snapshot (or None) without waiting.
    - no overlapping snapshot jobs: if a snapshot is already in progress, a new due tick is
      recorded as skipped_overlap and no second job is started.
    - stale/old result is never relabeled as fresh; freshness is determined by produced_monotonic_s
      at read time by coordinator.
    - bounded shutdown: stop() signals thread and joins with timeout, then stops worker.
    """

    def __init__(self, worker: ProcessSnapshotWorker, *, monotonic_now: Callable[[], float] = time.monotonic,
                 utc_now: Callable[[], str], min_interval_s: float = 30.0):
        self.worker = worker
        self._mono = monotonic_now
        self._utc_now = utc_now
        self.min_interval_s = float(min_interval_s)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None
        self._pending_request: Optional[Dict[str, Any]] = None
        self.in_progress = False
        self.request_count = 0
        self.completed_count = 0
        self.skipped_overlap_count = 0
        self.last_error: Optional[str] = None
        self.status = 'NOT_STARTED'
        self.health = worker.health

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._wake.clear()
        self.worker.start()
        self._thread = threading.Thread(target=self._loop, name='process-snapshot-async', daemon=True)
        self._thread.start()
        self.status = 'RUNNING'

    def request_snapshot(self, *, timestamp_utc: Optional[str] = None, monotonic_s: Optional[float] = None) -> Dict[str, Any]:
        """Request snapshot collection; returns immediately. Never blocks coordinator."""
        if not self._thread or not self._thread.is_alive():
            return {'accepted': False, 'reason': 'worker_not_started'}
        with self._lock:
            if self.in_progress or self._pending_request is not None:
                self.skipped_overlap_count += 1
                return {'accepted': False, 'reason': 'in_progress_overlap_prevented', 'skipped_overlap_count': self.skipped_overlap_count}
            self._pending_request = {
                'timestamp_utc': self._utc_now() if timestamp_utc is None else timestamp_utc,
                'monotonic_s': self._mono() if monotonic_s is None else float(monotonic_s),
                'requested_monotonic_s': self._mono(),
            }
            self.request_count += 1
            self._wake.set()
            return {'accepted': True, 'reason': 'scheduled', 'request_count': self.request_count}

    def _loop(self) -> None:
        while not self._stop.is_set():
            req = None
            with self._lock:
                if self._pending_request is not None:
                    req = self._pending_request
                    self._pending_request = None
                    self.in_progress = True
            if req is None:
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue
            try:
                snap = self.worker.collect_snapshot(timestamp_utc=req['timestamp_utc'], monotonic_s=req['monotonic_s'])
                if isinstance(snap, dict):
                    snap = {**snap, 'produced_monotonic_s': self._mono(), 'requested_monotonic_s': req.get('requested_monotonic_s')}
                else:
                    snap = {'collector_status': 'ERROR', 'error': 'invalid_snapshot_type', 'produced_monotonic_s': self._mono()}
                with self._lock:
                    self._latest = snap
                    self.completed_count += 1
                    self.last_error = snap.get('error') if snap.get('collector_status') != 'OK' else None
            except Exception as e:
                err = f'{type(e).__name__}:{e}'
                with self._lock:
                    self._latest = {
                        'timestamp_utc': req.get('timestamp_utc'),
                        'monotonic_s': req.get('monotonic_s'),
                        'produced_monotonic_s': self._mono(),
                        'collector_status': 'ERROR',
                        'error': err,
                        'total_process_count': None,
                        'top_cpu': [],
                        'top_memory': [],
                        'worker_health': self.worker.health.to_dict(),
                    }
                    self.completed_count += 1
                    self.last_error = err
            finally:
                with self._lock:
                    self.in_progress = False

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._latest) if isinstance(self._latest, dict) else self._latest

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None:
            t.join(timeout=timeout_s)
        try:
            self.worker.stop()
        finally:
            self._thread = None
            self.status = 'STOPPED'



class GpuCollectorWorker(PersistentWorker):
    def __init__(self, **kwargs):
        super().__init__('gpu_collector_worker', **kwargs)

    def collect(self) -> Dict[str, MetricReading]:
        raw = self.read()
        if raw['status'] != 'OK':
            err = raw.get('error') or 'gpu_worker_unavailable'
            mk = metric_unavailable if raw['status']=='UNAVAILABLE' else metric_error
            return {
                'gpu_util_pct': mk(err,'pct'),
                'gpu_memory_util_pct': mk(err,'pct'),
                'gpu_memory_used_bytes': mk(err,'bytes'),
                'gpu_memory_total_bytes': mk(err,'bytes'),
            }
        payload = raw.get('value')
        if not isinstance(payload, dict):
            err='malformed_gpu_payload'
            return {k: metric_error(err,'pct' if 'pct' in k else 'bytes') for k in ['gpu_util_pct','gpu_memory_util_pct','gpu_memory_used_bytes','gpu_memory_total_bytes']}
        out={}
        spec={'gpu_util_pct':'pct','gpu_memory_util_pct':'pct','gpu_memory_used_bytes':'bytes','gpu_memory_total_bytes':'bytes'}
        for k, unit in spec.items():
            v = payload.get(k)
            if v is None:
                out[k]=metric_unavailable(payload.get(f'{k}_reason') or 'gpu_metric_unavailable', unit)
            elif isinstance(v, dict) and v.get('status') in ('UNAVAILABLE','ERROR'):
                out[k]=MetricReading(status=v['status'], value=None, unit=unit, error=v.get('error'))
            else:
                try:
                    out[k]=metric_ok(float(v), unit)
                except Exception as e:
                    out[k]=metric_error(f'{k}_invalid:{e}', unit)
        return out
