"""Concrete persistent Windows backend adapters (bounded; NOT started by this module).

Provides wiring shapes for persistent JSONL PowerShell session backends.
No real collectors/processes are started during tests/import. Real use requires
separate explicit authorization and live wiring.
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Callable, List
import time
from run002_persistent_collectors import PersistentJsonlSubprocessSession, DiskCounterWorker, ProcessSnapshotWorker, GpuCollectorWorker

# Documented disk counter identity (Windows typeperf/Get-Counter style):
#   \PhysicalDisk(_Total)\Disk Read Bytes/sec
#   \PhysicalDisk(_Total)\Disk Write Bytes/sec
#   \PhysicalDisk(_Total)\% Idle Time  (optional derived util = 100-idle; NOT saturation proof)
# Sampling: backend provides per-interval cooked bytes/sec or raw cumulative counters + monotonic sample time.
# Units: bytes/sec, percent. Initialization: first raw sample returns baseline-unavailable.
# Failure: missing/malformed/reset/non-positive-dt => explicit UNAVAILABLE/ERROR.

DISK_COUNTERS = {
    'read_bytes_per_s': r'\PhysicalDisk(_Total)\Disk Read Bytes/sec',
    'write_bytes_per_s': r'\PhysicalDisk(_Total)\Disk Write Bytes/sec',
    'idle_time_pct': r'\PhysicalDisk(_Total)\% Idle Time',
}


def build_persistent_powershell_session(*, popen_factory=None, monotonic_now=time.monotonic, max_read_s=2.0, max_stop_s=2.0,
                                         max_restart_attempts=3, restart_backoff_s=0.25, restart_window_s=60.0,
                                         command: Optional[List[str]]=None) -> PersistentJsonlSubprocessSession:
    # Command is a placeholder for an authorized real persistent PowerShell JSONL responder script.
    # Not executed in tests/this task.
    cmd = command or ['powershell', '-NoProfile', '-NonInteractive', '-Command', '-']
    return PersistentJsonlSubprocessSession(command=cmd, popen_factory=popen_factory, monotonic_now=monotonic_now,
                                            max_read_s=max_read_s, max_stop_s=max_stop_s,
                                            max_restart_attempts=max_restart_attempts, restart_backoff_s=restart_backoff_s,
                                            restart_window_s=restart_window_s, name='ps_jsonl')


def make_disk_worker_from_session(session: PersistentJsonlSubprocessSession, *, monotonic_now=time.monotonic,
                                  max_read_duration_s=2.0, max_stop_duration_s=2.0,
                                  max_restart_attempts=3, restart_backoff_s=0.25, restart_window_s=60.0) -> DiskCounterWorker:
    def read_fn():
        resp = session.request('collect_disk', {'counters': DISK_COUNTERS}, timeout_s=max_read_duration_s)
        if resp.get('status') != 'OK':
            if resp.get('status') == 'UNAVAILABLE':
                payload = resp.get('payload')
                if isinstance(payload, dict):
                    return payload
                return {
                    'disk_read_bytes_per_s': None,
                    'disk_write_bytes_per_s': None,
                    'disk_util_pct': None,
                    'disk_util_reason': resp.get('error') or 'disk_backend_unavailable',
                }
            raise RuntimeError(resp.get('error') or 'disk_backend_error')
        payload = resp.get('payload')
        if not isinstance(payload, dict):
            raise RuntimeError('disk_payload_not_object')
        return payload
    return DiskCounterWorker(start_fn=session.start, read_fn=read_fn, stop_fn=session.stop, monotonic_now=monotonic_now,
                             max_read_duration_s=max_read_duration_s, max_stop_duration_s=max_stop_duration_s,
                             max_restart_attempts=max_restart_attempts, restart_backoff_s=restart_backoff_s, restart_window_s=restart_window_s)


def make_process_worker_from_session(session: PersistentJsonlSubprocessSession, *, monotonic_now=time.monotonic,
                                     max_read_duration_s=5.0, max_stop_duration_s=2.0,
                                     max_restart_attempts=3, restart_backoff_s=0.25, restart_window_s=60.0,
                                     top_n: int = 10) -> ProcessSnapshotWorker:
    def read_fn():
        resp = session.request('collect_process_snapshot', {'top_n': top_n, 'include_command_line': False}, timeout_s=max_read_duration_s)
        if resp.get('status') != 'OK':
            raise RuntimeError(resp.get('error') or 'process_backend_error')
        payload = resp.get('payload')
        if not isinstance(payload, dict):
            raise RuntimeError('process_payload_not_object')
        # minimize: drop command lines if backend included them
        for k in ('top_cpu', 'top_memory'):
            rows = payload.get(k) or []
            for r in rows:
                if isinstance(r, dict):
                    r.pop('command_line', None)
        return payload
    return ProcessSnapshotWorker(start_fn=session.start, read_fn=read_fn, stop_fn=session.stop, monotonic_now=monotonic_now,
                                 max_read_duration_s=max_read_duration_s, max_stop_duration_s=max_stop_duration_s,
                                 max_restart_attempts=max_restart_attempts, restart_backoff_s=restart_backoff_s, restart_window_s=restart_window_s)


def make_gpu_worker_from_session(session: PersistentJsonlSubprocessSession, *, monotonic_now=time.monotonic,
                                 max_read_duration_s=2.0, max_stop_duration_s=2.0,
                                 max_restart_attempts=3, restart_backoff_s=0.25, restart_window_s=60.0) -> GpuCollectorWorker:
    def read_fn():
        resp = session.request('collect_gpu', {}, timeout_s=max_read_duration_s)
        if resp.get('status') != 'OK':
            # allow explicit unavailable payload
            payload = resp.get('payload')
            if isinstance(payload, dict):
                return payload
            raise RuntimeError(resp.get('error') or 'gpu_backend_error')
        payload = resp.get('payload')
        if not isinstance(payload, dict):
            raise RuntimeError('gpu_payload_not_object')
        return payload
    return GpuCollectorWorker(start_fn=session.start, read_fn=read_fn, stop_fn=session.stop, monotonic_now=monotonic_now,
                              max_read_duration_s=max_read_duration_s, max_stop_duration_s=max_stop_duration_s,
                              max_restart_attempts=max_restart_attempts, restart_backoff_s=restart_backoff_s, restart_window_s=restart_window_s)
