"""Windows collector adapters for Workstream C monitoring (bounded).

Real adapters are provided for later authorized capture use. This module does NOT
start live capture/monitoring by itself. Tests must use mocks and must not perform
actual live sampling.

All collectors return MetricReading/structured dicts with explicit OK/UNAVAILABLE/ERROR.
Non-OK values are never coerced to zero.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import ctypes
from ctypes import wintypes
import json
import math
import os
import shutil
import subprocess
import time

from run002_monitoring import MetricReading, metric_ok, metric_unavailable, metric_error


def _run_cmd(cmd: List[str], timeout_s: float = 5.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)


def _ps_json(command: str, timeout_s: float = 10.0) -> Any:
    # Uses PowerShell; caller handles errors. No live capture orchestration here.
    cp = _run_cmd(['powershell', '-NoProfile', '-NonInteractive', '-Command', command], timeout_s=timeout_s)
    if cp.returncode != 0:
        raise RuntimeError(f'powershell_exit_{cp.returncode}:{(cp.stderr or cp.stdout).strip()[:300]}')
    out = (cp.stdout or '').strip()
    if not out:
        return None
    return json.loads(out)


# ---------------- CPU ----------------

class WindowsCpuCollector:
    """Stateful total CPU utilization collector using GetSystemTimes delta.

    First sample initializes baseline and returns UNAVAILABLE (initializing_first_sample)
    because a delta is required. Subsequent samples return OK with percent 0-100.
    """

    def __init__(self):
        self._prev: Optional[Tuple[int, int, int]] = None

    def _get_times(self) -> Tuple[int, int, int]:
        import ctypes
        from ctypes import wintypes

        class FILETIME(ctypes.Structure):
            _fields_ = [('dwLowDateTime', wintypes.DWORD), ('dwHighDateTime', wintypes.DWORD)]

        def to_int(ft):
            return (ft.dwHighDateTime << 32) + ft.dwLowDateTime

        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        if not k.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError('GetSystemTimes_failed')
        return to_int(idle), to_int(kernel), to_int(user)

    def collect_total_pct(self) -> MetricReading:
        try:
            cur = self._get_times()
        except Exception as e:
            return metric_error(f'cpu_total:{type(e).__name__}:{e}', 'pct')
        if self._prev is None:
            self._prev = cur
            return metric_unavailable('initializing_first_sample_delta_required', 'pct')
        idle0, k0, u0 = self._prev
        idle1, k1, u1 = cur
        self._prev = cur
        idle_d = idle1 - idle0
        kernel_d = k1 - k0
        user_d = u1 - u0
        # kernel includes idle
        total = kernel_d + user_d
        if total <= 0:
            return metric_error('cpu_total_non_positive_delta', 'pct')
        busy = total - idle_d
        pct = max(0.0, min(100.0, (busy / total) * 100.0))
        return metric_ok(pct, 'pct')


def collect_process_cpu_pct() -> MetricReading:
    """Process CPU percent requires a stateful delta sampler; unavailable by default."""
    return metric_unavailable('process_cpu_requires_stateful_delta_sampler', 'pct')


# ---------------- Memory ----------------

class WindowsMemoryCollector:
    def collect(self) -> Dict[str, MetricReading]:
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', wintypes.DWORD),
                    ('dwMemoryLoad', wintypes.DWORD),
                    ('ullTotalPhys', ctypes.c_uint64),
                    ('ullAvailPhys', ctypes.c_uint64),
                    ('ullTotalPageFile', ctypes.c_uint64),
                    ('ullAvailPageFile', ctypes.c_uint64),
                    ('ullTotalVirtual', ctypes.c_uint64),
                    ('ullAvailVirtual', ctypes.c_uint64),
                    ('sullAvailExtendedVirtual', ctypes.c_uint64),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            k = ctypes.WinDLL('kernel32', use_last_error=True)
            if not k.GlobalMemoryStatusEx(ctypes.byref(stat)):
                raise OSError('GlobalMemoryStatusEx_failed')
            total = int(stat.ullTotalPhys)
            avail = int(stat.ullAvailPhys)
            used = total - avail
            used_pct = (used / total * 100.0) if total > 0 else None
            return {
                'memory_total_bytes': metric_ok(float(total), 'bytes'),
                'memory_available_bytes': metric_ok(float(avail), 'bytes'),
                'memory_used_bytes': metric_ok(float(used), 'bytes'),
                'memory_used_pct': metric_ok(float(used_pct), 'pct') if used_pct is not None else metric_error('memory_total_zero', 'pct'),
            }
        except Exception as e:
            err = f'memory:{type(e).__name__}:{e}'
            return {
                'memory_total_bytes': metric_error(err, 'bytes'),
                'memory_available_bytes': metric_error(err, 'bytes'),
                'memory_used_bytes': metric_error(err, 'bytes'),
                'memory_used_pct': metric_error(err, 'pct'),
            }

    def collect_process_memory_bytes(self, pid: int) -> MetricReading:
        try:
            import ctypes
            from ctypes import wintypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_QUERY_INFORMATION = 0x0400
            PROCESS_VM_READ = 0x0010
            k = ctypes.WinDLL('kernel32', use_last_error=True)
            psapi = ctypes.WinDLL('psapi', use_last_error=True)

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]

            access = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
            h = k.OpenProcess(access, False, int(pid))
            if not h:
                h = k.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid))
            if not h:
                return metric_unavailable(f'process_memory_access_denied_or_unavailable_pid_{pid}', 'bytes')
            try:
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return metric_error('GetProcessMemoryInfo_failed', 'bytes')
                return metric_ok(float(pmc.WorkingSetSize), 'bytes')
            finally:
                k.CloseHandle(h)
        except Exception as e:
            return metric_error(f'process_memory:{type(e).__name__}:{e}', 'bytes')


# ---------------- Disk ----------------

class WindowsDiskCollector:
    """Collect disk throughput via PowerShell Get-Counter.

    Disk utilization percent is derived from PhysicalDisk % Idle Time when available and is
    marked as derived/not saturation proof. Throughput is not interpreted as saturation.
    """

    def collect(self, timeout_s: float = 10.0) -> Dict[str, MetricReading]:
        ps = "$ErrorActionPreference='Stop'; " \
             "$s = Get-Counter -Counter @('\\PhysicalDisk(_Total)\\Disk Read Bytes/sec','\\PhysicalDisk(_Total)\\Disk Write Bytes/sec','\\PhysicalDisk(_Total)\\% Idle Time') -SampleInterval 1 -MaxSamples 1; " \
             "$c=$s.CounterSamples; " \
             "[pscustomobject]@{ read_bytes_per_s=($c | Where-Object {$_.Path -like '*Disk Read Bytes/sec'} | Select-Object -First 1 -ExpandProperty CookedValue); write_bytes_per_s=($c | Where-Object {$_.Path -like '*Disk Write Bytes/sec'} | Select-Object -First 1 -ExpandProperty CookedValue); idle_pct=($c | Where-Object {$_.Path -like '*% Idle Time*'} | Select-Object -First 1 -ExpandProperty CookedValue) } | ConvertTo-Json -Compress"
        try:
            data = _ps_json(ps, timeout_s=timeout_s)
            if not isinstance(data, dict):
                raise RuntimeError('disk_counter_invalid_json')
            read_bps = float(data.get('read_bytes_per_s'))
            write_bps = float(data.get('write_bytes_per_s'))
            idle = float(data.get('idle_pct'))
            util = max(0.0, min(100.0, 100.0 - idle))
            return {
                'disk_read_bytes_per_s': metric_ok(read_bps, 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_ok(write_bps, 'bytes_per_s'),
                'disk_util_pct': MetricReading(status='OK', value=util, unit='pct', error='source=PhysicalDisk_%IdleTime_derived;not_saturation;may_be_imprecise'),
            }
        except Exception as e:
            err = f'disk:{type(e).__name__}:{e}'
            return {
                'disk_read_bytes_per_s': metric_error(err, 'bytes_per_s'),
                'disk_write_bytes_per_s': metric_error(err, 'bytes_per_s'),
                'disk_util_pct': metric_unavailable(err, 'pct'),
            }


class _PdhDiskReader:
    """Small persistent PDH query used by the responder-side disk adapter."""

    _PDH_FMT_DOUBLE = 0x00000200

    def __init__(self):
        self._pdh = ctypes.WinDLL('pdh', use_last_error=True)
        self._query = ctypes.c_void_p()
        self._counters: Dict[str, ctypes.c_void_p] = {}
        self._initialized = False

    def initialize(self):
        rc = self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query))
        if rc != 0:
            raise RuntimeError(f'PdhOpenQuery_failed_{rc}')
        paths = {
            'read_bytes_per_s': r'\\PhysicalDisk(_Total)\\Disk Read Bytes/sec',
            'write_bytes_per_s': r'\\PhysicalDisk(_Total)\\Disk Write Bytes/sec',
            'idle_pct': r'\\PhysicalDisk(_Total)\\% Idle Time',
        }
        try:
            for key, path in paths.items():
                handle = ctypes.c_void_p()
                rc = self._pdh.PdhAddEnglishCounterW(
                    self._query, path, 0, ctypes.byref(handle)
                )
                if rc != 0:
                    raise RuntimeError(f'PdhAddCounter_failed_{key}_{rc}')
                self._counters[key] = handle
            rc = self._pdh.PdhCollectQueryData(self._query)
            if rc != 0:
                raise RuntimeError(f'PdhCollectQueryData_initial_failed_{rc}')
            self._initialized = True
        except Exception:
            self.close()
            raise

    def read(self):
        if not self._initialized:
            raise RuntimeError('pdh_reader_not_initialized')
        rc = self._pdh.PdhCollectQueryData(self._query)
        if rc != 0:
            raise RuntimeError(f'PdhCollectQueryData_failed_{rc}')

        class _Value(ctypes.Structure):
            _fields_ = [('CStatus', ctypes.wintypes.DWORD), ('doubleValue', ctypes.c_double)]

        values = {}
        for key, handle in self._counters.items():
            value = _Value()
            rc = self._pdh.PdhGetFormattedCounterValue(
                handle, self._PDH_FMT_DOUBLE, None, ctypes.byref(value)
            )
            if rc != 0 or value.CStatus != 0:
                raise RuntimeError(f'PdhGetFormattedCounterValue_failed_{key}_{rc}_{value.CStatus}')
            if not math.isfinite(float(value.doubleValue)):
                raise RuntimeError(f'Pdh_invalid_value_{key}')
            values[key] = float(value.doubleValue)
        idle = values['idle_pct']
        if idle < 0.0 or idle > 100.0:
            raise RuntimeError('Pdh_idle_pct_out_of_range')
        return {
            'disk_read_bytes_per_s': values['read_bytes_per_s'],
            'disk_write_bytes_per_s': values['write_bytes_per_s'],
            'disk_util_pct': max(0.0, min(100.0, 100.0 - idle)),
            'disk_util_note': 'source=PhysicalDisk_%IdleTime_derived;not_saturation;may_be_imprecise',
        }

    def close(self):
        if getattr(self, '_query', None) and self._query.value:
            self._pdh.PdhCloseQuery(self._query)
        self._query = ctypes.c_void_p()
        self._counters = {}
        self._initialized = False


class PersistentWindowsDiskCollector:
    """Persistent native PDH disk collector with explicit initialization state."""

    def __init__(self, *, reader_factory=None):
        self._reader_factory = reader_factory or _PdhDiskReader
        self._reader = None
        self._initialized = False

    def collect(self, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            if self._reader is None:
                self._reader = self._reader_factory()
            if not self._initialized:
                self._reader.initialize()
                self._initialized = True
                return {'status': 'UNAVAILABLE', 'error': 'disk_counter_initializing'}
            return self._reader.read()
        except Exception as e:
            return {
                'status': 'ERROR',
                'error': f'disk:{type(e).__name__}:{e}',
                'disk_read_bytes_per_s': None,
                'disk_write_bytes_per_s': None,
                'disk_util_pct': None,
            }

    def close(self):
        if self._reader is not None:
            try:
                self._reader.close()
            finally:
                self._reader = None
                self._initialized = False


# ---------------- GPU ----------------

class WindowsGpuCollector:
    def detect_nvidia_smi(self) -> Dict[str, Any]:
        path = shutil.which('nvidia-smi')
        return {'nvidia_smi_found': bool(path), 'nvidia_smi_path': path}

    def collect(self, timeout_s: float = 5.0) -> Dict[str, MetricReading]:
        det = self.detect_nvidia_smi()
        if not det['nvidia_smi_found']:
            return {
                'gpu_util_pct': metric_unavailable('nvidia_smi_not_found', 'pct'),
                'gpu_memory_util_pct': metric_unavailable('nvidia_smi_not_found', 'pct'),
                'gpu_memory_used_bytes': metric_unavailable('nvidia_smi_not_found', 'bytes'),
                'gpu_memory_total_bytes': metric_unavailable('nvidia_smi_not_found', 'bytes'),
            }
        cmd = [det['nvidia_smi_path'], '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total', '--format=csv,noheader,nounits']
        try:
            cp = _run_cmd(cmd, timeout_s=timeout_s)
            if cp.returncode != 0:
                raise RuntimeError(f'nvidia_smi_exit_{cp.returncode}:{(cp.stderr or cp.stdout).strip()[:300]}')
            line = (cp.stdout or '').strip().splitlines()[0].strip()
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 4:
                raise RuntimeError(f'nvidia_smi_malformed_output:{line[:200]}')
            util = float(parts[0])
            mem_util = float(parts[1])
            mem_used = float(parts[2]) * 1024 * 1024
            mem_total = float(parts[3]) * 1024 * 1024
            return {
                'gpu_util_pct': metric_ok(util, 'pct'),
                'gpu_memory_util_pct': metric_ok(mem_util, 'pct'),
                'gpu_memory_used_bytes': metric_ok(mem_used, 'bytes'),
                'gpu_memory_total_bytes': metric_ok(mem_total, 'bytes'),
            }
        except Exception as e:
            err = f'gpu:{type(e).__name__}:{e}'
            return {
                'gpu_util_pct': metric_error(err, 'pct'),
                'gpu_memory_util_pct': metric_error(err, 'pct'),
                'gpu_memory_used_bytes': metric_error(err, 'bytes'),
                'gpu_memory_total_bytes': metric_error(err, 'bytes'),
            }


# ---------------- Processes ----------------

def collect_process_snapshot(timeout_s: float = 10.0, top_n: int = 10) -> Dict[str, Any]:
    """Collect process snapshot via PowerShell CIM. Inaccessible fields marked UNAVAILABLE."""
    ps = "$ErrorActionPreference='Stop'; " \
         "$procs = Get-CimInstance Win32_Process | ForEach-Object { $cmd=$null; try { $cmd=$_.CommandLine } catch { $cmd=$null }; [pscustomobject]@{ pid=[int]$_.ProcessId; name=[string]$_.Name; working_set_bytes=[double]$_.WorkingSetSize; command_line=$cmd } }; " \
         "$procs | ConvertTo-Json -Compress -Depth 4"
    try:
        data = _ps_json(ps, timeout_s=timeout_s)
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise RuntimeError('process_snapshot_invalid_json')
        rows = []
        for item in data:
            if not isinstance(item, dict):
                continue
            rows.append({
                'pid': item.get('pid'),
                'name': item.get('name'),
                'cpu_pct': None,
                'cpu_pct_status': 'UNAVAILABLE',
                'cpu_pct_reason': 'process_cpu_requires_delta_sampler',
                'memory_bytes': item.get('working_set_bytes'),
                'memory_status': 'OK' if item.get('working_set_bytes') is not None else 'UNAVAILABLE',
                'command_line': item.get('command_line'),
                'command_line_status': 'OK' if item.get('command_line') else 'UNAVAILABLE',
            })
        rows_mem = sorted(rows, key=lambda r: float(r.get('memory_bytes') or 0.0), reverse=True)[:top_n]
        rows_cpu = rows_mem[:]
        return {
            'collector_status': 'OK',
            'total_process_count': len(rows),
            'top_memory': rows_mem,
            'top_cpu': rows_cpu,
            'limitation': '30s process snapshots cannot prove absence of short-lived activity between snapshots',
        }
    except Exception as e:
        return {
            'collector_status': 'ERROR',
            'error': f'process_snapshot:{type(e).__name__}:{e}',
            'total_process_count': None,
            'top_memory': [],
            'top_cpu': [],
            'limitation': '30s process snapshots cannot prove absence of short-lived activity between snapshots',
        }
