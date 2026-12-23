"""Workstream C per-package benchmark worker.

Runs inside a clean venv that contains exactly one tokenizer. It never imports
package source from the repository. Modes:

  warm  load snapshot, discard warmup reps, then record N measured reps
  cold  fresh process: measure import, snapshot load, first encode, first decode

The worker enforces a process-level network block, checks workload and snapshot
hashes, records process-wide CPU times (Windows GetProcessTimes) and working
set / peak working set (Windows GetProcessMemoryInfo), and emits JSON.

CPU is process-wide, not tokenizer-isolated. Tokenizer-isolated CPU/RSS is
recorded as NOT_AVAILABLE, per the benchmark lock.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

# --------------------------------------------------------------------------
# process measurement
# --------------------------------------------------------------------------
class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _meminfo() -> tuple[int | None, int | None]:
    if os.name != "nt":
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            return ru.ru_maxrss * 1024, ru.ru_maxrss * 1024
        except Exception:
            return None, None
    try:
        from ctypes import wintypes
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        c = _PMC()
        c.cb = ctypes.sizeof(c)
        if fn(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return int(c.WorkingSetSize), int(c.PeakWorkingSetSize)
    except Exception:
        pass
    return None, None


def process_cpu_times() -> tuple[float, float]:
    """Return (user_seconds, system_seconds) for this process."""
    if os.name != "nt":
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return float(ru.ru_utime), float(ru.ru_stime)
    try:
        k32 = ctypes.windll.kernel32
        k32.GetProcessTimes.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME),
        ]
        k32.GetProcessTimes.restype = ctypes.c_int
        create, exit_, kernel, user = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        ok = k32.GetProcessTimes(k32.GetCurrentProcess(), ctypes.byref(create),
                                 ctypes.byref(exit_), ctypes.byref(kernel), ctypes.byref(user))
        if ok:
            def secs(ft):
                return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
            return secs(user), secs(kernel)
    except Exception:
        pass
    return float("nan"), float("nan")


_SAMPLES: list[dict] = []
_STOP = threading.Event()


def _sampler(interval: float = 1.0) -> None:
    t0 = time.perf_counter()
    while not _STOP.wait(interval):
        u, s = process_cpu_times()
        ws, _ = _meminfo()
        _SAMPLES.append({"t_rel_s": round(time.perf_counter() - t0, 3),
                         "cpu_user_s": u, "cpu_system_s": s,
                         "working_set_bytes": ws})


def start_sampler() -> None:
    threading.Thread(target=_sampler, daemon=True).start()


def stop_sampler() -> dict:
    _STOP.set()
    ws, peak = _meminfo()
    return {
        "sampling_interval_seconds": 1.0,
        "samples": list(_SAMPLES),
        "final_working_set_bytes": ws,
        "peak_rss_bytes": peak,
        "rss_source": ("windows_GetProcessMemoryInfo_PeakWorkingSetSize"
                       if os.name == "nt" else "getrusage"),
        "cpu_source": ("windows_GetProcessTimes_user_and_kernel"
                       if os.name == "nt" else "getrusage"),
        "tokenizer_isolated_cpu": "NOT_AVAILABLE",
        "tokenizer_isolated_memory": "NOT_AVAILABLE",
    }


# --------------------------------------------------------------------------
# hashing / io
# --------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def prov(dist: str) -> dict:
    import importlib.metadata as md
    rec = {"sys_executable": sys.executable, "cwd": os.getcwd()}
    d = md.distribution(dist)
    rec["dist_name"] = d.metadata.get("Name")
    rec["dist_version"] = d.metadata.get("Version")
    try:
        rec["direct_url"] = json.loads(d.read_text("direct_url.json") or "null")
    except Exception:
        rec["direct_url"] = None
    return rec


# --------------------------------------------------------------------------
# adapters (identical contracts to Workstream B)
# --------------------------------------------------------------------------
class RTFAdapter:
    name = "rtf_canonical"
    package = "relational-token-framework"
    kind = "canonical_typed_atom"

    def __init__(self):
        import rtf
        from rtf import CanonicalTokenizer
        self.mod = rtf
        self.cls = CanonicalTokenizer
        self.version = getattr(rtf, "__version__", "unknown")
        self.module_file = str(Path(rtf.__file__).resolve())

    def load(self, path: str):
        self.tok = self.cls.load(str(path))
        return self

    def encode(self, text: str):
        return list(self.tok.encode_text(text))

    def decode(self, ids):
        return list(self.tok.decode(ids))


class NRTFAdapter:
    name = "nrtf_cleanroom"
    package = "nrtf-aww-cleanroom-prototype"
    kind = "atomic_whole_word"

    def __init__(self):
        import nrtf_aww_cleanroom as m
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        self.mod = m
        self.cls = AwwCleanroomTokenizer
        self.cfg = AwwTokenizerConfig
        self.version = getattr(m, "__version__", "unknown")
        self.module_file = str(Path(m.__file__).resolve())

    def load(self, path: str):
        self.tok = self.cls.load(str(path))
        return self

    def encode(self, text: str):
        return list(self.tok.encode(text, add_eos=True))

    def decode(self, ids):
        return self.tok.decode(ids, skip_special=True, stop_at_eos=True)


def make_adapter(name: str):
    return RTFAdapter() if name == "rtf" else NRTFAdapter()


def decoded_chars(dec) -> int:
    if isinstance(dec, str):
        return len(dec)
    return sum(len(x) for x in dec)


# --------------------------------------------------------------------------
# network guard
# --------------------------------------------------------------------------
def install_network_guard() -> str:
    import socket

    def blocked(*_a, **_k):
        raise RuntimeError("NETWORK_BLOCKED_DURING_BENCHMARK")

    socket.socket.connect = lambda self, address: blocked()
    socket.socket.connect_ex = lambda self, address: blocked()
    socket.create_connection = blocked
    return "PROCESS_SOCKET_BLOCK"


def load_workload(path: str, expected_sha: str) -> list[str]:
    p = Path(path)
    actual = sha256_file(p)
    if expected_sha and actual.lower() != expected_sha.lower():
        raise SystemExit(f"workload hash mismatch: {actual} != {expected_sha}")
    wl = json.loads(p.read_text(encoding="utf-8"))
    return wl["texts"]


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def mode_warm(args) -> dict:
    texts = load_workload(args.workload, args.expected_workload_sha256)
    guard = install_network_guard()

    t_i0 = time.perf_counter_ns()
    ad = make_adapter(args.adapter)
    import_ns = time.perf_counter_ns() - t_i0

    t_l0 = time.perf_counter_ns()
    ad.load(args.snapshot)
    load_ns = time.perf_counter_ns() - t_l0

    for _ in range(args.warmup):
        for t in texts:
            ad.decode(ad.encode(t))
    gc.collect()

    start_sampler()
    u_cell0, s_cell0 = process_cpu_times()
    wall_cell0 = time.perf_counter_ns()
    reps = []
    for i in range(args.reps):
        gc.collect()
        u0, s0 = process_cpu_times()
        w0, _ = _meminfo()
        gc_enabled = gc.isenabled()
        t0 = time.perf_counter_ns()
        ids = [ad.encode(t) for t in texts]
        t1 = time.perf_counter_ns()
        dec = [ad.decode(x) for x in ids]
        t2 = time.perf_counter_ns()
        u1, s1 = process_cpu_times()
        w1, peak = _meminfo()
        token_count = sum(len(x) for x in ids)
        dchars = sum(decoded_chars(d) for d in dec)
        reps.append({
            "rep": i,
            "encode_ns": t1 - t0,
            "decode_ns": t2 - t1,
            "e2e_ns": t2 - t0,
            "token_count": token_count,
            "decoded_chars": dchars,
            "cpu_user_s": u1 - u0,
            "cpu_system_s": s1 - s0,
            "working_set_start_bytes": w0,
            "working_set_end_bytes": w1,
            "peak_rss_bytes": peak,
            "gc_enabled_during_rep": gc_enabled,
        })
        del ids, dec
    wall_cell1 = time.perf_counter_ns()
    u_cell1, s_cell1 = process_cpu_times()
    mem = stop_sampler()
    cell = {
        "cpu_user_s": u_cell1 - u_cell0,
        "cpu_system_s": s_cell1 - s_cell0,
        "wall_ns": wall_cell1 - wall_cell0,
        "cpu_resolution_note": ("Windows GetProcessTimes resolves to ~15.6 ms; "
                                "cell-level CPU is the reliable aggregate"),
    }
    return {
        "mode": "warm",
        "adapter": ad.name,
        "kind": ad.kind,
        "package": ad.package,
        "package_version": ad.version,
        "module_file": ad.module_file,
        "provenance": prov(ad.package),
        "network_guard": guard,
        "workload_id": args.workload_id,
        "workload_sha256": sha256_file(Path(args.workload)),
        "snapshot_sha256": sha256_file(Path(args.snapshot)),
        "n_docs": len(texts),
        "total_chars": sum(len(t) for t in texts),
        "total_utf8_bytes": sum(len(t.encode("utf-8")) for t in texts),
        "import_ns": import_ns,
        "load_ns": load_ns,
        "warmup_reps": args.warmup,
        "measured_reps": args.reps,
        "cell_cpu": cell,
        "reps": reps,
        "memory": mem,
        "timer": time.get_clock_info("perf_counter").__dict__,
    }


def mode_cold(args) -> dict:
    texts = load_workload(args.workload, args.expected_workload_sha256)
    guard = install_network_guard()
    w0, _ = _meminfo()
    u0, s0 = process_cpu_times()

    t0 = time.perf_counter_ns()
    ad = make_adapter(args.adapter)
    t1 = time.perf_counter_ns()
    ad.load(args.snapshot)
    t2 = time.perf_counter_ns()
    ids = [ad.encode(t) for t in texts]
    t3 = time.perf_counter_ns()
    dec = [ad.decode(x) for x in ids]
    t4 = time.perf_counter_ns()

    u1, s1 = process_cpu_times()
    ws, peak = _meminfo()
    return {
        "mode": "cold",
        "adapter": ad.name,
        "kind": ad.kind,
        "package": ad.package,
        "package_version": ad.version,
        "module_file": ad.module_file,
        "provenance": prov(ad.package),
        "network_guard": guard,
        "workload_id": args.workload_id,
        "workload_sha256": sha256_file(Path(args.workload)),
        "snapshot_sha256": sha256_file(Path(args.snapshot)),
        "n_docs": len(texts),
        "total_chars": sum(len(t) for t in texts),
        "total_utf8_bytes": sum(len(t.encode("utf-8")) for t in texts),
        "import_ns": t1 - t0,
        "load_ns": t2 - t1,
        "first_encode_ns": t3 - t2,
        "first_decode_ns": t4 - t3,
        "worker_total_ns": t4 - t0,
        "token_count": sum(len(x) for x in ids),
        "decoded_chars": sum(decoded_chars(d) for d in dec),
        "cpu_user_s": u1 - u0,
        "cpu_system_s": s1 - s0,
        "working_set_start_bytes": w0,
        "working_set_end_bytes": ws,
        "peak_rss_bytes": peak,
        "rss_source": ("windows_GetProcessMemoryInfo_PeakWorkingSetSize"
                       if os.name == "nt" else "getrusage"),
        "cpu_source": ("windows_GetProcessTimes_user_and_kernel"
                       if os.name == "nt" else "getrusage"),
        "tokenizer_isolated_cpu": "NOT_AVAILABLE",
        "tokenizer_isolated_memory": "NOT_AVAILABLE",
        "timer": time.get_clock_info("perf_counter").__dict__,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "cold"])
    ap.add_argument("--adapter", required=True, choices=["rtf", "nrtf"])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--workload-id", required=True)
    ap.add_argument("--expected-workload-sha256", default="")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_all = time.perf_counter_ns()
    rec = mode_warm(args) if args.mode == "warm" else mode_cold(args)
    rec = dict(rec)
    rec["worker_process_wall_ns"] = time.perf_counter_ns() - t_all
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "mode": rec["mode"], "adapter": rec["adapter"],
                      "workload_id": rec["workload_id"], "out": args.out}))


if __name__ == "__main__":
    main()
