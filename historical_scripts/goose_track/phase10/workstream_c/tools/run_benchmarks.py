"""Workstream C benchmark orchestrator.

Verifies frozen inputs, captures the environment lock, performs the 60-second
idle observation, executes the preregistered interleaved schedule in separate
clean-venv subprocesses, and records every command and raw result.

Never overwrites a run: uses raw/run_001, run_002, ...
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RESEARCH = WS.parents[2]
REPO = RESEARCH.parent
P10 = RESEARCH / "evidence" / "phase10"
WB = P10 / "workstream_b"
APPROVED = RESEARCH / "evidence" / "phase9" / "stage_d" / "datasets" / "corpus.json"

RTF_PY = Path(r"C:\Users\Done m s\AppData\Local\Temp\opencode\phase10_a\venv_rtf_022rc1\Scripts\python.exe")
NRTF_PY = Path(r"C:\Users\Done m s\AppData\Local\Temp\opencode\phase10_a\venv_nrtf_cleanroom\Scripts\python.exe")
RTF_SNAP_SRC = WB / "rtf" / "snapshot_rtf.json"
NRTF_SNAP_SRC = WB / "nrtf" / "snapshot_nrtf.json"
RTF_SNAP_SHA = "731e7389b67deb0946301f988bce761ea2f34060d3bd3c5427d59a140edb7ef5"
NRTF_SNAP_SHA = "ed2b81ff1c9bdb0a04209ad77f3fd380a3c618538ad74286c7df21c0fee75df2"
RTF_WHEEL = REPO / "RTF_NRTF_PHASE7_RTF_IMPLEMENTATION_001" / "dist_phase8" / "relational_token_framework-0.2.2rc1-py3-none-any.whl"
NRTF_WHEEL = REPO / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001" / "dist" / "nrtf_aww_cleanroom_prototype-0.1.0-py3-none-any.whl"
RTF_WHEEL_SHA = "e1ffdb9bbf8e62897508259ba26e4df0806aafb70e196a3f1118698a30204b64"
NRTF_WHEEL_SHA = "ce475cd380e04beaf452455b0790f353ae75675678816135b0bdfc6232f98c17"

PY = { "rtf": RTF_PY, "nrtf": NRTF_PY }
SNAP = { "rtf": WS / "models" / "snapshot_rtf.json", "nrtf": WS / "models" / "snapshot_nrtf.json" }
ADAPTER = { "rtf": "rtf", "nrtf": "nrtf" }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# Windows system CPU (GetSystemTimes)
# --------------------------------------------------------------------------
class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def system_cpu_times() -> tuple[float, float, float]:
    k32 = ctypes.windll.kernel32
    k32.GetSystemTimes.argtypes = [ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME)]
    k32.GetSystemTimes.restype = ctypes.c_int
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    if not k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    def secs(ft):
        return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
    return secs(idle), secs(kernel), secs(user)


def idle_observation(seconds: int) -> dict:
    samples = []
    prev = system_cpu_times()
    t0 = time.perf_counter()
    for i in range(seconds):
        time.sleep(1.0)
        cur = system_cpu_times()
        di = cur[0] - prev[0]
        dk = cur[1] - prev[1]
        du = cur[2] - prev[2]
        total = dk + du
        busy = total - di
        util = (busy / total * 100.0) if total > 0 else None
        samples.append({"t_rel_s": round(time.perf_counter() - t0, 3),
                        "system_cpu_utilization_pct": round(util, 3) if util is not None else None})
        prev = cur
    vals = [s["system_cpu_utilization_pct"] for s in samples if s["system_cpu_utilization_pct"] is not None]
    vals_sorted = sorted(vals)
    mean = sum(vals) / len(vals) if vals else None
    p95 = vals_sorted[min(len(vals_sorted) - 1, int(0.95 * len(vals_sorted)))] if vals else None
    return {
        "method": "windows_GetSystemTimes_1s_sampling",
        "duration_seconds": seconds,
        "sample_count": len(samples),
        "mean_cpu_pct": round(mean, 3) if mean is not None else None,
        "min_cpu_pct": min(vals) if vals else None,
        "max_cpu_pct": max(vals) if vals else None,
        "p95_cpu_pct": p95,
        "samples": samples,
    }


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def ps(command: str, timeout: int = 60) -> dict:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
        return {"command": command, "returncode": r.returncode,
                "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}
    except Exception as e:
        return {"command": command, "error": f"{type(e).__name__}: {e}"}


def venv_probe(which: str) -> dict:
    dist = "relational-token-framework" if which == "rtf" else "nrtf-aww-cleanroom-prototype"
    modname = "rtf" if which == "rtf" else "nrtf_aww_cleanroom"
    code = (
        "import json,sys,importlib.metadata as md;"
        f"import {modname} as m;"
        f"d=md.distribution({dist!r});"
        "u=None;"
        "\ntry:\n u=json.loads(d.read_text('direct_url.json') or 'null')\nexcept Exception: pass\n"
        "print(json.dumps({'sys_executable':sys.executable,'version':sys.version,"
        "'module_file':str(__import__('pathlib').Path(m.__file__).resolve()),"
        "'version_attr':getattr(m,'__version__',None),"
        "'dist_name':d.metadata.get('Name'),'dist_version':d.metadata.get('Version'),"
        "'direct_url':u}))"
    )
    r = subprocess.run([str(PY[which]), "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120)
    out = {"returncode": r.returncode, "stderr": r.stderr[-800:]}
    if r.returncode == 0 and r.stdout.strip():
        out.update(json.loads(r.stdout.strip().splitlines()[-1]))
    freeze = subprocess.run([str(PY[which]), "-m", "pip", "freeze", "--disable-pip-version-check"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    out["pip_freeze"] = [x for x in freeze.stdout.splitlines() if x.strip()]
    out["pip_freeze_returncode"] = freeze.returncode
    out["psutil_available"] = _has_mod(which, "psutil")
    return out


def _has_mod(which: str, mod: str) -> bool:
    r = subprocess.run([str(PY[which]), "-c", f"import {mod}"], capture_output=True, timeout=60)
    return r.returncode == 0


def environment_lock() -> dict:
    return {
        "schema": "phase10.workstream_c.environment_lock.v1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "host_python": sys.version,
            "host_python_executable": sys.executable,
            "cpu_model": ps("(Get-CimInstance Win32_Processor).Name"),
            "cpu_cores": ps("(Get-CimInstance Win32_Processor).NumberOfCores"),
            "cpu_logical": ps("(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors"),
            "total_ram_bytes": ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"),
            "power_scheme": ps("powercfg /getactivescheme"),
            "process_priority": ps("(Get-Process -Id $PID).PriorityClass"),
            "top_processes_by_cpu": ps("Get-Process | Sort-Object CPU -Descending | Select-Object -First 12 Name,Id,CPU,WorkingSet | ConvertTo-Json -Compress"),
        },
        "network_control": {
            "worker_guard": "PROCESS_SOCKET_BLOCK",
            "downloads_permitted": False,
            "firewall_modified": False,
            "note": "Each benchmark worker monkeypatches socket connect/create_connection/getaddrinfo to raise; no network I/O is performed.",
        },
        "cpu_sampling": {
            "primary_method": "psutil_process_sampling",
            "primary_available": False,
            "fallback_used": "windows_GetProcessTimes_user_and_kernel (per process) + windows_GetSystemTimes (system idle check)",
            "sampling_interval_seconds": 1.0,
            "tokenizer_isolated_cpu": "NOT_AVAILABLE",
        },
        "memory": {
            "process_rss": "windows_GetProcessMemoryInfo_WorkingSetSize_and_PeakWorkingSetSize",
            "tokenizer_isolated_memory": "NOT_AVAILABLE",
        },
        "timer": {"perf_counter": time.get_clock_info("perf_counter").__dict__},
        "packages": {
            "rtf": venv_probe("rtf"),
            "nrtf": venv_probe("nrtf"),
        },
        "expected_wheels": {
            "rtf": {"path": str(RTF_WHEEL), "sha256": RTF_WHEEL_SHA},
            "nrtf": {"path": str(NRTF_WHEEL), "sha256": NRTF_WHEEL_SHA},
        },
    }


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
def verify_inputs() -> dict:
    problems = []
    cm = load(WS / "CORPUS_MANIFEST.json")
    approved_actual = sha256_file(APPROVED)
    if approved_actual != cm["approved_corpus"]["sha256"]:
        problems.append(f"approved corpus hash mismatch: {approved_actual}")
    workload_checks = []
    for e in cm["workloads"]:
        p = WS / e["path"]
        if not p.exists():
            problems.append(f"missing workload {p}")
            continue
        actual = sha256_file(p)
        if actual != e["file_sha256"]:
            problems.append(f"workload file hash mismatch {e['workload_id']}: {actual}")
        workload_checks.append({"workload_id": e["workload_id"], "file_sha256": actual,
                                "content_sha256": e["content_sha256"], "n_docs": e["n_docs"],
                                "chars": e["chars"], "utf8_bytes": e["utf8_bytes"]})
    for which, src, exp in (("rtf", RTF_SNAP_SRC, RTF_SNAP_SHA), ("nrtf", NRTF_SNAP_SRC, NRTF_SNAP_SHA)):
        actual = sha256_file(src)
        if actual != exp:
            problems.append(f"{which} snapshot source hash mismatch: {actual}")
        dst = SNAP[which]
        if not dst.exists() or sha256_file(dst) != exp:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        if sha256_file(dst) != exp:
            problems.append(f"{which} snapshot copy hash mismatch")
    for which, p, exp in (("rtf", RTF_WHEEL, RTF_WHEEL_SHA), ("nrtf", NRTF_WHEEL, NRTF_WHEEL_SHA)):
        if not p.exists():
            problems.append(f"{which} wheel missing: {p}")
        elif sha256_file(p) != exp:
            problems.append(f"{which} wheel hash mismatch: {sha256_file(p)}")
    return {
        "ok": not problems,
        "problems": problems,
        "approved_corpus_sha256": approved_actual,
        "corpus_manifest_sha256": sha256_file(WS / "CORPUS_MANIFEST.json"),
        "corpus_manifest_entries_sha256": sha256_file(WS / "CORPUS_MANIFEST.sha256"),
        "workloads": workload_checks,
        "snapshots": {
            "rtf_source": str(RTF_SNAP_SRC), "rtf_sha256": sha256_file(RTF_SNAP_SRC),
            "rtf_copy": str(SNAP["rtf"]), "rtf_copy_sha256": sha256_file(SNAP["rtf"]),
            "nrtf_source": str(NRTF_SNAP_SRC), "nrtf_sha256": sha256_file(NRTF_SNAP_SRC),
            "nrtf_copy": str(SNAP["nrtf"]), "nrtf_copy_sha256": sha256_file(SNAP["nrtf"]),
        },
        "wheels": {"rtf": sha256_file(RTF_WHEEL), "nrtf": sha256_file(NRTF_WHEEL)},
    }


# --------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------
def build_schedule(plan: dict) -> list[dict]:
    entries = []
    for cell in plan["cells"]["warm"]:
        reps = int(cell["reps"])
        blocks = int(cell["blocks"])
        base = reps // blocks
        rem = reps % blocks
        for b in range(blocks):
            n = base + (1 if b < rem else 0)
            order = ["rtf", "nrtf"] if b % 2 == 0 else ["nrtf", "rtf"]
            for pos, tok in enumerate(order):
                entries.append({
                    "phase": "warm", "workload_id": cell["workload_id"],
                    "tokenizer": tok, "block": b, "order_position": pos,
                    "reps": n, "warmup": int(cell["warmup"]),
                    "timeout_seconds": int(cell["timeout_seconds"]),
                })
    for cell in plan["cells"]["cold"]:
        for r in range(int(cell["reps"])):
            order = ["rtf", "nrtf"] if r % 2 == 0 else ["nrtf", "rtf"]
            for pos, tok in enumerate(order):
                entries.append({
                    "phase": "cold", "workload_id": cell["workload_id"],
                    "tokenizer": tok, "rep": r, "order_position": pos,
                    "timeout_seconds": int(cell["timeout_seconds"]),
                })
    return entries


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------
def next_run_dir() -> Path:
    base = WS / "raw"
    i = 1
    while True:
        d = base / f"run_{i:03d}"
        if not d.exists():
            return d
        i += 1


def run_one(run_dir: Path, entry: dict, cm_by_id: dict, commands: list[dict]) -> dict:
    tok = entry["tokenizer"]
    wid = entry["workload_id"]
    wl_path = WS / "workloads" / f"{wid}.json"
    wl_sha = cm_by_id[wid]["file_sha256"]
    if entry["phase"] == "warm":
        out = run_dir / "warm" / tok / wid / f"block_{entry['block']:02d}.json"
        argv = [str(PY[tok]), str(WS / "tools" / "bench_worker.py"),
                "--mode", "warm", "--adapter", ADAPTER[tok],
                "--snapshot", str(SNAP[tok]), "--workload", str(wl_path),
                "--workload-id", wid, "--expected-workload-sha256", wl_sha,
                "--warmup", str(entry["warmup"]), "--reps", str(entry["reps"]),
                "--out", str(out)]
    else:
        out = run_dir / "cold" / tok / wid / f"rep_{entry['rep']:02d}.json"
        argv = [str(PY[tok]), str(WS / "tools" / "bench_worker.py"),
                "--mode", "cold", "--adapter", ADAPTER[tok],
                "--snapshot", str(SNAP[tok]), "--workload", str(wl_path),
                "--workload-id", wid, "--expected-workload-sha256", wl_sha,
                "--out", str(out)]
    tag = f"{tok}_{wid}_{entry['phase']}_" + (f"b{entry['block']}" if entry['phase'] == 'warm' else f"r{entry['rep']}")
    logdir = run_dir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    so = logdir / f"{tag}.stdout.txt"
    se = logdir / f"{tag}.stderr.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    timed_out = False
    try:
        with so.open("w", encoding="utf-8", newline="\n") as fo, se.open("w", encoding="utf-8", newline="\n") as fe:
            r = subprocess.run(argv, cwd=str(WS), stdout=fo, stderr=fe,
                               timeout=entry["timeout_seconds"])
        rc = r.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = None
    elapsed = time.perf_counter() - t0
    rec = {
        "phase": entry["phase"], "tokenizer": tok, "workload_id": wid,
        "block": entry.get("block"), "rep": entry.get("rep"),
        "order_position": entry["order_position"],
        "argv": argv, "cwd": str(WS), "timeout_seconds": entry["timeout_seconds"],
        "returncode": rc, "elapsed_seconds": round(elapsed, 6),
        "timed_out": timed_out,
        "stdout_log": str(so.relative_to(run_dir)), "stderr_log": str(se.relative_to(run_dir)),
        "output_json": str(out.relative_to(run_dir)) if out.exists() else None,
        "valid": bool(rc == 0 and out.exists() and not timed_out),
    }
    if rec["valid"]:
        try:
            rec["subprocess_wall_seconds_from_worker"] = load(out).get("worker_process_wall_ns", 0) / 1e9
        except Exception:
            rec["valid"] = False
    commands.append(rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--idle-seconds", type=int, default=60)
    ap.add_argument("--skip-idle", action="store_true")
    args = ap.parse_args()

    plan = load(WS / "BENCHMARK_PLAN_LOCK.json")
    plan_sha = sha256_file(WS / "BENCHMARK_PLAN_LOCK.json")
    ver = verify_inputs()
    if not ver["ok"]:
        print(json.dumps({"ok": False, "stage": "verify_inputs", "problems": ver["problems"]}, indent=2))
        sys.exit(1)
    env = environment_lock()
    dump(WS / "ENVIRONMENT_LOCK.json", env)

    idle = None
    if not args.skip_idle:
        idle = idle_observation(args.idle_seconds)
        dump(WS / "IDLE_OBSERVATION.json", idle)
    if args.prepare_only:
        print(json.dumps({"ok": True, "stage": "prepare", "verify": ver, "idle": idle,
                          "plan_sha256": plan_sha}, indent=2))
        return

    run_dir = next_run_dir()
    run_dir.mkdir(parents=True, exist_ok=False)
    cm_by_id = {e["workload_id"]: e for e in load(WS / "CORPUS_MANIFEST.json")["workloads"]}
    schedule = build_schedule(plan)
    dump(run_dir / "SCHEDULE.json", {"seeded": False, "order_rule": "alternating AB/BA by block/rep index",
                                     "entries": schedule})
    commands: list[dict] = []
    t_run0 = time.perf_counter()
    for i, entry in enumerate(schedule, 1):
        rec = run_one(run_dir, entry, cm_by_id, commands)
        print(f"[{i}/{len(schedule)}] {rec['phase']:4} {rec['tokenizer']:4} {rec['workload_id']:22} "
              f"{'OK' if rec['valid'] else 'INVALID'} {rec['elapsed_seconds']:.2f}s", flush=True)
    run_wall = time.perf_counter() - t_run0
    invalid = [c for c in commands if not c["valid"]]
    dump(run_dir / "COMMANDS.json", commands)
    dump(run_dir / "RUN_MANIFEST.json", {
        "schema": "phase10.workstream_c.run_manifest.v1",
        "run_id": run_dir.name,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "plan_lock": str(WS / "BENCHMARK_PLAN_LOCK.json"),
        "plan_lock_sha256": plan_sha,
        "verification": ver,
        "environment_lock": str(WS / "ENVIRONMENT_LOCK.json"),
        "environment_lock_sha256": sha256_file(WS / "ENVIRONMENT_LOCK.json"),
        "idle_observation": str(WS / "IDLE_OBSERVATION.json") if idle else None,
        "idle_observation_sha256": sha256_file(WS / "IDLE_OBSERVATION.json") if (WS / "IDLE_OBSERVATION.json").exists() else None,
        "schedule_sha256": sha256_file(run_dir / "SCHEDULE.json"),
        "schedule_entries": len(schedule),
        "commands": len(commands),
        "invalid_commands": len(invalid),
        "invalid": invalid,
        "run_wall_seconds": round(run_wall, 3),
        "status": "COMPLETED" if not invalid else "INVALID_INTERRUPTED",
    })
    print(json.dumps({"ok": not invalid, "run_dir": str(run_dir), "commands": len(commands),
                      "invalid": len(invalid), "run_wall_seconds": round(run_wall, 2)}, indent=2))


if __name__ == "__main__":
    main()
