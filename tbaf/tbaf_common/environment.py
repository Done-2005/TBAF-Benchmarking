"""Environment and hardware capture.

Every run records the environment that produced it. Optional dependencies
(torch, psutil) are probed defensively; their absence is recorded as
``available: false`` rather than raising.
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _total_memory_bytes() -> int | None:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullTotalPhys)
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return int(page_size) * int(pages)
    except Exception:  # pragma: no cover - platform specific
        return None


def _which(name: str) -> str | None:
    return shutil.which(name)


def _pip_freeze() -> list[str]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            return [f"NOT AVAILABLE: pip freeze exited {result.returncode}"]
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except Exception as exc:  # pragma: no cover - environment specific
        return [f"NOT AVAILABLE: {type(exc).__name__}: {exc}"]


def _torch_info() -> dict[str, Any]:
    try:
        import torch  # noqa: PLC0415

        info: dict[str, Any] = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        }
        if torch.cuda.is_available():
            info["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        return info
    except Exception as exc:  # pragma: no cover - optional dependency
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def collect_environment(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve() if project_root is not None else None
    return {
        "captured_at": utc_now(),
        "python": {
            "version": sys.version,
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "ver": list(sys.version_info[:3]),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
        },
        "working_directory": os.getcwd(),
        "project_root": str(root) if root is not None else None,
        "environment_variables": {
            key: os.environ.get(key)
            for key in ("PYTHONHASHSEED", "PYTHONIOENCODING", "PYTHONUTF8", "OMP_NUM_THREADS")
        },
        "tools": {
            "python": sys.executable,
            "py_launcher": _which("py"),
            "git": _which("git"),
        },
        "packages": _pip_freeze(),
        "torch": _torch_info(),
    }


def collect_hardware() -> dict[str, Any]:
    return {
        "captured_at": utc_now(),
        "cpu": {
            "logical_cores": os.cpu_count(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "memory": {
            "total_bytes": _total_memory_bytes(),
        },
        "gpu": _torch_info(),
        "note": "CPU/memory values are point-in-time host observations, not benchmarked hardware specifications.",
    }
