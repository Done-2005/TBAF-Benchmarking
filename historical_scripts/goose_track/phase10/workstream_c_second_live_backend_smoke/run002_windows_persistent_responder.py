"""Persistent Windows JSONL responder (bounded protocol implementation).

This module implements the responder-side protocol for PersistentJsonlSubprocessSession.
It is NOT started by tests in this task. It contains no live monitoring loop.

Protocol (newline-delimited JSON over stdin/stdout):
- Request:  {"id":"<uuid>","op":"<name>","args":{...}}
- Response: {"id":"<uuid>","status":"OK","payload":{...}}
            {"id":"<uuid>","status":"ERROR","error":"...","error_type":"..."}
            {"id":"<uuid>","status":"UNAVAILABLE","error":"...","payload":{...optional}}

Rules:
- stdout: protocol responses only (one JSON object per line).
- stderr: diagnostics only.
- malformed/unknown request: emit explicit ERROR response when request id is known; otherwise
  emit ERROR with id null and continue.
- no per-request PowerShell/process creation inside handler logic.
- process snapshots must not include command lines or unnecessary fields.
- disk read/write throughput remain separate; raw counters require monotonic sample time and
  baseline initialization/failure semantics in collector layer.
- GPU returns UNAVAILABLE unless a reliable injected collector is provided.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, TextIO
import json
import sys
import traceback

from run002_windows_collectors import (
    PersistentWindowsDiskCollector,
    WindowsGpuCollector,
)


SUPPORTED_OPS = ("collect_disk", "collect_process_snapshot", "collect_gpu", "ping", "shutdown")


def _err(request_id: Any, error: str, *, error_type: str = "error", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": request_id, "status": "ERROR", "error": str(error), "error_type": str(error_type)}
    if payload is not None:
        out["payload"] = payload
    return out


def _unavailable(request_id: Any, error: str, *, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": request_id, "status": "UNAVAILABLE", "error": str(error)}
    if payload is not None:
        out["payload"] = payload
    return out


def _ok(request_id: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": request_id, "status": "OK", "payload": payload}


def _sanitize_process_snapshot(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("process_payload_not_object")
    def sanitize(rows: Any):
        out = []
        for r in (rows or []):
            if not isinstance(r, dict):
                continue
            out.append({
                "pid": r.get("pid"),
                "name": r.get("name"),
                "memory_bytes": r.get("memory_bytes"),
                "memory_status": r.get("memory_status", "UNAVAILABLE" if r.get("memory_bytes") is None else "OK"),
                "cpu_pct": r.get("cpu_pct"),
                "cpu_pct_status": r.get("cpu_pct_status", "UNAVAILABLE"),
            })
        return out
    allowed = {
        "total_process_count": payload.get("total_process_count"),
        "top_cpu": sanitize(payload.get("top_cpu")),
        "top_memory": sanitize(payload.get("top_memory")),
    }
    # preserve explicitly safe diagnostic fields if present
    for k in ("collection_duration_ms", "status_note"):
        if k in payload:
            allowed[k] = payload.get(k)
    return allowed


def handle_request(req: Any, *, handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None) -> Dict[str, Any]:
    handlers = handlers or {}
    if not isinstance(req, dict):
        return _err(None, "request_not_object", error_type="invalid_request")
    req_id = req.get("id")
    if not isinstance(req_id, str) or not req_id:
        return _err(req_id if isinstance(req_id, str) else None, "missing_or_invalid_request_id", error_type="invalid_request")
    op = req.get("op")
    if not isinstance(op, str) or not op:
        return _err(req_id, "missing_or_invalid_op", error_type="invalid_request")
    args = req.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return _err(req_id, "invalid_args_not_object", error_type="invalid_request")

    if op == "ping":
        return _ok(req_id, {"pong": True})

    if op == "shutdown":
        return _ok(req_id, {"shutdown": True})

    if op not in handlers:
        if op in ("collect_disk", "collect_process_snapshot", "collect_gpu"):
            return _unavailable(req_id, f"handler_not_configured:{op}")
        return _err(req_id, f"unknown_op:{op}", error_type="unknown_op")

    try:
        payload = handlers[op](args)
    except Exception as e:
        return _err(req_id, f"handler_exception:{type(e).__name__}:{e}", error_type="handler_exception")

    if not isinstance(payload, dict):
        return _err(req_id, "handler_payload_not_object", error_type="invalid_handler_payload")

    # normalize known ops
    try:
        if op == "collect_process_snapshot":
            payload = _sanitize_process_snapshot(payload)
        elif op == "collect_disk":
            # pass-through dict but ensure it is JSON-safe-ish by leaving as-is; caller owns schema
            pass
        elif op == "collect_gpu":
            # explicit unavailable shape allowed
            pass
    except Exception as e:
        return _err(req_id, f"response_normalization_error:{type(e).__name__}:{e}", error_type="normalization_error")

    # allow handlers to signal explicit non-OK states without turning them into
    # a successful response carrying an error-shaped payload.
    if payload.get("status") == "UNAVAILABLE":
        reason = payload.get("error") or payload.get("reason") or "unavailable"
        return _unavailable(req_id, str(reason), payload=payload)
    if payload.get("status") == "ERROR":
        reason = payload.get("error") or payload.get("reason") or "collector_error"
        return _err(req_id, str(reason), error_type="collector_error", payload=payload)
    return _ok(req_id, payload)


def serve_jsonl(*, stdin: TextIO, stdout: TextIO, stderr: TextIO, handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None,
                max_line_bytes: int = 1024 * 1024) -> None:
    """Serve JSONL requests until EOF or shutdown response requested.

    No unbounded buffering: uses readline() line boundaries; oversize lines rejected.
    Diagnostics go to stderr only.
    """
    for raw_line in stdin:
        try:
            if raw_line is None:
                break
            if len(raw_line.encode('utf-8', errors='replace')) > max_line_bytes:
                resp = _err(None, 'request_line_too_large', error_type='invalid_request')
                stdout.write(json.dumps(resp, separators=(',', ':'), ensure_ascii=False) + '\n')
                stdout.flush()
                continue
            line = raw_line.rstrip('\n').rstrip('\r')
            if line == '':
                continue
            try:
                req = json.loads(line)
            except Exception as e:
                stderr.write(f"malformed_json:{e}\n")
                stderr.flush()
                resp = _err(None, f"malformed_json:{type(e).__name__}", error_type='invalid_json')
                stdout.write(json.dumps(resp, separators=(',', ':'), ensure_ascii=False) + '\n')
                stdout.flush()
                continue
            resp = handle_request(req, handlers=handlers)
            stdout.write(json.dumps(resp, separators=(',', ':'), ensure_ascii=False) + '\n')
            stdout.flush()
            # shutdown after responding
            if isinstance(req, dict) and req.get('op') == 'shutdown' and resp.get('status') == 'OK':
                return
        except Exception as e:
            stderr.write('responder_loop_error:' + ''.join(traceback.format_exception_only(type(e), e)))
            stderr.flush()
            try:
                resp = _err(None, f"responder_loop_error:{type(e).__name__}:{e}", error_type='loop_error')
                stdout.write(json.dumps(resp, separators=(',', ':'), ensure_ascii=False) + '\n')
                stdout.flush()
            except Exception:
                return


def build_default_handlers(*, disk_collector: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
                           process_collector: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
                           gpu_collector: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Build handlers. By default returns UNAVAILABLE for real system collectors.

    Real Windows collection functions can be injected by a launcher; they must not spawn
    a fresh PowerShell/process per request.
    """
    handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
    if disk_collector is not None:
        handlers['collect_disk'] = disk_collector
    else:
        handlers['collect_disk'] = lambda args: {'status': 'UNAVAILABLE', 'error': 'disk_collector_not_configured'}
    if process_collector is not None:
        handlers['collect_process_snapshot'] = process_collector
    else:
        handlers['collect_process_snapshot'] = lambda args: {'status': 'UNAVAILABLE', 'error': 'process_collector_not_configured'}
    if gpu_collector is not None:
        handlers['collect_gpu'] = gpu_collector
    else:
        handlers['collect_gpu'] = lambda args: {'status': 'UNAVAILABLE', 'error': 'gpu_collector_not_configured'}
    return handlers


def _metric_readings_to_payload(readings: Dict[str, Any]) -> Dict[str, Any]:
    """Convert MetricReading values to the numeric responder payload contract."""
    if not isinstance(readings, dict):
        return {"status": "ERROR", "error": "collector_result_not_object"}
    errors = [
        (name, value)
        for name, value in readings.items()
        if getattr(value, "status", None) == "ERROR"
    ]
    unavailable = [
        (name, value)
        for name, value in readings.items()
        if getattr(value, "status", None) == "UNAVAILABLE"
    ]
    if errors:
        name, value = errors[0]
        return {
            "status": "ERROR",
            "error": f"{name}:{getattr(value, 'error', None) or 'collector_error'}",
        }
    if unavailable:
        name, value = unavailable[0]
        return {
            "status": "UNAVAILABLE",
            "error": f"{name}:{getattr(value, 'error', None) or 'unavailable'}",
        }
    out: Dict[str, Any] = {}
    for name, value in readings.items():
        if not hasattr(value, "value"):
            return {"status": "ERROR", "error": f"{name}:invalid_metric_reading"}
        out[name] = value.value
    return out


def build_windows_handlers(
    *,
    disk_collector: Optional[Any] = None,
    gpu_collector: Optional[Any] = None,
) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Build explicit live Windows handlers for the persistent responder.

    This factory is not called by the default-deny entrypoint.  The caller must
    explicitly select the Windows-enabled entrypoint mode.  Disk uses one native
    PDH query session; GPU uses bounded, read-only nvidia-smi invocations.
    """
    disk = disk_collector if disk_collector is not None else PersistentWindowsDiskCollector()
    gpu = gpu_collector if gpu_collector is not None else WindowsGpuCollector()

    def collect_disk(args: Dict[str, Any]) -> Dict[str, Any]:
        return disk.collect(args)

    def collect_gpu(args: Dict[str, Any]) -> Dict[str, Any]:
        timeout_s = 5.0
        if isinstance(args, dict) and args.get("timeout_s") is not None:
            timeout_s = float(args["timeout_s"])
        return _metric_readings_to_payload(gpu.collect(timeout_s=timeout_s))

    collect_disk._collector = disk
    collect_gpu._collector = gpu
    return {
        "collect_disk": collect_disk,
        "collect_process_snapshot": lambda args: {
            "status": "UNAVAILABLE",
            "error": "process_collector_not_configured",
        },
        "collect_gpu": collect_gpu,
    }


def close_windows_handlers(handlers: Dict[str, Callable[..., Any]]) -> None:
    """Close stateful Windows collectors held by a handler set."""
    for handler in handlers.values():
        owner = getattr(handler, "_collector", None) or getattr(handler, "__self__", None)
        close = getattr(owner, "close", None)
        if callable(close):
            close()


def main(argv: Optional[list[str]] = None) -> int:
    # Default-deny remains in force.  Live Windows handlers require an explicit
    # command-line opt-in by a separately authorized launcher.
    args = list(argv if argv is not None else sys.argv[1:])
    live_windows = "--enable-windows-telemetry" in args
    handlers = build_windows_handlers() if live_windows else build_default_handlers()
    try:
        serve_jsonl(stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr, handlers=handlers)
    finally:
        if live_windows:
            close_windows_handlers(handlers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
