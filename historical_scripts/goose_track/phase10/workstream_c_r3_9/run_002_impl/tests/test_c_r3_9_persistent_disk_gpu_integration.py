import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run002_windows_persistent_responder as responder
from run002_windows_persistent_responder import handle_request
from run002_windows_collectors import (
    metric_error,
    metric_ok,
    metric_unavailable,
)
from run002_persistent_windows_backend import (
    make_disk_worker_from_session,
)


class FakePersistentDiskReader:
    def __init__(self, values):
        self.values = iter(values)
        self.initialized = 0
        self.closed = 0

    def initialize(self):
        self.initialized += 1

    def read(self):
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed += 1


def test_persistent_disk_handler_initializes_then_returns_separate_metrics():
    reader = FakePersistentDiskReader([
        {
            "disk_read_bytes_per_s": 12.5,
            "disk_write_bytes_per_s": 34.5,
            "disk_util_pct": 4.0,
            "disk_util_note": "source=PhysicalDisk_%IdleTime_derived;not_saturation",
        },
    ])
    collector = responder.PersistentWindowsDiskCollector(
        reader_factory=lambda: reader,
    )

    first = collector.collect({})
    second = collector.collect({})
    collector.close()

    assert first["status"] == "UNAVAILABLE"
    assert first["error"] == "disk_counter_initializing"
    assert second["disk_read_bytes_per_s"] == 12.5
    assert second["disk_write_bytes_per_s"] == 34.5
    assert second["disk_util_pct"] == 4.0
    assert "not_saturation" in second["disk_util_note"]
    assert reader.initialized == 1
    assert reader.closed == 1


def test_persistent_disk_handler_preserves_reader_failure_without_zero():
    reader = FakePersistentDiskReader([RuntimeError("counter_timeout")])
    collector = responder.PersistentWindowsDiskCollector(
        reader_factory=lambda: reader,
    )

    assert collector.collect({})["status"] == "UNAVAILABLE"
    result = collector.collect({})

    assert result["status"] == "ERROR"
    assert "counter_timeout" in result["error"]
    assert result.get("disk_read_bytes_per_s") is None
    assert result.get("disk_write_bytes_per_s") is None


def test_pdh_reader_uses_exact_single_backslash_physicaldisk_paths(monkeypatch):
    from run002_windows_collectors import _PdhDiskReader

    added_paths = []

    class FakePDH:
        def PdhOpenQueryW(self, *args):
            q = args[-1]
            q._obj.value = 123
            return 0

        def PdhAddEnglishCounterW(self, query, path, userdata, handle):
            added_paths.append(path)
            handle._obj.value = len(added_paths) + 100
            return 0

        def PdhCollectQueryData(self, query):
            return 0

        def PdhGetFormattedCounterValue(self, handle, fmt, ctype, value):
            value.contents.CStatus = 0
            value.contents.doubleValue = 42.0
            return 0

        def PdhCloseQuery(self, query):
            return 0

    monkeypatch.setattr("run002_windows_collectors.ctypes.WinDLL", lambda *a, **k: FakePDH())
    reader = _PdhDiskReader()
    reader.initialize()
    assert added_paths == [
        chr(92) + 'PhysicalDisk(_Total)' + chr(92) + 'Disk Read Bytes/sec',
        chr(92) + 'PhysicalDisk(_Total)' + chr(92) + 'Disk Write Bytes/sec',
        chr(92) + 'PhysicalDisk(_Total)' + chr(92) + '% Idle Time',
    ]
    # verify actual string values have single leading backslash and single separators
    assert added_paths[0].startswith(chr(92) + chr(92)) is False
    assert added_paths[0] == chr(92) + 'PhysicalDisk(_Total)' + chr(92) + 'Disk Read Bytes/sec'
    assert added_paths[1] == chr(92) + 'PhysicalDisk(_Total)' + chr(92) + 'Disk Write Bytes/sec'
    assert added_paths[2] == chr(92) + 'PhysicalDisk(_Total)' + chr(92) + '% Idle Time'
    reader.close()


def test_windows_handlers_wire_gpu_metrics_and_explicit_unavailable(monkeypatch):
    class FakeDisk:
        def collect(self, args):
            return {"status": "UNAVAILABLE", "error": "disk_not_configured"}

        def close(self):
            pass

    class FakeGpu:
        def collect(self, timeout_s=5.0):
            return {
                "gpu_util_pct": metric_ok(7.0, "pct"),
                "gpu_memory_util_pct": metric_ok(8.0, "pct"),
                "gpu_memory_used_bytes": metric_ok(1024.0, "bytes"),
                "gpu_memory_total_bytes": metric_ok(2048.0, "bytes"),
            }

    monkeypatch.setattr(responder, "PersistentWindowsDiskCollector", lambda: FakeDisk())
    monkeypatch.setattr(responder, "WindowsGpuCollector", lambda: FakeGpu())
    handlers = responder.build_windows_handlers()

    disk = handle_request({"id": "d", "op": "collect_disk", "args": {}}, handlers=handlers)
    gpu = handle_request({"id": "g", "op": "collect_gpu", "args": {}}, handlers=handlers)

    assert disk["status"] == "UNAVAILABLE"
    assert gpu["status"] == "OK"
    assert gpu["payload"]["gpu_util_pct"] == 7.0
    assert gpu["payload"]["gpu_memory_total_bytes"] == 2048.0


@pytest.mark.parametrize(
    ("reading", "expected_status"),
    [
        (
            {
                "gpu_util_pct": metric_unavailable("nvidia_smi_not_found", "pct"),
                "gpu_memory_util_pct": metric_unavailable("nvidia_smi_not_found", "pct"),
            },
            "UNAVAILABLE",
        ),
        (
            {
                "gpu_util_pct": metric_error("nvidia_smi_malformed_output", "pct"),
                "gpu_memory_util_pct": metric_error("nvidia_smi_malformed_output", "pct"),
            },
            "ERROR",
        ),
    ],
)
def test_windows_gpu_handler_preserves_unavailable_and_error(reading, expected_status):
    class FakeGpu:
        def collect(self, timeout_s=5.0):
            return reading

    handlers = responder.build_windows_handlers(
        disk_collector=type("D", (), {"collect": lambda self, args: {"status": "UNAVAILABLE", "error": "na"}})(),
        gpu_collector=FakeGpu(),
    )
    result = handle_request({"id": "g", "op": "collect_gpu", "args": {}}, handlers=handlers)

    assert result["status"] == expected_status
    assert result.get("payload", {}).get("status") == expected_status
    assert all(value is not None for value in [result.get("error")])


def test_responder_maps_error_payload_to_error_response():
    result = handle_request(
        {"id": "e", "op": "collect_gpu", "args": {}},
        handlers={"collect_gpu": lambda args: {"status": "ERROR", "error": "malformed_output"}},
    )

    assert result["status"] == "ERROR"
    assert result["id"] == "e"
    assert result["error"] == "malformed_output"
    assert result["payload"]["status"] == "ERROR"


def test_backend_preserves_disk_unavailable_without_turning_it_into_zero():
    class FakeSession:
        def start(self):
            pass

        def stop(self):
            pass

        def request(self, op, args, timeout_s):
            assert op == "collect_disk"
            return {
                "id": "d",
                "status": "UNAVAILABLE",
                "error": "disk_counter_initializing",
                "payload": {"status": "UNAVAILABLE", "error": "disk_counter_initializing"},
            }

    worker = make_disk_worker_from_session(FakeSession())
    worker.start()
    result = worker.collect()
    worker.stop()

    assert result["disk_read_bytes_per_s"].status == "UNAVAILABLE"
    assert result["disk_read_bytes_per_s"].value is None
    assert result["disk_write_bytes_per_s"].value is None
