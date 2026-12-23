"""Report builder for run_002 (C-R3.2). No execution."""
from __future__ import annotations
from typing import Any, Dict


def build_report(analysis_result: Dict[str, Any], *, provenance: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(analysis_result, dict):
        raise ValueError("analysis_result must be object")
    report = dict(analysis_result)
    report["schema"] = "phase10.workstream_c.run_002.report.v1"
    report["provenance_bindings"] = provenance
    report["run_002_authorization"] = "NONE"
    report["pilot_authorization"] = "NOT_GRANTED"
    report["execution_performed"] = False
    # explicit required sections
    report.setdefault("limitations", [])
    if "No execution performed." not in report["limitations"]:
        report["limitations"].append("No execution performed.")
    return report
