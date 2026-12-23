"""Report builder for run_002 (C-R3.9, C-R3.7-AMEND-01). No execution."""
from __future__ import annotations
from typing import Any, Dict


def build_report(analysis_result: Dict[str, Any], *, provenance: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(analysis_result, dict):
        raise ValueError("analysis_result must be object")
    report = dict(analysis_result)
    report["schema"] = "phase10.workstream_c.run_002.report.v2_c_r3_9"
    report["provenance_bindings"] = provenance
    report["run_002_authorization"] = "NONE"
    report["pilot_authorization"] = "NOT_GRANTED"
    report["execution_performed"] = False
    report["amendment_id"] = "C-R3.7-AMEND-01"
    report["protocol_owner_approval_status"] = "APPROVED_BY_PROTOCOL_OWNER"
    report["holm_p_value_status"] = "REMOVED_BY_C_R3_7_AMEND_01_HOLM_C_NO_PVALUES_COMPUTED"
    report["a7_halfwidth_gate_rule"] = "PER_SCHEDULE_INDEPENDENT_A_AND_B_BOTH_REQUIRED_NO_POOLED_GATE"
    report.setdefault("limitations", [])
    for note in [
        "No execution performed.",
        "No p-values, no Holm-adjusted p-values, no Holm decision, no alpha-based winner gate (C-R3.7-AMEND-01 HOLM-C).",
        "A7 CI uses paired log-ratio estimand ratio_hat=exp(median(log(m_rtf_p/m_nrtf_p))) with joint-pair percentile bootstrap (C-R3.8 correction A).",
        "A7 CI half-width is evaluated independently per schedule A and per schedule B; both must pass (C-R3.9, F-C38-IR-001). Pooled A+B CI is descriptive only.",
        "CV uses CV-A: per-side per-schedule block-level median CV ddof=1; all four required (C-R3.8 correction B/CV-A).",
    ]:
        if note not in report["limitations"]:
            report["limitations"].append(note)
    return report
