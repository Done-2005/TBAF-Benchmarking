"""Machine-readable report object builder for run_002 (no execution)."""
from __future__ import annotations

from typing import Any, Dict, List


def build_report(*, config: Dict[str, Any], analyses: List[Dict[str, Any]], breach: Dict[str, Any], provenance: Dict[str, Any]) -> Dict[str, Any]:
    winner_candidates = [a for a in analyses if a.get("winner_decision") == "CANDIDATE"]
    overall = "NOT_DECLARED"
    # real decision requires full family/gates/Holm etc; this builder is structural.
    return {
        "schema": "phase10.workstream_c.run_002.report.v1",
        "run_id": config.get("run_id"),
        "execution_performed": False,
        "execution_authorized": False,
        "pilot_authorized": False,
        "run_002_authorization": "NONE",
        "winner": overall,
        "analyses": analyses,
        "breach_classification": breach,
        "provenance": provenance,
        "notes": [
            "Prepared implementation only; no benchmark/pilot executed.",
            "Cold metrics are descriptive-only and never winner-eligible.",
            "Winner requires all C-R2.2 gates and decision rules."
        ]
    }
