#!/usr/bin/env python3
"""Before/after reproduction for the model-identity verifier defect.

Runs the original tool (v1) and the corrected tool (v2) against:
  A. the real, pinned Stage D config;
  B. a mutated copy of the config (training.d_model=999) that keeps the real
     checkpoints untouched.

Purpose: show that v1 silently ignores the mutation (it reads a nonexistent
'model' key and defaults to 16) while v2 rejects it. Read-only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
CONFIG = EV / "phase9" / "stage_d_completion" / "configs" / "model_benchmark_config.json"
V1 = EV / "phase10" / "d_entry_remediation_001" / "tools" / "model_identity_verification.py"
V2 = Path(__file__).resolve().parent / "model_identity_verification_v2.py"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(tool: Path, cfg: Path, out: Path, expected_sha: str | None = None):
    cmd = [sys.executable, str(tool), "--stage-d", str(STAGE_D), "--config", str(cfg), "--out", str(out)]
    if expected_sha is not None:
        cmd += ["--expected-config-sha", expected_sha]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout.strip().splitlines()[-3:],
        "stderr_tail": proc.stderr.strip().splitlines()[-3:],
        "result": data,
    }


def summarize(result):
    if not result:
        return None
    cfg = result.get("config", {})
    checks = result.get("checkpoints", {}) or {}
    return {
        "all_checks_pass": result.get("all_checks_pass"),
        "errors": result.get("errors"),
        "config_architecture": cfg.get("architecture"),
        "parameter_total": (result.get("parameter_layout") or {}).get("total"),
        "checkpoint_n": {k: v.get("n") for k, v in checks.items()},
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "phase10.d_pilot_readiness_closure.model_identity_defect_reproduction.v1",
        "tools": {
            "v1_path": str(V1),
            "v1_sha256": sha(V1),
            "v2_path": str(V2),
            "v2_sha256": sha(V2),
        },
        "real_config": str(CONFIG),
        "real_config_sha256": sha(CONFIG),
        "cases": {},
    }

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        real_v1 = OUT_DIR / "before_v1_real_config.json"
        real_v2 = OUT_DIR / "after_v2_real_config.json"
        r1 = run(V1, CONFIG, real_v1)
        r2 = run(V2, CONFIG, real_v2)
        report["cases"]["real_config"] = {
            "v1": {**{k: r1[k] for k in ("cmd", "returncode")}, "summary": summarize(r1["result"])},
            "v2": {**{k: r2[k] for k in ("cmd", "returncode")}, "summary": summarize(r2["result"])},
        }

        mutated = copy.deepcopy(json.loads(CONFIG.read_text(encoding="utf-8")))
        mutated["training"]["d_model"] = 999
        mut_path = td / "mutated_config.json"
        mut_path.write_text(json.dumps(mutated, indent=2) + "\n", encoding="utf-8")

        m1_path = OUT_DIR / "before_v1_mutated_dmodel.json"
        m2_path = OUT_DIR / "after_v2_mutated_dmodel.json"
        m1 = run(V1, mut_path, m1_path)
        m2 = run(V2, mut_path, m2_path, expected_sha=sha(mut_path))
        report["cases"]["mutated_training_d_model_999"] = {
            "mutated_config_sha256": sha(mut_path),
            "note": "Checkpoints are untouched; only the config copy says d_model=999.",
            "v1": {**{k: m1[k] for k in ("cmd", "returncode")}, "summary": summarize(m1["result"])},
            "v2": {**{k: m2[k] for k in ("cmd", "returncode")}, "summary": summarize(m2["result"])},
        }

    out = OUT_DIR / "model_identity_before_after.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
