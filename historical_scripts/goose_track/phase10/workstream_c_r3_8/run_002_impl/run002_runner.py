"""run_002 runner (C-R3.2) - PREPARATION ONLY / DEFAULT DENY.

This script validates config structure and refuses execution.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

try:
    from .run002_config import load_config, validate_config, unresolved_fields, ConfigError
    from .run002_analysis import analyze_run, AnalysisError
    from .run002_report import build_report
except Exception:
    from run002_config import load_config, validate_config, unresolved_fields, ConfigError
    from run002_analysis import analyze_run, AnalysisError
    from run002_report import build_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="run_002 preparation validator (execution denied)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=False, help="Optional analysis input JSON for static/synthetic validation only")
    ap.add_argument("--dry-run-validate", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"CONFIG_INVALID: {e}", file=sys.stderr)
        return 2

    unresolved = unresolved_fields(cfg)

    if args.execute:
        print("EXECUTION_REFUSED: run_002 execution is not authorized. RUN_002_AUTHORIZATION = NONE; PILOT_AUTHORIZATION = NOT_GRANTED", file=sys.stderr)
        return 3

    # default deny: if someone passes input without explicit dry-run-validate, still only validate/analyze synthetically but never execute.
    if args.input:
        if not args.dry_run_validate:
            print("EXECUTION_REFUSED: synthetic analysis requires --dry-run-validate; no implicit execution path exists", file=sys.stderr)
            return 3
        try:
            input_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = analyze_run(input_data, cfg)
            report = build_report(result, provenance={"config_path": str(Path(args.config)), "input_path": str(Path(args.input))})
        except (ConfigError, AnalysisError, Exception) as e:
            print(f"ANALYSIS_INVALID: {e}", file=sys.stderr)
            return 4
        print(json.dumps({
            "status": "SYNTHETIC_ANALYSIS_VALIDATED_ONLY",
            "run_id": cfg["run_id"],
            "execution_authorized": False,
            "pilot_authorized": False,
            "run_002_authorization": "NONE",
            "unresolved_prelaunch_fields": unresolved,
            "execution_performed": False,
            "overall_decision": report.get("overall_decision"),
        }, indent=2))
        return 0

    # dry-run validation
    print(json.dumps({
        "status": "VALIDATED_PREPARATION_ONLY",
        "run_id": cfg["run_id"],
        "execution_authorized": False,
        "pilot_authorized": False,
        "run_002_authorization": "NONE",
        "unresolved_prelaunch_fields": unresolved,
        "execution_performed": False,
        "execute_blocked": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
