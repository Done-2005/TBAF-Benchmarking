"""run_002 runner (PREPARATION ONLY).

This script validates config structure and refuses execution.
It exists to make prelaunch validation explicit and inspectable.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from .run002_config import load_config, ConfigError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run-validate", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"CONFIG_INVALID: {e}", file=sys.stderr)
        return 2

    if args.execute:
        print("EXECUTION_REFUSED: run_002 execution is not authorized. RUN_002_AUTHORIZATION = NONE", file=sys.stderr)
        return 3

    # dry-run validation only
    unresolved = []
    for k, v in cfg.get("fields", {}).items():
        if isinstance(v, str) and (v.startswith("REQUIRED_") or v.startswith("PENDING_")):
            unresolved.append(k)
    print(json.dumps({
        "status": "VALIDATED_PREPARATION_ONLY",
        "run_id": cfg["run_id"],
        "execution_authorized": cfg["execution_authorized"],
        "pilot_authorized": cfg["pilot_authorized"],
        "run_002_authorization": "NONE",
        "unresolved_prelaunch_fields": unresolved,
        "execution_performed": False
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
