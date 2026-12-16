"""End-to-end TBAF pipeline.

Order is fixed and enforced by the preregistration lock:

    preregistration -> corpus -> tokenizer_identity -> intrinsic_metrics
    -> performance -> robustness -> charts -> reports -> pytest -> acceptance
    -> MANIFEST.sha256

Every stage is recorded in ``evidence/run_ledger.json``. A stage failure is
recorded and stops the pipeline; it is never converted into a successful run.
The manifest is written last so it covers every produced artifact.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tbaf_common.context import Context, load_context  # noqa: E402
from tbaf_common.environment import collect_environment, collect_hardware, utc_now  # noqa: E402
from tbaf_common.hashing import sha256_file  # noqa: E402
from tbaf_common.integrity import input_record, seal  # noqa: E402
from tbaf_common.jsonio import read_json, write_json  # noqa: E402
from tbaf_common.runrecord import new_run_id  # noqa: E402
from tbaf_common.validation import validate  # noqa: E402

import preregistration  # noqa: E402
import corpus.run as corpus_run  # noqa: E402
import tokenizer_adapters.run as identity_run  # noqa: E402
import intrinsic_metrics.run as intrinsic_run  # noqa: E402
import performance.run as performance_run  # noqa: E402
import robustness.run as robustness_run  # noqa: E402
import charts.build as charts_run  # noqa: E402
import reports.build as reports_run  # noqa: E402
import reports.acceptance as acceptance  # noqa: E402

STAGES: list[tuple[str, Callable[[Context, str], Any]]] = [
    ("corpus", corpus_run.run),
    ("tokenizer_identity", identity_run.run),
    ("intrinsic_metrics", intrinsic_run.run),
    ("performance", performance_run.run),
    ("robustness", robustness_run.run),
    ("charts", charts_run.run),
    ("reports", reports_run.run),
]


def _manifest_files(root: Path) -> list[Path]:
    excluded_dirs = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache"}
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(root).as_posix().split("/"))
        if rel_parts & excluded_dirs:
            continue
        if path.name == "MANIFEST.sha256":
            continue
        if path.suffix == ".pyc":
            continue
        files.append(path)
    return files


def write_manifest(root: Path) -> dict[str, Any]:
    files = _manifest_files(root)
    lines = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}\n")
    lines.sort()
    manifest_path = root / "MANIFEST.sha256"
    manifest_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return {
        "path": "MANIFEST.sha256",
        "entries": len(lines),
        "sha256": sha256_file(manifest_path),
        "bytes": manifest_path.stat().st_size,
    }


def _clean_outputs(ctx: Context) -> None:
    """Remove only TBAF-generated outputs inside the TBAF project root.

    Historical and prototype evidence lives elsewhere in the workspace and is
    never touched. Corpus data is preserved.
    """
    evidence = ctx.evidence_root
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    for svg in (ctx.project_root / "charts").glob("*.svg"):
        svg.unlink()
    for name in ("TBAF_REPORT.md", "ACCEPTANCE.md"):
        target = ctx.project_root / "reports" / name
        if target.exists():
            target.unlink()


def _run_pytest(ctx: Context) -> dict[str, Any]:
    junit = ctx.evidence_root / "tests" / "junit.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "--junitxml",
        str(junit),
        "-p",
        "no:cacheprovider",
    ]
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONHASHSEED", "0")
    result = subprocess.run(
        command,
        cwd=str(ctx.project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    summary = acceptance.parse_junit(junit)
    summary["path"] = "evidence/tests/junit.xml"
    summary["exit_code"] = result.returncode
    return summary


def _stage_entry(name: str, started: str, finished: str, error: dict[str, Any] | None,
                 exit_code: int) -> dict[str, Any]:
    entry = {
        "name": name,
        "status": "failed" if error is not None else "ok",
        "started_at": started,
        "finished_at": finished,
        "exit_code": exit_code,
    }
    if error is not None:
        entry["error"] = error
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the complete TBAF pipeline.")
    parser.add_argument("--allow-protocol-deviation", action="store_true")
    parser.add_argument("--deviation-reason", default=None)
    parser.add_argument("--clean", action="store_true", help="remove TBAF-generated outputs first")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    args = parser.parse_args(argv)

    ctx = load_context(PROJECT_ROOT, hash_code=True)
    if args.clean:
        _clean_outputs(ctx)
        ctx.evidence_root.mkdir(parents=True, exist_ok=True)

    run_id = new_run_id("tbaf")
    started_at = utc_now()
    stages: list[dict[str, Any]] = []
    notes: list[str] = []
    status = "COMPLETE"

    # Preregistration lock is verified before any measurement.
    lock_started = utc_now()
    try:
        lock_result = preregistration.ensure_lock(
            ctx,
            run_id,
            allow_deviation=args.allow_protocol_deviation,
            deviation_reason=args.deviation_reason,
        )
        lock_entry = _stage_entry("preregistration", lock_started, utc_now(), None, 0)
        notes.append(
            f"preregistration status={lock_result['lock']['status']} "
            f"created={lock_result['created']} deviation={lock_result['deviation_recorded']}"
        )
    except Exception as exc:  # noqa: BLE001 - recorded and surfaced
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        lock_entry = _stage_entry("preregistration", lock_started, utc_now(), error, 1)
        stages.append(lock_entry)
        status = "FAILED"
        print("PREREGISTRATION FAILED:", exc, file=sys.stderr)
        _write_ledger(ctx, run_id, started_at, stages, status, notes)
        if not args.skip_manifest:
            write_manifest(ctx.project_root)
        return 1
    stages.append(lock_entry)
    _write_ledger(ctx, run_id, started_at, stages, "RUNNING", notes)

    corpus_manifest_hash = None
    identity_hashes = None

    for name, stage_call in STAGES:
        stage_started = utc_now()
        print(f"\n=== stage: {name} ===", flush=True)
        try:
            payload = stage_call(ctx, run_id)
            if name == "corpus":
                corpus_manifest_hash = sha256_file(
                    ctx.evidence_root / "corpus" / "corpus_manifest.json"
                )
            if name == "tokenizer_identity":
                identity_hashes = {
                    arm["arm_id"]: arm["identity_sha256"] for arm in payload.get("arms", [])
                }
            stages.append(_stage_entry(name, stage_started, utc_now(), None, 0))
            _write_ledger(ctx, run_id, started_at, stages, "RUNNING", notes)
            print(f"=== stage {name}: ok ===", flush=True)
        except Exception as exc:  # noqa: BLE001 - recorded and surfaced
            error = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            stages.append(_stage_entry(name, stage_started, utc_now(), error, 1))
            status = "FAILED"
            print(f"STAGE {name} FAILED:", exc, file=sys.stderr)
            _write_ledger(ctx, run_id, started_at, stages, status, notes)
            if not args.skip_manifest:
                write_manifest(ctx.project_root)
            return 1

    # Tests run before acceptance so the verdict consumes real test results.
    test_summary: dict[str, Any] = {
        "available": False,
        "tests": 0,
        "failures": 0,
        "errors": 1,
        "skipped": 0,
        "passed": 0,
        "note": "tests skipped by --skip-tests",
    }
    if not args.skip_tests:
        test_started = utc_now()
        print("\n=== stage: pytest ===")
        test_summary = _run_pytest(ctx)
        test_error = None
        test_exit = 0
        if test_summary.get("failures", 0) or test_summary.get("errors", 0) or test_summary.get("exit_code", 0):
            test_error = {
                "type": "PytestFailure",
                "message": (
                    f"tests={test_summary.get('tests')} failures={test_summary.get('failures')} "
                    f"errors={test_summary.get('errors')} exit_code={test_summary.get('exit_code')}"
                ),
                "traceback": "",
            }
            test_exit = int(test_summary.get("exit_code") or 1)
            status = "PARTIAL"
        stages.append(_stage_entry("pytest", test_started, utc_now(), test_error, test_exit))
        print(f"=== stage pytest: exit {test_exit} ===", flush=True)
        _write_ledger(ctx, run_id, started_at, stages, "RUNNING", notes)

    # Build a provisional ledger for acceptance, then finalize after acceptance.
    provisional = _ledger_payload(ctx, run_id, started_at, utc_now(), stages, status, notes)
    acceptance_started = utc_now()
    print("\n=== stage: acceptance ===")
    try:
        acceptance_payload = acceptance.run(
            ctx, run_id, test_summary=test_summary, ledger=provisional
        )
        stages.append(_stage_entry("acceptance", acceptance_started, utc_now(), None, 0))
        print("verdict:", acceptance_payload.get("verdict"))
    except Exception as exc:  # noqa: BLE001 - recorded and surfaced
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        stages.append(_stage_entry("acceptance", acceptance_started, utc_now(), error, 1))
        status = "FAILED"
        print("ACCEPTANCE FAILED:", exc, file=sys.stderr)
        _write_ledger(ctx, run_id, started_at, stages, status, notes)
        if not args.skip_manifest:
            write_manifest(ctx.project_root)
        return 1

    if status == "COMPLETE" and any(stage["status"] != "ok" for stage in stages):
        status = "PARTIAL"

    ledger = _write_ledger(
        ctx, run_id, started_at, stages, status, notes, include_acceptance=True
    )
    manifest = None
    if not args.skip_manifest:
        manifest = write_manifest(ctx.project_root)
        print("manifest:", manifest)
    print("\nledger status:", ledger["status"])
    return 0 if status == "COMPLETE" else 2


def _ledger_payload(
    ctx: Context,
    run_id: str,
    started_at: str,
    finished_at: str,
    stages: list[dict[str, Any]],
    status: str,
    notes: list[str],
) -> dict[str, Any]:
    corpus_path = ctx.evidence_root / "corpus" / "corpus_manifest.json"
    corpus_manifest_sha256 = sha256_file(corpus_path) if corpus_path.exists() else None
    identity_path = ctx.evidence_root / "tokenizer_identity" / "tokenizer_identity.json"
    tokenizer_identity: dict[str, Any] | None = None
    if identity_path.exists():
        identity_payload = read_json(identity_path)
        tokenizer_identity = {
            "overall_identity_sha256": identity_payload.get("overall_identity_sha256"),
            "per_arm": {
                arm["arm_id"]: arm.get("identity_sha256")
                for arm in identity_payload.get("arms", [])
            },
        }
    return {
        "schema": "tbaf.run_ledger.v1",
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "status": status,
        "command": [sys.executable, *sys.argv],
        "stages": stages,
        "environment": collect_environment(ctx.project_root),
        "hardware": collect_hardware(),
        "notes": notes,
        "config_sha256": ctx.config_sha256,
        "code_sha256": ctx.code_sha256,
        "corpus_manifest_sha256": corpus_manifest_sha256,
        "tokenizer_identity_sha256": tokenizer_identity,
    }


def _write_ledger(
    ctx: Context,
    run_id: str,
    started_at: str,
    stages: list[dict[str, Any]],
    status: str,
    notes: list[str],
    *,
    include_acceptance: bool = False,
) -> dict[str, Any]:
    payload = _ledger_payload(ctx, run_id, started_at, utc_now(), stages, status, notes)
    inputs: dict[str, Any] = {}
    candidates = [
        ("config", "configs/tbaf_config.json"),
        ("preregistration_lock", "preregistration_lock.json"),
        ("corpus_manifest", "corpus/corpus_manifest.json"),
        ("tokenizer_identity", "tokenizer_identity/tokenizer_identity.json"),
    ]
    if include_acceptance:
        candidates.append(("acceptance", "reports/acceptance.json"))
    for key, relative in candidates:
        path = (
            ctx.project_root / relative
            if relative == "configs/tbaf_config.json"
            else ctx.evidence_root / relative
        )
        if path.exists():
            inputs[key] = input_record(relative, sha256_file(path))
    payload = seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs=inputs,
    )
    schema = read_json(ctx.project_root / "schemas" / "run_ledger.schema.json")
    errors = validate(payload, schema)
    if errors:
        raise RuntimeError("run ledger failed schema validation: " + "; ".join(errors))
    write_json(ctx.evidence_root / "run_ledger.json", payload)
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
