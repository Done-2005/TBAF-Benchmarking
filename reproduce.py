#!/usr/bin/env python3
"""Unified Research Reproduction CLI for Done-2005 RTF / NRTF / TBAF Repositories.

Supports:
  --list                           List all tasks grouped by reproducibility status
  --phases                         List all phases and authorization status
  --info <TASK_ID>                 Full 10-point metadata card for a task
  --phase-info <PHASE_ID>          Full 12-point metadata card for a phase
  --preflight                      Read-only OS/Python/Rust/disk/packages/repos check
  --verify-evidence                Read-only Repo B manifest & Phase 10 table checks
  --all [--dry-run]                Run all eligible FULLY REPRODUCIBLE tasks
  --phase <PHASE_ID> [--dry-run]   Run eligible tasks in one phase (checks auth!)
  --phase <PHASE_ID> --task <ID>   Run one specific task within a phase
  --task <TASK_ID> [--dry-run]     Run one specific task (refuses blocked/unauth)

Standard-library only (Python >= 3.10). Never installs packages, never modifies
historical evidence, never executes unauthorized phases, and separates:
  Execution status  : SUCCESS | FAILED | BLOCKED | NOT RUN | NOT AUTHORIZED
  Comparison status : MATCH | MATCH WITHIN DOCUMENTED TOLERANCE | MISMATCH |
                      NOT COMPARABLE | NOT VERIFIED
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CATALOGUE_PATH = HERE / "reproduction_tasks.json"
DEFAULT_REPO_A = HERE.parent / "RTF-NRTF-Tokenizer"
DEFAULT_REPO_B = HERE.parent / "TBAF-Evidence"
DEFAULT_OUT_ROOT = HERE / "reproduction_results"

CORE_B_MANIFESTS = [
    "RTF_NRTF_PYTHON_BPE_BENCHMARK_001/SHA256_MANIFEST.txt",
    "RTF_NRTF_RUST_BPE_BENCHMARK_001/SHA256_MANIFEST.txt",
    "RTF_NRTF_PYTHON_BENCHMARK_DIAGNOSTICS_001/SHA256_MANIFEST.txt",
    "campaigns/PHASE10_COMPREHENSIVE_COMPARISON/MANIFEST.sha256",
    "campaigns/PHASE10_INDEPENDENT_EVIDENCE_VERIFICATION_001/MANIFEST.sha256",
    "tbaf_historical_benchmarks/phase10_comprehensive_comparison/MANIFEST.sha256",
    "models/MODELS_MANIFEST.sha256",
]

RUNNABLE_STATUSES = {"FULLY REPRODUCIBLE"}
PHASE_DENIED_AUTH = {"NOT AUTHORIZED", "DOCUMENTATION ONLY"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_now() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_catalogue() -> dict[str, Any]:
    if not CATALOGUE_PATH.is_file():
        raise FileNotFoundError(f"Task catalogue not found: {CATALOGUE_PATH}")
    return json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))


def find_task(catalogue: dict[str, Any], name: str) -> dict[str, Any] | None:
    q = name.strip().lower()
    for t in catalogue["tasks"]:
        if t["id"].lower() == q or q in [a.lower() for a in t.get("aliases", [])]:
            return t
    return None


def find_phase(catalogue: dict[str, Any], name: str) -> dict[str, Any] | None:
    q = name.strip().lower()
    for p in catalogue["phases"]:
        if p["id"].lower() == q:
            return p
    return None


def git_head(repo: Path) -> str:
    if not (repo / ".git").exists():
        return "NOT_A_GIT_REPO"
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "UNAVAILABLE"


def has_python_mod(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def collect_env_info(repo_a: Path, repo_b: Path) -> dict[str, Any]:
    try:
        free_gb = round(shutil.disk_usage(HERE).free / (1024 ** 3), 2)
    except Exception:
        free_gb = -1.0
    return {
        "timestamp_utc": utc_now(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "disk_free_gb": free_gb,
        "tools": {
            "git": shutil.which("git") is not None,
            "rustc": shutil.which("rustc") is not None,
            "cargo": shutil.which("cargo") is not None,
        },
        "python_packages_present": {
            "pytest": has_python_mod("pytest"),
            "tokenizers": has_python_mod("tokenizers"),
            "pandas": has_python_mod("pandas"),
            "matplotlib": has_python_mod("matplotlib"),
            "torch": has_python_mod("torch"),
            "numpy": has_python_mod("numpy"),
        },
        "repositories": {
            "A_RTF_NRTF_Tokenizer": {"path": str(repo_a), "exists": repo_a.is_dir(), "head": git_head(repo_a) if repo_a.is_dir() else "MISSING"},
            "B_TBAF_Evidence": {"path": str(repo_b), "exists": repo_b.is_dir(), "head": git_head(repo_b) if repo_b.is_dir() else "MISSING"},
            "C_TBAF_Benchmarking": {"path": str(HERE), "exists": True, "head": git_head(HERE)},
        },
    }


def _is_concrete_repo_ref(entry: str) -> bool:
    return (
        entry.startswith(("A:", "B:", "C:"))
        and "(" not in entry
        and "{" not in entry
        and "*" not in entry
        and " " not in entry
    )


def check_task_preflight(task: dict[str, Any], env: dict[str, Any], repo_a: Path, repo_b: Path) -> dict[str, Any]:
    issues: list[str] = []
    if task["status"] == "NOT AUTHORIZED":
        issues.append("Task is NOT AUTHORIZED under project governance.")
    elif task["status"] not in RUNNABLE_STATUSES:
        issues.append(f"Task status is '{task['status']}' (not runnable directly via reproduce.py).")

    for r in task.get("required_repos", []):
        if r == "A" and not repo_a.is_dir():
            issues.append(f"Missing sibling Repo A directory: {repo_a} (pass --repo-a or clone Done-2005/RTF-NRTF-Tokenizer)")
        if r == "B" and not repo_b.is_dir():
            issues.append(f"Missing sibling Repo B directory: {repo_b} (pass --repo-b or clone Done-2005/TBAF-Evidence)")

    if task.get("runner_type") in ("pytest_repo_a", "pytest_multi_repo_a") and not env["python_packages_present"]["pytest"]:
        issues.append("Missing Python package: pytest (install manually in your venv to run unit tests).")

    for inp in task.get("required_inputs", []):
        if not _is_concrete_repo_ref(inp):
            continue
        base = {"A": repo_a, "B": repo_b, "C": HERE}[inp[0]]
        if base.is_dir() and not (base / inp[2:]).exists():
            issues.append(f"Missing input in Repo {inp[0]}: {inp[2:]}")

    return {
        "task_id": task["id"],
        "status": task["status"],
        "ready_to_run": (len(issues) == 0 and task["status"] in RUNNABLE_STATUSES),
        "issues": issues,
    }


def compute_input_hashes(task: dict[str, Any], repo_a: Path, repo_b: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for inp in task.get("required_inputs", []):
        if not _is_concrete_repo_ref(inp):
            continue
        base = {"A": repo_a, "B": repo_b, "C": HERE}[inp[0]]
        p = base / inp[2:]
        if p.is_file() and p.stat().st_size <= 20 * 1024 * 1024:
            out[inp] = sha256_file(p)
        elif p.is_dir():
            out[inp] = "DIRECTORY_EXISTS"
    return out


def cmd_list(catalogue: dict[str, Any]) -> int:
    print("RTF / NRTF / TBAF — Unified Reproduction Task Catalogue")
    print("=" * 72)
    print("Canonical baseline: RTF 0.2.1 | TBAF Phase 9: NOT AUTHORIZED | Phase 11: ABSENT")
    print()
    order = [
        "FULLY REPRODUCIBLE",
        "REPRODUCIBLE WITH LIMITATIONS",
        "EXECUTION AVAILABLE, RESULT NOT FULLY VERIFIABLE",
        "NOT REPRODUCIBLE",
        "DOCUMENTATION ONLY",
        "NOT AUTHORIZED",
    ]
    for status in order:
        group = [t for t in catalogue["tasks"] if t["status"] == status]
        if not group:
            continue
        print(f"[{status}] ({len(group)})")
        for t in group:
            flag = "  (--all)" if t.get("eligible_for_all") else ""
            print(f"  - {t['id']:<24s} [phase={t['phase']}] {t['title']}{flag}")
            print(f"      version: {t['exact_version']}")
        print()
    print("Commands: --phases | --phase-info <id> | --info <id> | --preflight | --all [--dry-run] | --phase <id> [--task <id>] | --task <id>")
    return 0


def cmd_phases(catalogue: dict[str, Any]) -> int:
    print("RTF / NRTF / TBAF — Phase Catalogue (Phase 11 Does Not Exist)")
    print("=" * 72)
    for p in catalogue["phases"]:
        print(f"  - {p['id']:<20s} [{p['reproducibility_status']}] (auth: {p['authorization_status']})")
        print(f"      {p['name']} | track={p['track']} | tasks={', '.join(p['task_ids'])}")
    return 0


def cmd_phase_info(catalogue: dict[str, Any], phase_id: str) -> int:
    p = find_phase(catalogue, phase_id)
    if not p:
        extra = " Phase 11 does not exist and is not defined." if phase_id.lower().replace("-", "") == "phase11" else ""
        print(f"ERROR: Unknown phase '{phase_id}'.{extra} Run 'python reproduce.py --phases'.", file=sys.stderr)
        return 2
    print(f"Phase: {p['id']} — {p['name']}")
    print("=" * 72)
    for label, key in [
        ("Track", "track"),
        ("Objective", "objective"),
        ("Authorization Status", "authorization_status"),
        ("Reproducibility Status", "reproducibility_status"),
        ("Exact Version", "exact_version"),
        ("Tasks / Order", "execution_order"),
        ("Expected Outputs", "expected_outputs"),
        ("Verification Method", "verification_method"),
        ("Limitations", "limitations"),
    ]:
        val = ", ".join(p[key]) if isinstance(p[key], list) else p[key]
        print(f"{label:<24s}: {val}")
    return 0


def cmd_info(catalogue: dict[str, Any], task_id: str) -> int:
    t = find_task(catalogue, task_id)
    if not t:
        print(f"ERROR: Unknown task '{task_id}'. Run 'python reproduce.py --list'.", file=sys.stderr)
        return 2
    print(f"Task: {t['id']} — {t['title']}")
    print("=" * 72)
    for k, v in [
        ("Phase", t["phase"]),
        ("Status", t["status"]),
        ("Authorization Status", t["authorization_status"]),
        ("Category", t["category"]),
        ("Research Track", t["track"]),
        ("Included in --all", "YES" if t.get("eligible_for_all") else "NO"),
        ("Exact Version", t["exact_version"]),
        ("Original Script", t["original_script"]),
        ("Standalone Command", t["standalone_command"]),
        ("Required Repos", ", ".join(t["required_repos"]) or "None"),
        ("Required Inputs", "; ".join(t["required_inputs"]) or "None"),
        ("Dependencies", "; ".join(t["dependencies"]) or "None"),
        ("Config / Parameters", t["config_parameters"]),
        ("Seeds", t["seeds"]),
        ("Runtime Notes", t["runtime_notes"]),
        ("Expected Output", t["expected_output"]),
        ("Comparison Evidence", t["comparison_evidence"]),
        ("Can Regenerate Original", "YES" if t["can_regenerate"] else "NO"),
        ("Can Compare Published", "YES" if t["can_compare_published"] else "NO"),
        ("Limitations", t["limitations"]),
    ]:
        print(f"{k:<26s}: {v}")
    return 0


def cmd_preflight(catalogue: dict[str, Any], repo_a: Path, repo_b: Path) -> int:
    env = collect_env_info(repo_a, repo_b)
    print("Preflight Environment Check (Read-Only — Nothing Installed or Executed)")
    print("=" * 72)
    print(f"OS        : {env['os']} ({env['machine']})")
    print(f"Python    : {env['python_version']} ({env['python_executable']})")
    print(f"Free Disk : {env['disk_free_gb']} GiB")
    print(f"CLI Tools : git={env['tools']['git']}, rustc={env['tools']['rustc']}, cargo={env['tools']['cargo']}")
    print("Packages  : " + ", ".join(f"{k}={'OK' if v else 'missing'}" for k, v in env["python_packages_present"].items()))
    print("Repos     :")
    for rk, rv in env["repositories"].items():
        pin = catalogue["pinned_repositories"][rk[0]]["base_commit"]
        note = ""
        if rv["exists"] and rv["head"] not in ("NOT_A_GIT_REPO", "UNAVAILABLE"):
            note = " (matches pinned base)" if rv["head"] == pin else f" (pinned base: {pin[:12]})"
        print(f"  {rk}: exists={rv['exists']} head={rv['head'][:12]}{note}")
    print()
    ready = 0
    for t in catalogue["tasks"]:
        pf = check_task_preflight(t, env, repo_a, repo_b)
        tag = "READY" if pf["ready_to_run"] else ("UNAUTH" if t["status"] == "NOT AUTHORIZED" else "BLOCKED")
        if pf["ready_to_run"]:
            ready += 1
        print(f"  [{tag:<7s}] {t['id']:<24s} [{t['phase']:<18s}] ({t['status']})")
        for iss in pf["issues"][:2]:
            print(f"             -> {iss}")
    print(f"\nSummary: {ready}/{len(catalogue['tasks'])} task(s) ready to run in this environment.")
    return 0


def verify_builtin_manifests(repo_b: Path, manifest_list: list[str] | None = None) -> dict[str, Any]:
    targets = manifest_list or CORE_B_MANIFESTS
    details = []
    tot_entries = tot_exact = tot_lf = tot_miss = tot_diff = 0
    for mrel in targets:
        mfp = repo_b / mrel
        if not mfp.is_file():
            tot_miss += 1
            details.append({"manifest": mrel, "error": "MANIFEST_MISSING"})
            continue
        base = mfp.parent
        ok = lf_only = miss = diff = 0
        for line in mfp.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                continue
            exp_h = parts[0].lower()
            trel = parts[1].lstrip("*").replace("\\", "/").strip()
            tfp = base / trel
            if not tfp.is_file():
                miss += 1
                continue
            data = tfp.read_bytes()
            got_h = sha256_bytes(data)
            if got_h == exp_h:
                ok += 1
            elif b"\x00" not in data[:4096] and (
                sha256_bytes(data.replace(b"\r\n", b"\n")) == exp_h
                or sha256_bytes(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == exp_h
            ):
                lf_only += 1
            else:
                diff += 1
        tot_entries += ok + lf_only + miss + diff
        tot_exact += ok
        tot_lf += lf_only
        tot_miss += miss
        tot_diff += diff
        details.append({"manifest": mrel, "exact_ok": ok, "crlf_lf_only": lf_only, "missing": miss, "content_diff": diff})
    matched = (tot_miss == 0 and tot_diff == 0 and tot_entries > 0)
    return {
        "execution_status": "SUCCESS",
        "comparison_status": "MATCH" if matched else "MISMATCH",
        "summary": f"{tot_exact} exact + {tot_lf} LF/CRLF-only / {tot_entries} entries; {tot_miss} missing, {tot_diff} content diffs",
        "details": details,
    }


def verify_builtin_phase10_tables(repo_b: Path) -> dict[str, Any]:
    master_p = repo_b / "campaigns/PHASE10_COMPREHENSIVE_COMPARISON/PHASE10_MASTER_COMPARISON.csv"
    bpb_p = repo_b / "campaigns/PHASE10_COMPREHENSIVE_COMPARISON/PHASE10_BPB_COMPARISON.csv"
    bnd_p = repo_b / "campaigns/PHASE10_INDEPENDENT_EVIDENCE_VERIFICATION_001/TEST_B_EXACT_RECONSTRUCTION/BOUNDARY_INTEGRITY_RESULTS.csv"
    for p in (master_p, bpb_p, bnd_p):
        if not p.is_file():
            return {
                "execution_status": "FAILED",
                "comparison_status": "NOT VERIFIED",
                "summary": f"Required CSV missing: {p}",
                "details": [],
            }
    with master_p.open(encoding="utf-8-sig", newline="") as f:
        master = list(csv.DictReader(f))
    with bpb_p.open(encoding="utf-8-sig", newline="") as f:
        bpb = list(csv.DictReader(f))
    with bnd_p.open(encoding="utf-8-sig", newline="") as f:
        bnd = list(csv.DictReader(f))

    checks = []

    def chk(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": ok, "detail": detail})

    chk("master_row_count_28", len(master) == 28, f"rows={len(master)}")
    chk("bpb_row_count_28", len(bpb) == 28, f"rows={len(bpb)}")
    nrtf_rows = [r for r in master if r.get("arm_id", "").startswith("NRTF")]
    chk(
        "master_all_nrtf_noncanonical",
        len(nrtf_rows) > 0 and all("NON_CANONICAL_INTERNAL_PROTOTYPE" in r.get("canonical_governance_status", "") for r in nrtf_rows),
        f"nrtf_rows={len(nrtf_rows)}",
    )
    mbpp_rows = [r for r in master if r.get("dataset") == "mbpp_sanitized"]
    chk(
        "master_no_mbpp_lm_measured",
        len(mbpp_rows) > 0 and all(r.get("lm_bpb_mean", "").strip() == "" for r in mbpp_rows),
        f"mbpp_rows={len(mbpp_rows)}",
    )
    bnd_pass = sum(1 for r in bnd if r.get("checks_passed", "").strip().lower() == "true")
    raw_ok = sum(1 for r in bnd if r.get("verification_status", "").strip() == "VERIFIED_FROM_RAW_EVIDENCE")
    derived_ok = sum(1 for r in bnd if r.get("verification_status", "").strip() == "VERIFIED_FROM_DERIVED_EVIDENCE")
    not_verif = sum(1 for r in bnd if r.get("verification_status", "").strip() == "NOT_VERIFIABLE_FROM_AVAILABLE_EVIDENCE")
    chk(
        "boundary_checks_72_pass",
        len(bnd) == 72 and bnd_pass == 72,
        f"checks_passed={bnd_pass}/{len(bnd)} (raw={raw_ok}, derived={derived_ok}, not_verifiable={not_verif})",
    )

    all_ok = all(c["passed"] for c in checks)
    return {
        "execution_status": "SUCCESS",
        "comparison_status": "MATCH" if all_ok else "MISMATCH",
        "summary": f"{sum(1 for c in checks if c['passed'])}/{len(checks)} structural invariants PASS (boundary checks_passed={bnd_pass}/{len(bnd)}; raw={raw_ok}, derived={derived_ok}, not_verifiable={not_verif})",
        "details": checks,
    }


def _parse_pytest_passed(stdout: str) -> int | None:
    m = re.search(r"(\d+)\s+passed", stdout)
    return int(m.group(1)) if m else None


def run_single_task(
    task: dict[str, Any],
    env: dict[str, Any],
    repo_a: Path,
    repo_b: Path,
    logs_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    pf = check_task_preflight(task, env, repo_a, repo_b)
    rec: dict[str, Any] = {
        "task_id": task["id"],
        "phase": task["phase"],
        "title": task["title"],
        "reproducibility_status": task["status"],
        "authorization_status": task["authorization_status"],
        "exact_version": task["exact_version"],
        "seeds": task.get("seeds", "N/A"),
        "command": "",
        "execution_status": "NOT RUN",
        "comparison_status": "NOT VERIFIED",
        "duration_s": 0.0,
        "summary": "",
        "comparison_evidence": task["comparison_evidence"],
        "input_hashes": {},
        "stdout_log": "",
        "stderr_log": "",
    }

    if task["status"] == "NOT AUTHORIZED":
        rec["execution_status"] = "NOT AUTHORIZED"
        rec["comparison_status"] = "NOT COMPARABLE"
        rec["summary"] = "; ".join(pf["issues"])
        return rec

    if not pf["ready_to_run"]:
        rec["execution_status"] = "BLOCKED"
        rec["comparison_status"] = "NOT VERIFIED"
        rec["summary"] = "; ".join(pf["issues"])
        return rec

    rtype = task["runner_type"]
    if dry_run:
        rec["execution_status"] = "NOT RUN"
        rec["comparison_status"] = "NOT VERIFIED"
        if rtype == "builtin_manifests":
            rec["command"] = f"[builtin SHA-256 verifier] {len(CORE_B_MANIFESTS)} manifests in {repo_b}"
        elif rtype == "builtin_phase10_tables":
            rec["command"] = f"[builtin CSV invariant checker] master/bpb/boundary CSVs in {repo_b}"
        elif rtype == "pytest_repo_a":
            rec["command"] = f"{sys.executable} -m pytest {' '.join(task['pytest_targets'])} -q (cwd={repo_a})"
        elif rtype == "pytest_multi_repo_a":
            rec["command"] = " ; ".join(f"{sys.executable} -m pytest {s['target']} -q (PYTHONPATH={s['pythonpath']})" for s in task["sub_runs"])
        rec["summary"] = "Dry run only — NOT executed."
        return rec

    rec["input_hashes"] = compute_input_hashes(task, repo_a, repo_b)

    if rtype == "builtin_manifests":
        res = verify_builtin_manifests(repo_b)
        rec["command"] = f"[builtin SHA-256 verifier] {len(CORE_B_MANIFESTS)} manifests in {repo_b}"
        rec.update(res)
        (logs_dir / f"{task['id']}.details.json").write_text(json.dumps(res["details"], indent=2), encoding="utf-8")
    elif rtype == "builtin_phase10_tables":
        res = verify_builtin_phase10_tables(repo_b)
        rec["command"] = f"[builtin CSV invariant checker] {repo_b}"
        rec.update(res)
        (logs_dir / f"{task['id']}.details.json").write_text(json.dumps(res["details"], indent=2), encoding="utf-8")
    elif rtype == "pytest_repo_a":
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = os.pathsep.join(str(repo_a / d) for d in task["pythonpath_dirs"])
        cmd = [sys.executable, "-m", "pytest", *task["pytest_targets"], "-q"]
        rec["command"] = " ".join(cmd)
        proc = subprocess.run(cmd, cwd=str(repo_a), env=sub_env, capture_output=True, text=True)
        so, se = logs_dir / f"{task['id']}.stdout.log", logs_dir / f"{task['id']}.stderr.log"
        so.write_text(proc.stdout, encoding="utf-8")
        se.write_text(proc.stderr, encoding="utf-8")
        rec["stdout_log"], rec["stderr_log"] = so.name, se.name
        rec["execution_status"] = "SUCCESS" if proc.returncode == 0 else "FAILED"
        exp_n = task.get("expected_passed_count")
        got_n = _parse_pytest_passed(proc.stdout)
        if proc.returncode != 0:
            rec["comparison_status"] = "MISMATCH" if exp_n is not None else "NOT VERIFIED"
        elif exp_n is not None:
            rec["comparison_status"] = "MATCH" if got_n == exp_n else "MISMATCH"
        else:
            rec["comparison_status"] = "NOT VERIFIED"
        rec["summary"] = (proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else f"exit={proc.returncode}")
    elif rtype == "pytest_multi_repo_a":
        all_stdout, all_stderr, summaries, cmds = [], [], [], []
        ok_exec = True
        all_match = True
        for s in task["sub_runs"]:
            sub_env = dict(os.environ)
            sub_env["PYTHONPATH"] = str(repo_a / s["pythonpath"])
            cmd = [sys.executable, "-m", "pytest", s["target"], "-q"]
            cmds.append(" ".join(cmd))
            proc = subprocess.run(cmd, cwd=str(repo_a), env=sub_env, capture_output=True, text=True)
            exp_n = s.get("expected_passed_count")
            got_n = _parse_pytest_passed(proc.stdout)
            all_stdout.append(f"=== {s['label']} (expected passed: {exp_n}) ===\n{proc.stdout}")
            all_stderr.append(f"=== {s['label']} ===\n{proc.stderr}")
            last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else f"exit={proc.returncode}"
            summaries.append(f"{s['label']}: {last}")
            if proc.returncode != 0:
                ok_exec = False
                all_match = False
            elif exp_n is not None and got_n != exp_n:
                all_match = False
        so, se = logs_dir / f"{task['id']}.stdout.log", logs_dir / f"{task['id']}.stderr.log"
        so.write_text("\n".join(all_stdout), encoding="utf-8")
        se.write_text("\n".join(all_stderr), encoding="utf-8")
        rec["stdout_log"], rec["stderr_log"] = so.name, se.name
        rec["command"] = " ; ".join(cmds)
        rec["execution_status"] = "SUCCESS" if ok_exec else "FAILED"
        rec["comparison_status"] = "MATCH" if (ok_exec and all_match) else "MISMATCH"
        rec["summary"] = " | ".join(summaries)
    else:
        rec["execution_status"] = "BLOCKED"
        rec["comparison_status"] = "NOT VERIFIED"
        rec["summary"] = f"Unsupported runner_type: {rtype}"

    rec["duration_s"] = round(time.monotonic() - t0, 3)
    return rec


def write_reports(out_dir: Path, run_id: str, scope: str, env: dict[str, Any], results: list[dict[str, Any]]) -> None:
    payload = {
        "run_id": run_id,
        "scope": scope,
        "generated_utc": utc_now(),
        "environment": env,
        "script_versions": {"reproduce_py": "2.0.0", "catalogue": "2.0.0"},
        "results": results,
    }
    (out_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "scope": scope,
        "generated_utc": payload["generated_utc"],
        "script_versions": payload["script_versions"],
        "environment": env,
    }, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_cols = [
        "task_id", "phase", "title", "reproducibility_status", "authorization_status",
        "execution_status", "comparison_status", "exact_version", "seeds",
        "duration_s", "summary", "comparison_evidence",
    ]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in csv_cols})

    md_lines = [
        f"# Reproduction Report — `{run_id}`",
        "",
        f"- **Scope:** `{scope}`",
        f"- **Generated (UTC):** {payload['generated_utc']}",
        f"- **Host / Python:** {env['os']} / Python {env['python_version']}",
        f"- **Canonical baseline:** `RTF 0.2.1` *(engineering `0.3.0/0.4.0/0.4.1` & NRTF prototypes remain unpromoted)*",
        "",
        "| Task | Phase | Reproducibility | Execution | Scientific Comparison | Summary |",
        "|---|---|---|---|---|---|",
    ]
    html_rows = []
    for r in results:
        md_lines.append(
            f"| `{r['task_id']}` | `{r['phase']}` | `{r['reproducibility_status']}` | `{r['execution_status']}` | `{r['comparison_status']}` | {r['summary']} |"
        )
        html_rows.append(
            "<tr>"
            f"<td><code>{html.escape(r['task_id'])}</code></td>"
            f"<td><code>{html.escape(r['phase'])}</code></td>"
            f"<td>{html.escape(r['reproducibility_status'])}</td>"
            f"<td><strong>{html.escape(r['execution_status'])}</strong></td>"
            f"<td><strong>{html.escape(r['comparison_status'])}</strong></td>"
            f"<td>{html.escape(r['summary'])}</td>"
            "</tr>"
        )
    (out_dir / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Reproduction Report — {html.escape(run_id)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;max-width:1200px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:6px 10px;text-align:left;vertical-align:top}}th{{background:#f3f4f6}}</style>
</head><body><h1>Reproduction Report — <code>{html.escape(run_id)}</code></h1>
<p><strong>Scope:</strong> <code>{html.escape(scope)}</code> | <strong>Generated (UTC):</strong> {html.escape(payload['generated_utc'])} | <strong>OS:</strong> {html.escape(env['os'])} | <strong>Python:</strong> {html.escape(env['python_version'])}</p>
<table><thead><tr><th>Task</th><th>Phase</th><th>Reproducibility</th><th>Execution</th><th>Scientific Comparison</th><th>Summary</th></tr></thead>
<tbody>{''.join(html_rows)}</tbody></table></body></html>
"""
    (out_dir / "REPORT.html").write_text(html_doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified reproduction CLI for Done-2005 RTF / NRTF / TBAF repositories."
    )
    parser.add_argument("--list", action="store_true", help="List all tasks grouped by reproducibility status.")
    parser.add_argument("--phases", action="store_true", help="List all phases and authorization status.")
    parser.add_argument("--info", metavar="TASK_ID", help="Show full metadata card for one task.")
    parser.add_argument("--phase-info", metavar="PHASE_ID", help="Show full metadata card for one phase.")
    parser.add_argument("--preflight", action="store_true", help="Check OS, Python, tools, disk, packages, and sibling repos.")
    parser.add_argument("--verify-evidence", action="store_true", help="Run read-only Repo B manifest & Phase 10 table checks.")
    parser.add_argument("--all", action="store_true", help="Run all FULLY REPRODUCIBLE tasks (reports blocked/unauthorized).")
    parser.add_argument("--phase", metavar="PHASE_ID", help="Select one phase (combine with --task to narrow).")
    parser.add_argument("--task", metavar="TASK_ID", help="Select one specific task.")
    parser.add_argument("--repo-a", type=Path, default=DEFAULT_REPO_A, help="Path to sibling RTF-NRTF-Tokenizer clone.")
    parser.add_argument("--repo-b", type=Path, default=DEFAULT_REPO_B, help="Path to sibling TBAF-Evidence clone.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: reproduction_results/<run_id>/).")
    parser.add_argument("--dry-run", action="store_true", help="Preview planned execution without running or writing files.")
    parser.add_argument("--resume", action="store_true", help="Skip tasks already marked SUCCESS in existing --out-dir/summary.json.")
    args = parser.parse_args()

    catalogue = load_catalogue()

    # Read-only informational modes
    if args.list:
        return cmd_list(catalogue)
    if args.phases:
        return cmd_phases(catalogue)
    if args.info:
        return cmd_info(catalogue, args.info)
    if args.phase_info:
        return cmd_phase_info(catalogue, args.phase_info)
    if args.preflight:
        return cmd_preflight(catalogue, args.repo_a, args.repo_b)

    # Validate mode selection
    if not (args.all or args.verify_evidence or args.phase or args.task):
        parser.print_help()
        return 2

    selected: list[dict[str, Any]] = []
    scope = ""
    if args.verify_evidence:
        scope = "verify-evidence"
        selected = [find_task(catalogue, "evidence-manifests"), find_task(catalogue, "phase10-table-checks")]
    elif args.all:
        scope = "all"
        selected = list(catalogue["tasks"])
    elif args.phase:
        p = find_phase(catalogue, args.phase)
        if not p:
            extra = " Phase 11 does not exist." if args.phase.lower().replace("-", "") == "phase11" else ""
            print(f"ERROR: Unknown phase '{args.phase}'.{extra} Run 'python reproduce.py --phases'.", file=sys.stderr)
            return 2
        if p["authorization_status"] in PHASE_DENIED_AUTH:
            print(
                f"REFUSED ({p['authorization_status']}): Phase '{p['id']}' ({p['name']}) cannot be executed.\n"
                f"Reason: {p['limitations']}",
                file=sys.stderr,
            )
            return 3
        phase_tasks = [find_task(catalogue, tid) for tid in p["execution_order"]]
        if args.task:
            t = find_task(catalogue, args.task)
            if t is None or t["id"] not in p["execution_order"]:
                print(
                    f"ERROR: Task '{args.task}' is not in phase '{p['id']}'. Valid tasks: {', '.join(p['execution_order'])}",
                    file=sys.stderr,
                )
                return 2
            selected = [t]
            scope = f"phase:{p['id']}/task:{t['id']}"
        else:
            selected = [x for x in phase_tasks if x is not None]
            scope = f"phase:{p['id']}"
    else:
        t = find_task(catalogue, args.task)
        if t is None:
            print(f"ERROR: Unknown task '{args.task}'. Run 'python reproduce.py --list'.", file=sys.stderr)
            return 2
        selected = [t]
        scope = f"task:{t['id']}"

    env = collect_env_info(args.repo_a, args.repo_b)
    rid = run_id_now()
    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / rid)
    logs_dir = out_dir / "logs"

    prior_ok: set[str] = set()
    if args.resume and not args.dry_run and (out_dir / "summary.json").is_file():
        prev = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        prior_ok = {r["task_id"] for r in prev.get("results", []) if r.get("execution_status") == "SUCCESS"}

    if not args.dry_run:
        logs_dir.mkdir(parents=True, exist_ok=True)

    results = []
    any_error = False
    for t in selected:
        if t["id"] in prior_ok:
            results.append({
                "task_id": t["id"],
                "phase": t["phase"],
                "title": t["title"],
                "reproducibility_status": t["status"],
                "authorization_status": t["authorization_status"],
                "exact_version": t["exact_version"],
                "seeds": t.get("seeds", "N/A"),
                "command": "",
                "execution_status": "NOT RUN",
                "comparison_status": "NOT VERIFIED",
                "duration_s": 0.0,
                "summary": "Skipped via --resume (previously SUCCESS).",
                "comparison_evidence": t["comparison_evidence"],
                "input_hashes": {},
                "stdout_log": "",
                "stderr_log": "",
            })
            continue
        rec = run_single_task(t, env, args.repo_a, args.repo_b, logs_dir, args.dry_run)
        results.append(rec)
        print(f"[{rec['execution_status']:<14s}] [{rec['comparison_status']:<12s}] {rec['task_id']:<24s} | {rec['summary']}")
        if rec["execution_status"] == "FAILED" or rec["comparison_status"] == "MISMATCH":
            any_error = True

    if not args.dry_run:
        write_reports(out_dir, rid, scope, env, results)
        print(f"\nOutputs saved to: {out_dir}")
    else:
        print("\nDry run complete — zero commands executed, zero files written.")

    # Non-zero exit if explicit single-task target was unauthorized/blocked
    if args.task and len(results) == 1 and results[0]["execution_status"] in ("NOT AUTHORIZED", "BLOCKED"):
        return 3
    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
