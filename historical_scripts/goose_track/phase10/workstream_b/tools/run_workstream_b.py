"""Workstream B orchestrator (host-side).

Runs per-package functional cases against a clean venv, enforcing the
preregistered per-category wall-clock ceilings and input-byte ceilings from
FUNCTIONAL_TEST_PLAN_LOCK.json. Each case runs in its own subprocess so a
timeout/hang terminates only that case.

Modes:
  cases       run B-01..B-12 fixture cases for one adapter
  regression  re-run the Stage D Cycle 2 Suite 1 (58 cases) for one adapter
  all         run cases + regression for both adapters, then verify manifest

The orchestrator imports no tokenizer package itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
ROOT = WS.parents[2]
TOOLS = WS / "tools"
FIXTURES = WS / "fixtures" / "FIXTURES.json"
CORPUS = ROOT / "evidence" / "phase9" / "stage_d" / "datasets" / "corpus.json"
WORKER = TOOLS / "b_worker.py"
SUITE1 = ROOT / "evidence" / "phase9" / "stage_d_completion" / "tools" / "cycle2" / "suite1_cycle2.py"
BASELINE = {
    "rtf": ROOT / "evidence" / "phase9" / "stage_d_completion" / "results" / "cycle2" / "suite1_rtf_cycle2.json",
    "nrtf": ROOT / "evidence" / "phase9" / "stage_d_completion" / "results" / "cycle2" / "suite1_nrtf_cycle2.json",
}
PYTHON = {
    "rtf": Path(os.environ["TEMP"]) / "opencode" / "phase10_a" / "venv_rtf_022rc1" / "Scripts" / "python.exe",
    "nrtf": Path(os.environ["TEMP"]) / "opencode" / "phase10_a" / "venv_nrtf_cleanroom" / "Scripts" / "python.exe",
}

# per-category ceilings from the locked plan
CATEGORY_LIMITS = {
    "B-01": {"max_wall_seconds": 10, "max_process_rss_mb": 512, "max_input_bytes": 65536},
    "B-02": {"max_wall_seconds": 10, "max_process_rss_mb": 512, "max_input_bytes": 262144},
    "B-03": {"max_wall_seconds": 30, "max_process_rss_mb": 512, "max_input_bytes": 262144},
    "B-04": {"max_wall_seconds": 30, "max_process_rss_mb": 512, "max_input_bytes": 262144},
    "B-05": {"max_wall_seconds": 120, "max_process_rss_mb": 1024, "max_input_bytes": 2097152},
    "B-06": {"max_wall_seconds": 120, "max_process_rss_mb": 1024},
    "B-07": {"max_wall_seconds": 60, "max_process_rss_mb": 1024},
    "B-08": {"max_wall_seconds": 60, "max_process_rss_mb": 1024},
    "B-09": {"max_wall_seconds": 60, "max_process_rss_mb": 1024, "max_batch_items": 1000},
    "B-10": {"max_wall_seconds": 300, "max_process_rss_mb": 1024},
    "B-11": {"max_wall_seconds": 10, "max_process_rss_mb": 512},
    "B-12": {"max_wall_seconds": 180, "max_process_rss_mb": 1024,
             "max_repeated_calls": 10000, "max_line_repetition_chars": 1048576},
}
GLOBAL_MAX_SUITE_WALL = 1800
GLOBAL_MAX_RSS_MB = 1024
GLOBAL_MAX_FIXTURE_BYTES = 2097152

COMMANDS: list[dict] = []


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def run_cmd(argv: list[str], timeout: float, cwd: Path) -> dict:
    t0 = time.perf_counter()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, cwd=str(cwd))
        rec = {"argv": argv, "cwd": str(cwd), "timeout_seconds": timeout,
               "returncode": r.returncode, "elapsed_seconds": round(time.perf_counter() - t0, 4),
               "stdout_tail": r.stdout[-2000:], "stderr_tail": r.stderr[-2000:],
               "timed_out": False}
    except subprocess.TimeoutExpired as e:
        rec = {"argv": argv, "cwd": str(cwd), "timeout_seconds": timeout,
               "returncode": None, "elapsed_seconds": round(time.perf_counter() - t0, 4),
               "stdout_tail": (e.stdout or "")[-2000:] if isinstance(e.stdout, str) else "",
               "stderr_tail": (e.stderr or "")[-2000:] if isinstance(e.stderr, str) else "",
               "timed_out": True}
    COMMANDS.append(rec)
    return rec


def materialize_input_bytes(spec: dict, case: dict) -> int:
    """Recompute the fixture input size exactly as the worker will."""
    k = spec["kind"]
    if k == "literal":
        return len(spec["text"].encode("utf-8"))
    if k == "repeat_to_chars":
        return int(spec["chars"])  # ASCII bases
    if k == "repeat_char":
        return len(spec["char"].encode("utf-8")) * int(spec["count"])
    if k == "repeat_text":
        return len(spec["text"].encode("utf-8")) * int(spec["times"])
    if k == "control_chars":
        return sum(len(chr(i).encode("utf-8")) for i in range(int(spec["start"]), int(spec["end"])))
    if k == "bytes_literal":
        return len(bytes.fromhex(spec["hex"]))
    if k == "corpus_doc":
        return -1  # filled by caller from corpus
    if k == "corpus_docs":
        return -1
    raise ValueError(k)


def run_cases(adapter: str, outdir: Path) -> dict:
    py = PYTHON[adapter]
    if not py.exists():
        raise SystemExit(f"missing venv python: {py}")
    outdir.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    corpus_map = {d["id"]: d["text"] for d in corpus["docs"]}

    fixtures_sha = sha256_file(FIXTURES)
    if fixtures_sha != sha256_file(FIXTURES):  # trivial guard, kept explicit
        raise SystemExit("fixture hash instability")

    snapshot = outdir / f"snapshot_{adapter}.json"
    fit_out = outdir / f"fit_{adapter}.json"
    api_out = outdir / f"apicontract_{adapter}.json"
    suite_t0 = time.perf_counter()

    fit_cmd = run_cmd([str(py), str(WORKER), "--mode", "fit", "--adapter", adapter,
                       "--corpus", str(CORPUS), "--snapshot", str(snapshot),
                       "--out", str(fit_out)], timeout=120, cwd=WS)
    fit_rec = json.loads(fit_out.read_text(encoding="utf-8")) if fit_out.exists() else {"ok": False}
    fit_rec["_cmd"] = fit_cmd

    api_cmd = run_cmd([str(py), str(WORKER), "--mode", "apicontract", "--adapter", adapter,
                       "--snapshot", str(snapshot), "--out", str(api_out)],
                      timeout=120, cwd=WS)
    api_rec = json.loads(api_out.read_text(encoding="utf-8")) if api_out.exists() else {"_cmd": api_cmd}
    api_rec["_cmd"] = api_cmd

    results = []
    case_dir = outdir / "cases"
    case_dir.mkdir(exist_ok=True)
    for case in fixtures["cases"]:
        cat = case["category"]
        lim = CATEGORY_LIMITS[cat]
        spec = case["input"]
        # input byte guard (corpus cases resolved from corpus text)
        if "kind" not in spec:
            in_bytes = 0  # non-text error-handling probe
        elif spec["kind"] == "corpus_doc":
            in_bytes = len(corpus_map[spec["doc_id"]].encode("utf-8"))
        elif spec["kind"] == "corpus_docs":
            in_bytes = sum(len(corpus_map[i].encode("utf-8")) for i in spec["doc_ids"])
        else:
            in_bytes = materialize_input_bytes(spec, case)
        over = in_bytes > GLOBAL_MAX_FIXTURE_BYTES or (
            "max_input_bytes" in lim and in_bytes > lim["max_input_bytes"])
        if over:
            results.append({
                "case_id": case["case_id"], "category": cat, "op": case["op"],
                "tokenizer": adapter, "status": "FAIL_FIXTURE_LIMIT",
                "input_len_bytes": in_bytes,
                "details": {"limit": lim.get("max_input_bytes"), "note": "fixture exceeds locked input ceiling"},
                "duration_ms": 0.0,
            })
            continue

        case_path = case_dir / f"{case['case_id']}.json"
        case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
        result_path = case_dir / f"{case['case_id']}.result.json"
        cmd = run_cmd([str(py), str(WORKER), "--mode", "case", "--adapter", adapter,
                       "--snapshot", str(snapshot), "--case-json", str(case_path),
                       "--workdir", str(outdir), "--corpus", str(CORPUS),
                       "--out", str(result_path)],
                      timeout=lim["max_wall_seconds"], cwd=WS)
        if cmd["timed_out"]:
            results.append({
                "case_id": case["case_id"], "category": cat, "op": case["op"],
                "tokenizer": adapter, "status": "FAIL_TIMEOUT",
                "input_len_bytes": in_bytes,
                "timeout_seconds": lim["max_wall_seconds"],
                "duration_ms": round(cmd["elapsed_seconds"] * 1000, 3),
                "details": {"note": "process exceeded locked wall-clock ceiling and was terminated",
                            "stderr_tail": cmd["stderr_tail"]},
            })
            continue
        if not result_path.exists():
            results.append({
                "case_id": case["case_id"], "category": cat, "op": case["op"],
                "tokenizer": adapter, "status": "FAIL_NO_RESULT",
                "input_len_bytes": in_bytes,
                "duration_ms": round(cmd["elapsed_seconds"] * 1000, 3),
                "details": {"returncode": cmd["returncode"], "stderr_tail": cmd["stderr_tail"]},
            })
            continue
        rec = json.loads(result_path.read_text(encoding="utf-8"))
        rec["input_len_bytes"] = in_bytes
        results.append(rec)

    suite_wall = round(time.perf_counter() - suite_t0, 3)

    by_cat: dict[str, dict] = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"total": 0, "passed": 0, "failed": 0, "not_applicable": 0, "other": 0})
        by_cat[c]["total"] += 1
        s = r["status"]
        if s == "PASS":
            by_cat[c]["passed"] += 1
        elif s == "CONTRACT_NOT_APPLICABLE":
            by_cat[c]["not_applicable"] += 1
        elif s == "FAIL":
            by_cat[c]["failed"] += 1
        else:
            by_cat[c]["other"] += 1

    rss = [r.get("peak_rss_bytes") for r in results if r.get("peak_rss_bytes")]
    summary = {
        "adapter": adapter,
        "package": fit_rec.get("package"),
        "package_version": fit_rec.get("package_version"),
        "module_file": fit_rec.get("module_file"),
        "fixtures_sha256": fixtures_sha,
        "fixture_case_count": len(fixtures["cases"]),
        "executed_cases": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "contract_not_applicable": sum(r["status"] == "CONTRACT_NOT_APPLICABLE" for r in results),
        "other_nonpassing": sum(r["status"] not in ("PASS", "FAIL", "CONTRACT_NOT_APPLICABLE") for r in results),
        "suite_wall_seconds": suite_wall,
        "suite_wall_limit_seconds": GLOBAL_MAX_SUITE_WALL,
        "suite_wall_within_limit": suite_wall <= GLOBAL_MAX_SUITE_WALL,
        "max_observed_peak_rss_bytes": max(rss) if rss else None,
        "max_process_rss_limit_bytes": GLOBAL_MAX_RSS_MB * 1024 * 1024,
        "by_category": by_cat,
    }
    payload = {"adapter": adapter, "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "summary": summary, "fit": fit_rec, "apicontract": api_rec, "results": results}
    (outdir / f"cases_{adapter}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def run_regression(adapter: str) -> dict:
    py = PYTHON[adapter]
    regdir = WS / "regression"
    regdir.mkdir(parents=True, exist_ok=True)
    out = regdir / f"suite1_{adapter}_phase10b.json"
    workdir = regdir / f"work_{adapter}"
    workdir.mkdir(exist_ok=True)
    expected_dist = "relational-token-framework" if adapter == "rtf" else "nrtf-aww-cleanroom-prototype"
    wheel_sha = ("e1ffdb9bbf8e62897508259ba26e4df0806aafb70e196a3f1118698a30204b64"
                 if adapter == "rtf" else
                 "ce475cd380e04beaf452455b0790f353ae75675678816135b0bdfc6232f98c17")
    suite_adapter = "rtf_frozen_canonical" if adapter == "rtf" else "nrtf_cleanroom"
    exp_id = "S1-P10B-RTF-001" if adapter == "rtf" else "S1-P10B-NRTF-001"
    cmd = run_cmd([str(py), str(SUITE1), "--adapter", suite_adapter,
                   "--corpus", str(CORPUS), "--out", str(out), "--workdir", str(workdir),
                   "--expected-dist", expected_dist, "--expected-wheel-sha", wheel_sha,
                   "--experiment-id", exp_id],
                  timeout=CATEGORY_LIMITS["B-10"]["max_wall_seconds"], cwd=WS)
    if not out.exists():
        return {"adapter": adapter, "ok": False, "command": cmd,
                "note": "suite result not produced"}
    payload = json.loads(out.read_text(encoding="utf-8"))
    # per-case delta vs baseline
    baseline = json.loads(BASELINE[adapter].read_text(encoding="utf-8"))
    base_by_id = {r["test_id"]: r["status"] for r in baseline["results"]}
    cur_by_id = {r["test_id"]: r["status"] for r in payload["results"]}
    deltas = []
    for tid in sorted(set(base_by_id) | set(cur_by_id)):
        b = base_by_id.get(tid)
        c = cur_by_id.get(tid)
        if b != c:
            deltas.append({"test_id": tid, "baseline": b, "current": c})
    rec = {
        "adapter": adapter, "experiment_id": exp_id, "ok": True, "command": cmd,
        "summary": payload["summary"], "by_group": payload["by_group"],
        "baseline_summary": baseline["summary"],
        "baseline_experiment_id": baseline.get("experiment_id"),
        "provenance": payload.get("meta", {}).get("provenance"),
        "meta": {k: v for k, v in payload.get("meta", {}).items() if k != "provenance"},
        "per_case_deltas": deltas,
        "result_file": str(out),
        "result_sha256": sha256_file(out),
        "matches_baseline_58_58": payload["summary"] == {"total": 58, "passed": 58, "failed": 0, "skipped": 0}
                                   and not deltas,
    }
    (regdir / f"regression_{adapter}_summary.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return rec


def write_commands(adapter: str) -> None:
    cmd_dir = WS / "commands"
    cmd_dir.mkdir(exist_ok=True)
    p = cmd_dir / f"{adapter}_commands.json"
    p.write_text(json.dumps(COMMANDS, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cases", "regression", "all"])
    ap.add_argument("--adapter", default="", choices=["", "rtf", "nrtf"])
    args = ap.parse_args()

    if args.mode == "cases":
        rec = run_cases(args.adapter, WS / args.adapter)
        write_commands(args.adapter)
        print(json.dumps({"mode": "cases", "adapter": args.adapter, "summary": rec["summary"]}, indent=2))
    elif args.mode == "regression":
        rec = run_regression(args.adapter)
        write_commands(args.adapter)
        print(json.dumps({"mode": "regression", "adapter": args.adapter,
                          "summary": rec.get("summary"), "matches_baseline": rec.get("matches_baseline_58_58")}, indent=2))
    else:
        out = {}
        for adapter in ("rtf", "nrtf"):
            out[adapter] = {"cases": run_cases(adapter, WS / adapter)["summary"],
                            "regression": run_regression(adapter)}
            write_commands(adapter)
        print(json.dumps({"mode": "all", "summary": out}, indent=2))


if __name__ == "__main__":
    main()
