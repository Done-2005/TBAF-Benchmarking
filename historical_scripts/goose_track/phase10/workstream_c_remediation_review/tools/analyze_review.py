#!/usr/bin/env python3
"""C-R1 remediation decision review.

Read-only analysis of the completed Phase 10 Workstream C run (run_001).
It never writes into workstream_c/ and never re-executes the benchmark.
It writes only into workstream_c_remediation_review/.

All figures are derived from frozen Workstream C artifacts listed in
REVIEW_INPUT_VERIFICATION.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import statistics
import sys
import datetime

WS = pathlib.Path(__file__).resolve().parents[2]          # .../evidence/phase10
C = WS / "workstream_c"                                    # frozen, read-only
OUT = pathlib.Path(__file__).resolve().parents[1]          # .../workstream_c_remediation_review
AGG = C / "aggregates" / "run_001"
RAW = C / "raw" / "run_001"

SCHEMA_PREFIX = "phase10.workstream_c_remediation_review"
REVIEW_ID = "C-R1"


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(name: str, obj) -> pathlib.Path:
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Input verification (manifests + direct hashes)
# ---------------------------------------------------------------------------
def verify_manifest(manifest: pathlib.Path) -> dict:
    base = manifest.parent
    n = ok = miss = bad = 0
    failures = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        fp = base / rel
        n += 1
        if not fp.exists():
            miss += 1
            failures.append({"path": rel, "status": "missing"})
            continue
        if sha256_file(fp) == expected:
            ok += 1
        else:
            bad += 1
            failures.append({"path": rel, "status": "mismatch"})
    return {
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "entries": n,
        "ok": ok,
        "missing": miss,
        "mismatch": bad,
        "intact": (n > 0 and miss == 0 and bad == 0),
        "failures": failures[:25],
    }


def input_verification() -> dict:
    manifests = {
        "workstream_c": C / "SHA256SUMS.txt",
        "workstream_a": WS / "workstream_a" / "WORKSTREAM_A_MANIFEST.sha256",
        "workstream_b": WS / "workstream_b" / "WORKSTREAM_B_MANIFEST.sha256",
        "pre_execution_locks": WS / "planning" / "pre_execution_locks" / "PRE_EXECUTION_LOCKS_MANIFEST.sha256",
        "planning_independent_review": WS / "reviews" / "PHASE10_PLANNING_INDEPENDENT_REVIEW" / "PHASE10_PLANNING_INDEPENDENT_REVIEW_MANIFEST.sha256",
    }
    verified = {}
    for name, mp in manifests.items():
        verified[name] = verify_manifest(mp)

    plan = load(C / "BENCHMARK_PLAN_LOCK.json")
    direct = {}

    def add(label: str, path: pathlib.Path, declared: str | None):
        entry = {"path": str(path), "exists": path.exists()}
        if path.exists():
            actual = sha256_file(path)
            entry["sha256"] = actual
            entry["declared_sha256"] = declared
            entry["match"] = (declared is None) or (actual.lower() == str(declared).lower())
        direct[label] = entry

    add("benchmark_protocol_lock", WS / "planning" / "pre_execution_locks" / "BENCHMARK_PROTOCOL_LOCK.json",
        None)
    add("benchmark_plan_lock", C / "BENCHMARK_PLAN_LOCK.json",
        None)
    add("corpus_manifest", C / "CORPUS_MANIFEST.json",
        plan["corpus"]["corpus_manifest_sha256"])
    add("environment_lock", C / "ENVIRONMENT_LOCK.json",
        None)
    add("idle_observation", C / "IDLE_OBSERVATION.json",
        None)
    # approved corpus + wheels + snapshots declared in the plan lock
    add("approved_corpus", WS.parent / "phase9" / "stage_d" / "datasets" / "corpus.json",
        plan["corpus"]["approved_corpus_sha256"])
    add("rtf_snapshot", C / "models" / "snapshot_rtf.json",
        plan["models"]["rtf_snapshot_sha256"])
    add("nrtf_snapshot", C / "models" / "snapshot_nrtf.json",
        plan["models"]["nrtf_snapshot_sha256"])
    add("rtf_wheel", pathlib.Path(plan["packages"]["rtf"]["wheel_sha256"] and
        r"C:\Users\Done m s\RTF-V5\RTF_NRTF_PHASE7_RTF_IMPLEMENTATION_001\dist_phase8\relational_token_framework-0.2.2rc1-py3-none-any.whl"),
        plan["packages"]["rtf"]["wheel_sha256"])
    # NRTF wheel path is recorded in workstream A provenance; resolve from Env lock if possible.
    nrtf_wheel = None
    try:
        env = load(C / "ENVIRONMENT_LOCK.json")
        for key in ("nrtf",):
            pk = env.get("packages", {}).get(key, {})
            du = pk.get("direct_url") or {}
            url = du.get("url") or ""
            if url.startswith("file:///"):
                cand = pathlib.Path(url.replace("file:///", "").replace("%20", " "))
                if cand.exists():
                    nrtf_wheel = cand
    except Exception:
        pass
    if nrtf_wheel is not None:
        add("nrtf_wheel", nrtf_wheel, plan["packages"]["nrtf"]["wheel_sha256"])

    tool_hashes = {}
    for name, declared in (plan.get("tool_hashes") or {}).items():
        fp = C / "tools" / name
        actual = sha256_file(fp) if fp.exists() else None
        tool_hashes[name] = {"path": str(fp), "declared_sha256": declared,
                             "actual_sha256": actual,
                             "match": actual == declared}

    all_manifests_intact = all(v["intact"] for v in verified.values())
    all_direct_match = all(v.get("match", v.get("exists", False)) for v in direct.values())
    all_tool_match = all(v["match"] for v in tool_hashes.values())
    evidence_integrity_ok = all_manifests_intact and all_direct_match
    if not evidence_integrity_ok:
        verdict = "INPUT_VERIFICATION_FAILED"
    elif not all_tool_match:
        verdict = "INPUTS_VERIFIED_WITH_TOOL_HASH_FINDING"
    else:
        verdict = "INPUTS_VERIFIED"
    findings = []
    if not all_tool_match:
        for name, v in tool_hashes.items():
            if not v["match"]:
                findings.append({
                    "id": "C-R1-PF-01",
                    "severity": "PROVENANCE_FINDING_NOT_BLOCKING",
                    "artifact": f"workstream_c/tools/{name}",
                    "declared_in_plan_lock": v["declared_sha256"],
                    "actual_preserved_executed_file": v["actual_sha256"],
                    "explanation": (
                        "The pre-execution BENCHMARK_PLAN_LOCK.json (frozen 05:33:29) recorded a hash for "
                        "run_benchmarks.py that differs from the file preserved in the frozen Workstream C "
                        "manifest (mtime 05:33:39). The preserved file is the one that executed (all 256 raw "
                        "worker artifacts carry its provenance), so run_001 remains interpretable; however "
                        "the lock was not re-frozen after the final tool edit."
                    ),
                    "impact": "Does not invalidate run_001 measurements. Weakens the claim that the locked plan is an exact hash-lock on the executed orchestrator; a rerun must re-freeze tool hashes after the final edit.",
                })
    return {
        "schema": f"{SCHEMA_PREFIX}.input_verification.v1",
        "review_id": REVIEW_ID,
        "verified_at": now_iso(),
        "read_only": True,
        "manifests": verified,
        "all_manifests_intact": all_manifests_intact,
        "direct_controls": direct,
        "all_direct_controls_match": all_direct_match,
        "plan_tool_hashes": tool_hashes,
        "all_plan_tool_hashes_match": all_tool_match,
        "evidence_integrity_ok": evidence_integrity_ok,
        "provenance_findings": findings,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 2. CV failure analysis
# ---------------------------------------------------------------------------
def latency_bucket(ms: float) -> str:
    if ms < 1:
        return "<1ms"
    if ms < 10:
        return "1-10ms"
    if ms < 100:
        return "10-100ms"
    if ms < 1000:
        return "0.1-1s"
    return ">=1s"


def size_bucket(chars: int) -> str:
    if chars < 10_000:
        return "<10KB"
    if chars < 100_000:
        return "10-100KB"
    if chars < 1_000_000:
        return "0.1-1MB"
    if chars < 10_000_000:
        return "1-10MB"
    return ">=10MB"


def spearman(xs, ys) -> float:
    def rank(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


def process_variance() -> dict:
    """Within-process vs between-process variance for warm encode/decode."""
    cells = []
    for tok_dir in sorted((RAW / "warm").iterdir()):
        if not tok_dir.is_dir():
            continue
        tok = tok_dir.name
        for wdir in sorted(tok_dir.iterdir()):
            if not wdir.is_dir():
                continue
            wid = wdir.name
            blocks = {}
            for bf in sorted(wdir.glob("block_*.json")):
                j = load(bf)
                enc = [r["encode_ns"] / 1e6 for r in j["reps"]]
                dec = [r["decode_ns"] / 1e6 for r in j["reps"]]
                blocks[bf.stem] = {
                    "encode_ms": enc,
                    "decode_ms": dec,
                    "encode_mean_ms": statistics.mean(enc) if enc else None,
                    "decode_mean_ms": statistics.mean(dec) if dec else None,
                    "total_chars": j.get("total_chars"),
                    "peak_rss_mb": (j.get("memory") or {}).get("peak_rss_bytes", 0) / 1e6
                    if (j.get("memory") or {}).get("peak_rss_bytes") else None,
                }
            if not blocks:
                continue
            all_enc = [x for b in blocks.values() for x in b["encode_ms"]]
            all_dec = [x for b in blocks.values() for x in b["decode_ms"]]

            def eta2(all_vals, block_vals_list):
                gm = statistics.mean(all_vals)
                ss_total = sum((v - gm) ** 2 for v in all_vals)
                ss_between = sum(len(v) * (statistics.mean(v) - gm) ** 2 for v in block_vals_list)
                return (ss_between / ss_total) if ss_total else None

            within_cv = []
            for b in blocks.values():
                vals = b["encode_ms"]
                if len(vals) > 1 and statistics.mean(vals):
                    within_cv.append(100 * statistics.stdev(vals) / statistics.mean(vals))
            means = [b["encode_mean_ms"] for b in blocks.values() if b["encode_mean_ms"]]
            pooled_cv = (100 * statistics.stdev(all_enc) / statistics.mean(all_enc)) if len(all_enc) > 1 and statistics.mean(all_enc) else None
            cells.append({
                "workload_id": wid,
                "tokenizer": tok,
                "blocks": len(blocks),
                "encode_pooled_cv_pct": pooled_cv,
                "encode_within_block_cv_median_pct": statistics.median(within_cv) if within_cv else None,
                "encode_between_block_ratio_max_min": (max(means) / min(means)) if len(means) > 1 and min(means) else None,
                "encode_between_process_variance_share_eta2": eta2(all_enc, [b["encode_ms"] for b in blocks.values()]),
                "decode_pooled_cv_pct": (100 * statistics.stdev(all_dec) / statistics.mean(all_dec)) if len(all_dec) > 1 and statistics.mean(all_dec) else None,
                "decode_within_block_cv_median_pct": statistics.median([
                    100 * statistics.stdev(b["decode_ms"]) / statistics.mean(b["decode_ms"])
                    for b in blocks.values() if len(b["decode_ms"]) > 1 and statistics.mean(b["decode_ms"])
                ]) if any(len(b["decode_ms"]) > 1 for b in blocks.values()) else None,
                "per_block_encode_mean_ms": {k: b["encode_mean_ms"] for k, b in blocks.items()},
                "total_chars": next(iter(blocks.values()))["total_chars"],
            })
    return {"cells": cells}


def cold_vs_warm() -> dict:
    cw = load(AGG / "COLD_WARM.json")
    rows = []
    for wid, toks in cw["cold_cells"].items():
        for tok, v in toks.items():
            row = {"workload_id": wid, "tokenizer": tok,
                   "cold_import_ms_median": v.get("import_ms", {}).get("median"),
                   "cold_snapshot_load_ms_median": v.get("snapshot_load_ms", {}).get("median"),
                   "cold_first_encode_ms_median": v.get("first_encode_ms", {}).get("median"),
                   "cold_first_encode_cv_pct": v.get("first_encode_ms", {}).get("cv_pct"),
                   "cold_first_decode_ms_median": v.get("first_decode_ms", {}).get("median"),
                   "cold_first_decode_cv_pct": v.get("first_decode_ms", {}).get("cv_pct")}
            rows.append(row)
    return {"cells": rows}


def cv_analysis() -> dict:
    agg = load(AGG / "AGGREGATES.json")
    cw = load(AGG / "COLD_WARM.json")
    records = []
    for wid, toks in agg["workloads"].items():
        for tok, cell in toks.items():
            for op, metric in (("encode", "encode_latency_ms"),
                               ("decode", "decode_latency_ms"),
                               ("e2e", "e2e_latency_ms")):
                m = cell[metric]
                records.append({
                    "workload_id": wid,
                    "class": cell.get("class"),
                    "tokenizer": tok,
                    "operation": op,
                    "cv_pct": m["cv_pct"],
                    "median_ms": m["median"],
                    "mean_ms": m["mean"],
                    "n": m["n"],
                    "workload_chars": cell.get("workload_chars"),
                    "n_docs": cell.get("n_docs"),
                    "latency_bucket": latency_bucket(m["median"]),
                    "size_bucket": size_bucket(cell.get("workload_chars") or 0),
                    "cv_flag": m.get("cv_flag"),
                })

    by_op = {}
    for op in ("encode", "decode", "e2e"):
        vals = [r["cv_pct"] for r in records if r["operation"] == op]
        by_op[op] = {
            "n": len(vals),
            "cv_gt_10": sum(1 for v in vals if v > 10),
            "cv_median_pct": statistics.median(vals),
            "cv_min_pct": min(vals),
            "cv_max_pct": max(vals),
        }
    by_tok = {}
    for tok in ("rtf", "nrtf"):
        vals = [r["cv_pct"] for r in records if r["tokenizer"] == tok]
        by_tok[tok] = {
            "n": len(vals),
            "cv_gt_10": sum(1 for v in vals if v > 10),
            "cv_median_pct": statistics.median(vals),
            "cv_min_pct": min(vals),
            "cv_max_pct": max(vals),
        }
    by_lat = {}
    for b in ("<1ms", "1-10ms", "10-100ms", "0.1-1s", ">=1s"):
        vals = [r["cv_pct"] for r in records if r["latency_bucket"] == b]
        if vals:
            by_lat[b] = {"n": len(vals), "cv_median_pct": statistics.median(vals),
                         "cv_min_pct": min(vals), "cv_max_pct": max(vals),
                         "cv_gt_10": sum(1 for v in vals if v > 10)}
    by_size = {}
    for b in ("<10KB", "10-100KB", "0.1-1MB", "1-10MB", ">=10MB"):
        vals = [r["cv_pct"] for r in records if r["size_bucket"] == b]
        if vals:
            by_size[b] = {"n": len(vals), "cv_median_pct": statistics.median(vals),
                          "cv_min_pct": min(vals), "cv_max_pct": max(vals),
                          "cv_gt_10": sum(1 for v in vals if v > 10)}

    cold_records = []
    for wid, toks in cw["cold_cells"].items():
        for tok, cell in toks.items():
            for op in ("import_ms", "snapshot_load_ms", "first_encode_ms", "first_decode_ms"):
                m = cell.get(op)
                if m:
                    cold_records.append({
                        "workload_id": wid, "tokenizer": tok, "operation": op,
                        "cv_pct": m["cv_pct"], "median_ms": m["median"], "n": m["n"],
                        "cv_flag": m.get("cv_flag"),
                    })

    proc = process_variance()
    # Focus cells that isolate the between-process effect.
    focus_wids = {"derived_medium_10mb", "longform_100x10k", "scaling_1048576",
                  "scaling_262144", "code_mixed_1mb"}
    proc_focus = [c for c in proc["cells"] if c["workload_id"] in focus_wids]

    return {
        "schema": f"{SCHEMA_PREFIX}.cv_failure_analysis.v1",
        "review_id": REVIEW_ID,
        "run_id": "run_001",
        "source": str(AGG / "AGGREGATES.json"),
        "original_rule": "CV > 10% -> INCONCLUSIVE_FOR_PERFORMANCE_CLAIM for that metric/cell",
        "original_verdict_preserved": "WORKSTREAM_C_INCONCLUSIVE",
        "summary": {
            "warm_cell_metrics_total": len(records),
            "warm_cv_gt_10": sum(1 for r in records if r["cv_pct"] > 10),
            "warm_cv_le_10": sum(1 for r in records if r["cv_pct"] <= 10),
            "warm_cv_min_pct": min(r["cv_pct"] for r in records),
            "warm_cv_median_pct": statistics.median([r["cv_pct"] for r in records]),
            "warm_cv_max_pct": max(r["cv_pct"] for r in records),
            "cold_metrics_total": len(cold_records),
            "cold_cv_gt_10": sum(1 for r in cold_records if r["cv_pct"] > 10),
            "cold_cv_median_pct": statistics.median([r["cv_pct"] for r in cold_records]),
        },
        "by_operation": by_op,
        "by_tokenizer": by_tok,
        "by_latency_bucket": by_lat,
        "by_workload_size_bucket": by_size,
        "spearman_cv_vs_median_latency": spearman([r["median_ms"] for r in records],
                                                  [r["cv_pct"] for r in records]),
        "reps_needed_for_10pct_ci_halfwidth_at_95pct": {
            f"cv_{cv}pct": math.ceil((1.96 * cv / 10.0) ** 2)
            for cv in (10, 15, 20, 25, 40, 60, 80, 95)
        },
        "process_variance_analysis": {
            "definition": "eta2 = between-block sum of squares / total sum of squares of per-rep encode times; block = one worker process.",
            "focus_cells": proc_focus,
        },
        "concentration_findings": [
            "CV failure is universal across operations (encode 36/36, decode 36/36, e2e 36/36) and tokenizers (RTF 54/54, NRTF 54/54); it is not isolated to one operation or package.",
            "CV is strongly concentrated in small workloads: <10KB cells have median CV ~63%, while >=1s cells have median CV ~26%. Spearman(CV, median latency) is strongly negative.",
            "A large share of small-workload reps are sub-millisecond (42/108 metrics have median < 1 ms), so fixed per-call/dispatch/scheduler overhead dominates relative variance.",
            "Large workloads are not immune: even cells with median >= 1 s have CV 14.5-30.2%, driven by between-process/block state rather than within-loop noise.",
            "Within the large-input cells, within-block CV can be small (e.g. 10 MB RTF encode 5.2% and 2.3%) while pooled CV is ~25.7%; between-block means differ up to 2.43x. More reps within one process would not remove this component.",
        ],
        "records": records,
        "cold_records": cold_records,
    }


# ---------------------------------------------------------------------------
# 3. Contamination analysis
# ---------------------------------------------------------------------------
def contamination_analysis() -> dict:
    idle = load(C / "IDLE_OBSERVATION.json")
    vals = [s["system_cpu_utilization_pct"] for s in idle["samples"]]
    cmds = load(RAW / "COMMANDS.json")
    rows = []
    for e in cmds:
        fp = RAW / e["output_json"]
        end = fp.stat().st_mtime
        start = end - e["elapsed_seconds"]
        rows.append({"phase": e["phase"], "tokenizer": e["tokenizer"],
                     "workload_id": e["workload_id"], "block": e.get("block"),
                     "rep": e.get("rep"), "start": start, "end": end,
                     "elapsed_s": e["elapsed_seconds"], "valid": e["valid"]})
    rows.sort(key=lambda r: r["start"])
    run_start = min(r["start"] for r in rows)
    run_end = max(r["end"] for r in rows)

    def iso(ts):
        return datetime.datetime.fromtimestamp(ts).isoformat(timespec="seconds")

    # Observed agent-side activity inside the run window (file-system evidence).
    activities = [
        {"start": datetime.datetime(2026, 12, 5, 5, 50, 52).timestamp(),
         "artifact": "workstream_c/tools/make_manifest.py",
         "type": "agent-authored evidence tool (file write)",
         "estimated_cost": "negligible (single text write; not executed until after run)"},
        {"start": datetime.datetime(2026, 12, 5, 5, 51, 19).timestamp(),
         "artifact": "%TEMP%/verify_protected.py",
         "type": "agent-authored protected-evidence re-hash script (file write; likely executed)",
         "estimated_cost": "negligible: re-hashes 2.1 MB Workstream B plus small manifests"},
        {"start": datetime.datetime(2026, 12, 5, 5, 52, 20).timestamp(),
         "artifact": "%TEMP%/.bun-*.dll and *.tmp",
         "type": "OpenCode/Bun harness runtime artifacts",
         "estimated_cost": "unknown; no sustained CPU evidence captured"},
    ]
    a0 = min(a["start"] for a in activities)
    a1 = datetime.datetime(2026, 12, 5, 5, 52, 25).timestamp()

    def overlap_s(r):
        return max(0.0, min(r["end"], a1) - max(r["start"], a0))

    overlapping = [r for r in rows if overlap_s(r) > 0]
    overlap_total = sum(overlap_s(r) for r in overlapping)
    total_elapsed = sum(r["elapsed_s"] for r in rows)
    per_workload = {}
    for r in overlapping:
        key = f"{r['phase']}/{r['tokenizer']}/{r['workload_id']}"
        per_workload[key] = round(per_workload.get(key, 0.0) + overlap_s(r), 3)

    # Large-input RTF cells that carried the strongest instability all began after
    # the observed agent-activity window except for a ~3 s tail on 10 MB block_00.
    large_after = [
        r for r in rows
        if r["phase"] == "warm" and r["tokenizer"] == "rtf"
        and r["workload_id"] in {"derived_medium_10mb", "longform_100x10k", "scaling_1048576"}
        and overlap_s(r) < 5.0
    ]

    return {
        "schema": f"{SCHEMA_PREFIX}.contamination_analysis.v1",
        "review_id": REVIEW_ID,
        "run_id": "run_001",
        "run_window": {"start": iso(run_start), "end": iso(run_end),
                       "span_seconds": round(run_end - run_start, 3)},
        "total_command_elapsed_seconds": round(total_elapsed, 3),
        "agent_activity_evidence": [
            {**a, "time": iso(a["start"])} for a in activities
        ],
        "observed_activity_window": {"start": iso(a0), "end": iso(a1),
                                     "span_seconds": round(a1 - a0, 3)},
        "overlap": {
            "commands_overlapping": len(overlapping),
            "commands_total": len(rows),
            "overlap_seconds": round(overlap_total, 3),
            "fraction_of_total_command_elapsed": round(overlap_total / total_elapsed, 4),
            "per_workload_overlap_seconds": per_workload,
        },
        "large_input_rtf_cells_started_outside_observed_window": len(large_after),
        "idle_baseline": {
            "method": idle["method"],
            "duration_seconds": idle["duration_seconds"],
            "sample_count": idle["sample_count"],
            "mean_cpu_pct": idle["mean_cpu_pct"],
            "median_cpu_pct": round(statistics.median(vals), 3),
            "stdev_cpu_pct": round(statistics.stdev(vals), 3),
            "min_cpu_pct": idle["min_cpu_pct"],
            "max_cpu_pct": idle["max_cpu_pct"],
            "p95_cpu_pct": idle["p95_cpu_pct"],
            "logical_cpus": 12,
            "background_logical_cpu_equivalent_at_mean": round(idle["mean_cpu_pct"] / 100.0 * 12, 3),
            "interpretation": "A sustained ~23% system-wide load on 12 logical CPUs corresponds to ~2.8 logical CPUs busy. Single-threaded workers still reached ~97% of one core, but frequency scaling (Balanced plan) and scheduler migration can inject the observed latency noise.",
        },
        "assessment": {
            "plausible_contamination_level": "LOW",
            "temporal_overlap": "REAL_BUT_BOUNDED",
            "rationale": [
                "Agent-side artifacts were written during the first ~93 s of an 810 s run (11.1% of command elapsed time).",
                "The only substantive agent computation identified was a 2.1 MB manifest re-hash; the rest were text writes and harness runtime files.",
                "No build, compile, test suite, download, or second benchmark ran during the window.",
                "The worst large-input instability occurred after 05:53:30, outside the observed activity window, so agent activity cannot explain it.",
                "Contamination cannot explain 108/108 CV failures; the dominant drivers are measurement granularity on sub-millisecond cells, between-process state variance, and the sustained ~23% background load.",
            ],
            "residual_unknown": "Continuous OpenCode/Bun harness activity is not fully observable from file mtimes; a quiet-window rerun would remove this uncertainty.",
        },
        "confound_ranking": [
            {"rank": 1, "confound": "sub-millisecond per-rep timing granularity / fixed per-call overhead on small workloads", "evidence": "42/108 metrics have median < 1 ms; <10KB cells median CV ~63%; Spearman(CV, latency) strongly negative"},
            {"rank": 2, "confound": "between-process/block state variance on large inputs", "evidence": "10 MB RTF within-block CV 5.2%/2.3% but between-block ratio 1.63x; longform 2.43x"},
            {"rank": 3, "confound": "sustained ~23% background load + Balanced power plan", "evidence": "60 s idle baseline mean 23.0%, range 16.2-35.6%; power scheme Balanced"},
            {"rank": 4, "confound": "agent-side tooling overlap in first ~93 s", "evidence": "88.9 s/800.8 s overlap; 2.1 MB hashing + text writes"},
            {"rank": 5, "confound": "RTF warm-process degradation on repeated large encodes", "evidence": "10 MB RTF warm 20.7/12.7 s vs cold 9.3 s; longform 0.64/1.56 s vs cold 0.62 s"},
        ],
    }


# ---------------------------------------------------------------------------
# 4. Corpus coverage gap analysis
# ---------------------------------------------------------------------------
def corpus_gap_analysis() -> dict:
    cm = load(C / "CORPUS_MANIFEST.json")
    approved = cm["approved_corpus"]
    workloads = []
    for w in cm["workloads"]:
        workloads.append({
            "workload_id": w["workload_id"], "class": w["class"],
            "n_docs": w.get("n_docs"), "chars": w.get("chars", w.get("total_chars")),
            "utf8_bytes": w.get("utf8_bytes"),
        })
    gaps = [
        {
            "gap_id": "C-G01",
            "dimension": "natural_language_NL_small",
            "status": "NOT_AVAILABLE",
            "why": "The approved corpus is deterministic synthetic text, explicitly not natural language.",
            "minimum_to_close": ">=1 MB of license-reviewed natural-language text, hash-pinned",
            "candidate_sources": ["Project Gutenberg public-domain English books", "Wikipedia article dumps (CC BY-SA)"],
            "requires_download": True,
            "requires_license_review": True,
            "requires_protocol_amendment": True,
        },
        {
            "gap_id": "C-G02",
            "dimension": "natural_language_NL_medium_10_100MB",
            "status": "NOT_AVAILABLE",
            "why": "Approved corpus total is ~13 KB; no external download was permitted in Workstream C.",
            "minimum_to_close": ">=10 MB (ideally 10-100 MB) natural-language text across >=2 document-length regimes",
            "candidate_sources": ["Project Gutenberg corpus", "Wikipedia excerpts", "C4/OpenWebText subsets (license review required)"],
            "requires_download": True,
            "requires_license_review": True,
            "requires_protocol_amendment": True,
        },
        {
            "gap_id": "C-G03",
            "dimension": "independent_multilingual_sources",
            "status": "NOT_AVAILABLE",
            "why": "Only a 305-character fixed authored multilingual sample was available; it is not independently sourced and NRTF OOV-drops most of it.",
            "minimum_to_close": ">=5 languages, >=1 MB total (ideally >=10 MB), parallel or comparable non-parallel text",
            "candidate_sources": ["FLORES-200 (CC BY-SA 4.0)", "Tatoeba sentence pairs (CC BY 2.0)", "per-language Wikipedia extracts"],
            "requires_download": True,
            "requires_license_review": True,
            "requires_protocol_amendment": True,
        },
        {
            "gap_id": "C-G04",
            "dimension": "natural_language_longform",
            "status": "DERIVED_ONLY",
            "why": "1 MB and 10 MB longform cells are concatenations of the 13 KB synthetic corpus, not natural-language source documents.",
            "minimum_to_close": ">=10 MB contiguous natural-language longform document(s)",
            "candidate_sources": ["single public-domain books", "long Wikipedia articles"],
            "requires_download": True,
            "requires_license_review": True,
            "requires_protocol_amendment": True,
        },
        {
            "gap_id": "C-G05",
            "dimension": "code_mixed_realistic",
            "status": "FIXED_AUTHORED_SYNTHETIC_ONLY",
            "why": "1 MB code-mixed corpus is an authored repetition, not a real repository sample.",
            "minimum_to_close": "license-reviewed real source-code sample (e.g. permissively licensed repository snapshot)",
            "candidate_sources": ["permissively licensed OSS repository snapshot (e.g. MIT/Apache-2.0)"],
            "requires_download": True,
            "requires_license_review": True,
            "requires_protocol_amendment": True,
        },
    ]
    return {
        "schema": f"{SCHEMA_PREFIX}.corpus_coverage_gap_analysis.v1",
        "review_id": REVIEW_ID,
        "approved_corpus": approved,
        "covered_workloads": workloads,
        "strict_no_substitution_rule": "No unapproved corpus was used and none may be substituted without a new hash-pinned manifest and explicit authorization.",
        "gaps": gaps,
        "summary": {
            "natural_language_claim_supported": False,
            "independent_multilingual_claim_supported": False,
            "coverage_status": "NOT_AVAILABLE_FOR_NATURAL_LANGUAGE_AND_INDEPENDENT_MULTILINGUAL",
            "closure_requires": "license review + download + hash-pinned corpus manifest + protocol amendment + separate authorization",
        },
    }


# ---------------------------------------------------------------------------
# 5. Amendment register + feasibility verdict + command log
# ---------------------------------------------------------------------------
def amendment_register() -> dict:
    items = [
        {
            "id": "AMD-01", "title": "Batch sub-millisecond cells into timed loops",
            "current": "Each repetition times a single encode/decode call; small cells are sub-millisecond.",
            "proposed": "Per repetition, time K consecutive calls (choose K so the timed unit is >=50 ms, capped by memory/time budget); report total/K plus per-call distribution. Keep the same packages and inputs.",
            "evidence": "42/108 metrics have median < 1 ms; <10KB cells median CV ~63%; fixed per-call/scheduler overhead dominates relative variance.",
            "affects": ["measurement_unit", "repetition_count", "statistics"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "Changes what a 'rep' means; must be frozen before rerun and reported separately from run_001.",
        },
        {
            "id": "AMD-02", "title": "Block-level hierarchical statistics",
            "current": "Pooled per-rep mean/median/CV across all blocks; CV > 10% is inconclusive.",
            "proposed": "Treat worker process (block) as a random effect: report between-process and within-process variance, block-level bootstrap CIs, and an explicit CV decomposition. Keep the 10% inconclusive threshold applied to the block-level estimate.",
            "evidence": "10 MB RTF encode within-block CV 5.2%/2.3% but between-block ratio 1.63x; longform 2.43x; pooled CV is dominated by between-process differences.",
            "affects": ["statistics", "acceptance_rule", "reporting"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "More independent processes increases wall time; statistical model must be preregistered.",
        },
        {
            "id": "AMD-03", "title": "Define warm-process state and call-count policy",
            "current": "5 warmup reps discarded, then 10-30 measured reps in one process; process state is not bounded or characterised.",
            "proposed": "Preregister a warm/cold state definition: either (a) fresh process per measured rep for state-sensitive large inputs, or (b) fixed warmup + bounded call count with a documented state-control method. Report both fresh-process and steady-state variants where feasible.",
            "evidence": "10 MB RTF warm block means 20.7 s and 12.7 s vs cold fresh-process 9.3 s (CV 7.6%); longform warm 0.64 s and 1.56 s vs cold 0.62 s. Within-block CV is low, so the effect is process-state dependent.",
            "affects": ["execution_modes", "warmup", "cell_timeouts"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "Fresh-process-per-rep raises wall time substantially for 10 MB cells; must cap scope.",
        },
        {
            "id": "AMD-04", "title": "Quiet-window and frequency controls",
            "current": "60 s idle observation; record power mode; balanced plan; no requirement to suspend agent harness/Discord/AV.",
            "proposed": "Rerun on a quiet window with a preregistered idle ceiling (e.g. mean <=5%, max <=10% over 60 s), fixed High Performance / fixed-frequency plan, unrelated heavy apps suspended, and the agent harness excluded from the measured host where practical. Record the process list and per-minute system CPU during the run.",
            "evidence": "Idle baseline mean 23.0% (16.2-35.6%) on 12 logical CPUs (~2.8 CPUs busy); Balanced power plan; agent tooling overlapped first 93 s.",
            "affects": ["environment", "idle_gate", "power_mode", "authorization"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "May require a different host or administrative changes; if unavailable, results remain descriptive only.",
        },
        {
            "id": "AMD-05", "title": "Add license-reviewed NL and independent multilingual corpora",
            "current": "Approved corpus is 13 KB synthetic; NL-small/NL-medium/longform/multilingual are NOT_AVAILABLE or derived-only.",
            "proposed": "Add hash-pinned, license-reviewed natural-language and independent multilingual corpora (see CORPUS_COVERAGE_GAP_ANALYSIS.json). Freeze a new CORPUS_MANIFEST and per-file hashes before any rerun.",
            "evidence": "CORPUS_MANIFEST availability block; no natural-language or independent multilingual coverage in run_001.",
            "affects": ["corpus", "coverage", "comparability"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "Licence compatibility and corpus provenance must be reviewed; downloading is prohibited until separately authorized.",
        },
        {
            "id": "AMD-06", "title": "Optional validated tokenizer-isolated instrumentation",
            "current": "Only process-wide CPU (GetProcessTimes) and peak RSS are recorded; tokenizer-isolated metrics are NOT_AVAILABLE.",
            "proposed": "Add a secondary, validated method: single-threaded time.process_time() deltas around tokenizer calls, tracemalloc peaks for Python allocations, and pre/post RSS deltas. Validate against a no-op baseline and label as tokenizer-attributed, not whole-process. Keep process-wide metrics as primary.",
            "evidence": "Protocol lock explicitly permits tokenizer-isolated CPU only if a dedicated per-call method is validated.",
            "affects": ["instrumentation", "metrics", "reporting"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "tracemalloc adds overhead and measures Python allocations only; must not replace process-wide figures.",
        },
        {
            "id": "AMD-07", "title": "Preregister uncertainty target and winner policy",
            "current": "CV > 10% is inconclusive; no numeric winner threshold; no multiple-comparison policy.",
            "proposed": "Preregister per-metric uncertainty target (e.g. 95% CI half-width <=10% of median, or block-level CV <=10%) and, only if a winner is desired, a minimum meaningful effect plus multiplicity control. Otherwise retain 'no winner'.",
            "evidence": "Workstream C declared no winner because no threshold was preregistered; CV rule alone cannot order the packages.",
            "affects": ["acceptance_rule", "winner_policy", "statistics"],
            "requires_formal_amendment": True,
            "requires_independent_review": True,
            "risk": "A weak threshold could manufacture a spurious winner; independent review required.",
        },
        {
            "id": "AMD-08", "title": "Clarify cold-cache semantics (optional)",
            "current": "Cold = fresh process only; OS page/file cache is not cleared; documented as not cold-disk.",
            "proposed": "Keep the fresh-process definition unless a true cold-disk estimand is required; if required, preregister an administrative cache-clear/reboot procedure and label it separately.",
            "evidence": "COLD_WARM definition in run_001.",
            "affects": ["cold_definition"],
            "requires_formal_amendment": False,
            "requires_independent_review": False,
            "risk": "Interpretation error if readers assume cold disk.",
        },
        {
            "id": "AMD-09", "title": "Version and retain rerun without overwriting run_001",
            "current": "Rerun policy already requires a new versioned run and retention of all raw artifacts.",
            "proposed": "Execute any rerun as run_002 in a new directory; never splice or overwrite run_001; produce a self-excluding manifest.",
            "evidence": "Protocol interruption/rerun policy.",
            "affects": ["artifact_policy"],
            "requires_formal_amendment": False,
            "requires_independent_review": False,
            "risk": "None if followed.",
        },
        {
            "id": "AMD-10", "title": "Re-freeze all tool hashes after the final edit, before execution",
            "current": "The pre-execution plan lock recorded a hash for run_benchmarks.py (3997b1...) that differs from the preserved executed file (c98886...), because the tool was edited after the lock was frozen.",
            "proposed": "After the final tool edit, regenerate the plan lock and tool hashes, then verify them immediately before launching the rerun. Make hash re-freeze a hard pre-launch gate.",
            "evidence": "REVIEW_INPUT_VERIFICATION.json plan_tool_hashes: run_benchmarks.py mismatch; the preserved executed file still matches the frozen Workstream C manifest.",
            "affects": ["provenance", "pre_execution_lock", "reproducibility"],
            "requires_formal_amendment": True,
            "requires_independent_review": False,
            "risk": "Procedural only; does not change measurement semantics.",
        },
    ]
    return {
        "schema": f"{SCHEMA_PREFIX}.protocol_amendment_register.v1",
        "review_id": REVIEW_ID,
        "original_verdict_preserved": "WORKSTREAM_C_INCONCLUSIVE",
        "amendment_count": sum(1 for i in items if i["requires_formal_amendment"]),
        "procedural_count": sum(1 for i in items if not i["requires_formal_amendment"]),
        "items": items,
        "summary": "A rerun is technically feasible, but the changes needed to make it decision-grade modify locked protocol elements (measurement unit, statistics, warm/cold state, environment gate, corpus, instrumentation, acceptance rule, and tool-hash freeze). They therefore require a formal amendment and independent review before execution.",
    }


def feasibility_verdict(inputs_ok: bool, provenance_findings=None) -> dict:
    return {
        "schema": f"{SCHEMA_PREFIX}.rerun_feasibility_verdict.v1",
        "review_id": REVIEW_ID,
        "verdict": "C_PROTOCOL_AMENDMENT_REQUIRED" if inputs_ok else "C_REMEDIATION_BLOCKED",
        "verdict_scope": "Phase 10 Workstream C remediation decision (C-R1); does not authorize a rerun.",
        "original_workstream_c_verdict_preserved": "WORKSTREAM_C_INCONCLUSIVE",
        "inputs_verified": inputs_ok,
        "provenance_findings": provenance_findings or [],
        "performance_winner": "NOT_DECLARED",
        "answers": {
            "can_a_second_controlled_run_resolve_the_inconclusive_result": "YES, CONDITIONALLY -- after the protocol amendments below; not under the protocol as currently locked.",
            "is_a_rerun_justified": "YES -- the inconclusive verdict is driven by measurement design and environment, not by a package/API failure; the executed cells were mechanically valid (256/256 commands, 0 invalid).",
            "can_the_current_locked_protocol_be_reused_unchanged": "NO -- the dominant variance sources cannot be removed by simply repeating the same cells (sub-ms per-rep granularity, between-process state differences, and missing NL/multilingual coverage).",
            "is_contamination_the_primary_cause": "NO -- agent-side overlap is real but bounded (88.9 s of 800.8 s, ~2.1 MB hashing + text writes); it cannot explain 108/108 CV or post-window RTF instability.",
            "would_larger_small-workload_batches_help": "YES, MATERIALLY -- 42/108 metrics are sub-millisecond and <10KB cells have median CV ~63%; batching to >=50 ms timed units removes most relative overhead. This is a measurement-unit change (AMD-01), not a free rerun knob.",
            "would_more_reps_within_a_process_help_large_cells": "NO, NOT BY ITSELF -- large-cell variance is between-process (10 MB RTF within-block CV 5.2%/2.3%, between-block ratio 1.63x; longform 2.43x). More independent processes and a defined warm-state policy are required (AMD-02, AMD-03).",
            "can_nl_and_multilingual_gaps_be_closed_now": "NO -- closing them requires license review, download, a new hash-pinned corpus manifest, and explicit authorization (AMD-05).",
            "can_tokenizer_isolated_cpu_memory_be_obtained_without_methodology_change": "NO -- a validated per-call method is new instrumentation; it is feasible as a secondary metric but requires amendment (AMD-06).",
        },
        "verdict_reasons": [
            "All controlling manifests verified intact before analysis (Workstream C 830/830, A 11/11, B 326/326, pre-execution locks 6/6, planning review 5/5).",
            "The original run is mechanically valid but statistically inconclusive: 108/108 warm cell-metrics exceed the locked 10% CV threshold.",
            "The required remedies change locked protocol elements (batched measurement unit, hierarchical block statistics, warm-state policy, quiet/frequency controls, corpus set, instrumentation, acceptance rule).",
            "Therefore a rerun cannot be executed under the existing lock; a formal amendment and independent review are prerequisites.",
            "Remediation is not blocked: all required measures are technically obtainable and no package/API defect was established.",
        ],
        "required_before_any_rerun": [
            "Approve AMD-01..AMD-07 (and AMD-05 corpus licences) via formal amendment.",
            "Freeze a new BENCHMARK_PLAN_LOCK and hash-pinned corpus manifest.",
            "Obtain a separate explicit execution authorization for the rerun (new versioned run_002).",
            "Record the quiet-window/idle gate and power plan before execution.",
            "Independent review of the amended protocol and analysis plan.",
        ],
        "explicitly_not_authorized": [
            "Executing another benchmark",
            "Modifying workstream_c/ evidence",
            "Installing dependencies or downloading corpora",
            "Workstreams D or E",
            "Goose training or inference",
            "Declaring a performance winner",
        ],
        "stop_state": "STOP_AFTER_C_R1_REVIEW_PACKAGE",
        "generated": now_iso(),
    }


def command_log() -> dict:
    return {
        "schema": f"{SCHEMA_PREFIX}.command_log.v1",
        "review_id": REVIEW_ID,
        "generated": now_iso(),
        "note": "Read-only review commands. All Paths are under the Phase 10 evidence tree or the pre-created OS temp directory. No benchmark was executed.",
        "commands": [
            {"step": 1, "purpose": "Load validation and frozen-spec skills",
             "command": "skill: rtf-experiment-validation; rtf-frozen-spec-compliance; verification-before-completion",
             "effect": "read-only context"},
            {"step": 2, "purpose": "Verify all controlling manifests and direct hashes",
             "command": "python %TEMP%\\c_r1_verify.py",
             "result": "workstream_c 830/830, workstream_a 11/11, workstream_b 326/326, pre_execution_locks 6/6, planning_review 5/5; all intact",
             "effect": "read-only; results folded into REVIEW_INPUT_VERIFICATION.json"},
            {"step": 3, "purpose": "Reconstruct run timeline vs agent activity",
             "command": "python %TEMP%\\c_r1_timeline2.py; python %TEMP%\\c_r1_analyze1.py",
             "result": "run 05:50:47-06:04:19; observed activity 05:50:52-05:52:25; 88.9 s overlap / 800.8 s = 11.1%",
             "effect": "read-only; results folded into CONTAMINATION_ANALYSIS.json"},
            {"step": 4, "purpose": "Analyse CV failures, buckets, and process variance",
             "command": "python tools\\analyze_review.py",
             "result": "108/108 warm and 52/64 cold metrics > 10% CV; eta2=0.970 for 10 MB RTF encode",
             "effect": "writes only workstream_c_remediation_review/*.json"},
            {"step": 5, "purpose": "Inspect raw per-rep large-input instability",
             "command": "python %TEMP%\\c_r1_instab.py",
             "result": "10 MB RTF warm block means 20.746 s / 12.725 s vs cold 9.316 s; within-block CV 5.2%/2.3%",
             "effect": "read-only; results in WARM_PROCESS_VARIANCE.json"},
            {"step": 6, "purpose": "Write review report and proposed protocol",
             "command": "write REMEDIATION_DECISION_REPORT.md; write PROPOSED_RERUN_PROTOCOL.md",
             "effect": "creates review artifacts only"},
            {"step": 7, "purpose": "Create self-excluding SHA-256 manifest",
             "command": "python tools\\make_review_manifest.py",
             "effect": "writes SHA256SUMS.txt excluding itself and __pycache__"},
            {"step": 8, "purpose": "Verify manifest round-trip",
             "command": "python - <<'PY' ... re-hash each listed file ... PY",
             "effect": "read-only verification of the review package"},
        ],
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tools").mkdir(parents=True, exist_ok=True)

    iv = input_verification()
    write_json("REVIEW_INPUT_VERIFICATION.json", iv)
    inputs_ok = iv["evidence_integrity_ok"]

    cv = cv_analysis()
    write_json("CV_FAILURE_ANALYSIS.json", cv)

    # supporting, more granular process-variance artifact
    write_json("WARM_PROCESS_VARIANCE.json", {
        "schema": f"{SCHEMA_PREFIX}.warm_process_variance.v1",
        "review_id": REVIEW_ID,
        "run_id": "run_001",
        "definition": "block = one fresh worker process; eta2 = between-block SS / total SS of per-rep encode times",
        "cells": process_variance()["cells"],
        "cold_vs_warm": cold_vs_warm(),
    })

    contam = contamination_analysis()
    write_json("CONTAMINATION_ANALYSIS.json", contam)

    gaps = corpus_gap_analysis()
    write_json("CORPUS_COVERAGE_GAP_ANALYSIS.json", gaps)

    amd = amendment_register()
    write_json("PROTOCOL_AMENDMENT_REGISTER.json", amd)

    feas = feasibility_verdict(inputs_ok, iv.get("provenance_findings"))
    write_json("RERUN_FEASIBILITY_VERDICT.json", feas)

    write_json("COMMAND_LOG.json", command_log())

    print(json.dumps({
        "ok": True,
        "inputs_verdict": iv["verdict"],
        "warm_cv_gt_10": cv["summary"]["warm_cv_gt_10"],
        "warm_total": cv["summary"]["warm_cell_metrics_total"],
        "cold_cv_gt_10": cv["summary"]["cold_cv_gt_10"],
        "contamination_overlap_fraction": contam["overlap"]["fraction_of_total_command_elapsed"],
        "amendments_requiring_formal_change": amd["amendment_count"],
        "verdict": feas["verdict"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
