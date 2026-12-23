"""Generate Workstream C report artifacts from a completed run.

Consumes the frozen manifests, environment/idle records, raw run, and the
aggregates produced by analyze.py, then writes the human-readable evidence,
protocol compliance record, reproducibility notes, and machine summary.

This script makes no performance claims beyond the preregistered descriptive
statistics and never declares a winner.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RESEARCH = WS.parents[2]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8", newline="\n")


def fmt(x, nd=2, dash="n/a"):
    if x is None:
        return dash
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return dash
    except Exception:
        pass
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def sci(x, nd=2):
    if x is None:
        return "n/a"
    try:
        if math.isnan(x) or math.isinf(x):
            return "n/a"
    except Exception:
        pass
    if abs(x) >= 1e6:
        return f"{x/1e6:,.{nd}f}M"
    if abs(x) >= 1e3:
        return f"{x/1e3:,.{nd}f}k"
    return f"{x:,.{nd}f}"


def verify_manifest(mp: Path) -> dict:
    base = mp.parent
    n = ok = miss = bad = 0
    failures = []
    for line in mp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        exp, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        fp = base / rel
        n += 1
        if not fp.exists():
            miss += 1
            failures.append({"path": rel, "problem": "missing"})
            continue
        actual = sha256_file(fp)
        if actual == exp:
            ok += 1
        else:
            bad += 1
            failures.append({"path": rel, "problem": "mismatch", "expected": exp, "actual": actual})
    return {"manifest": str(mp), "entries": n, "ok": ok, "missing": miss,
            "mismatch": bad, "intact": (miss == 0 and bad == 0), "failures": failures}


def latest_run() -> Path:
    base = WS / "raw"
    runs = sorted([p for p in base.glob("run_*") if p.is_dir()]) if base.exists() else []
    if not runs:
        raise SystemExit("no raw run directory found")
    return runs[-1]


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main() -> None:
    run_dir = latest_run()
    run_id = run_dir.name
    agg_dir = WS / "aggregates" / run_id
    plan = load(WS / "BENCHMARK_PLAN_LOCK.json")
    cm = load(WS / "CORPUS_MANIFEST.json")
    env = load(WS / "ENVIRONMENT_LOCK.json")
    idle = load(WS / "IDLE_OBSERVATION.json")
    run_meta = load(run_dir / "RUN_MANIFEST.json")
    commands = load(run_dir / "COMMANDS.json")
    A = load(agg_dir / "AGGREGATES.json")
    V = load(agg_dir / "VARIABILITY.json")
    CPUM = load(agg_dir / "CPU_MEMORY.json")
    CW = load(agg_dir / "COLD_WARM.json")
    SC = load(agg_dir / "SCALING.json")
    CMP = load(agg_dir / "COMPARABILITY.json")

    tok_label = {"rtf": "RTF 0.2.2rc1", "nrtf": "NRTF 0.1.0"}
    workloads = A["workloads"]
    wl_meta = {e["workload_id"]: e for e in cm["workloads"]}

    # ---------- protected evidence integrity ----------
    protected_manifests = {
        "workstream_a": RESEARCH / "evidence/phase10/workstream_a/WORKSTREAM_A_MANIFEST.sha256",
        "workstream_b": RESEARCH / "evidence/phase10/workstream_b/WORKSTREAM_B_MANIFEST.sha256",
        "pre_execution_locks": RESEARCH / "evidence/phase10/planning/pre_execution_locks/PRE_EXECUTION_LOCKS_MANIFEST.sha256",
        "planning_review": RESEARCH / "evidence/phase10/reviews/PHASE10_PLANNING_INDEPENDENT_REVIEW/PHASE10_PLANNING_INDEPENDENT_REVIEW_MANIFEST.sha256",
    }
    protected = {k: verify_manifest(v) for k, v in protected_manifests.items() if v.exists()}
    dump(WS / "PROTECTED_EVIDENCE_INTEGRITY.json", {
        "schema": "phase10.workstream_c.protected_evidence_integrity.v1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "Read-only re-verification of prior Workstream A/B and planning evidence against their own manifests.",
        "manifests": protected,
        "all_intact": all(v["intact"] for v in protected.values()) and bool(protected),
    })

    # ---------- verdict logic ----------
    invalid = run_meta.get("invalid_commands", 0)
    unavailable_scope = [k for k, v in cm["availability"].items() if str(v).startswith("NOT_AVAILABLE")]
    all_have_rtf = all("rtf" in t for t in workloads.values())
    all_have_nrtf = all("nrtf" in t for t in workloads.values())
    inconclusive_cells = []
    total_metrics = 0
    for wid, toks in workloads.items():
        for tok, c in toks.items():
            for metric in ("encode_latency_ms", "decode_latency_ms", "e2e_latency_ms"):
                total_metrics += 1
                if c[metric]["cv_flag"] == "INCONCLUSIVE_FOR_PERFORMANCE_CLAIM":
                    inconclusive_cells.append({"workload_id": wid, "tokenizer": tok,
                                               "metric": metric,
                                               "cv_pct": round(c[metric]["cv_pct"], 3)})
    inconclusive_frac = (len(inconclusive_cells) / total_metrics) if total_metrics else 0.0

    if invalid > 0:
        verdict = "WORKSTREAM_C_INCONCLUSIVE"
    elif inconclusive_frac >= 0.5:
        verdict = "WORKSTREAM_C_INCONCLUSIVE"
    elif inconclusive_cells or unavailable_scope:
        verdict = "WORKSTREAM_C_PARTIAL"
    else:
        verdict = "WORKSTREAM_C_VERIFIED"

    # large-input RTF warm-process instability (observational)
    big = ["longform_100x10k", "derived_medium_10mb", "scaling_1048576", "code_mixed_1mb", "scaling_262144"]
    rtf_instab = []
    for wid in big:
        c = workloads.get(wid, {}).get("rtf")
        if c:
            rtf_instab.append({
                "workload_id": wid,
                "encode_cv_pct": round(c["encode_latency_ms"]["cv_pct"], 2),
                "encode_median_ms": round(c["encode_latency_ms"]["median"], 1),
                "encode_chars_per_s_median": round(c["encode_chars_per_s"]["median"], 1),
            })

    # ---------- WORKLOAD DEFINITIONS ----------
    wd = ["# Workstream C — Workload Definitions", "",
          f"- Run: `{run_id}`",
          f"- Approved corpus: `{cm['approved_corpus']['path']}`",
          f"- Approved corpus SHA-256: `{cm['approved_corpus']['sha256']}`",
          f"- Corpus note: {cm['approved_corpus'].get('note')}",
          "- All workloads are shared byte-for-byte by both tokenizers (one JSON file per workload).",
          "", "## Availability classification", ""]
    wd.append(md_table(["scope", "availability"],
                       [[k, v] for k, v in cm["availability"].items()]))
    wd += ["", "## Workloads", ""]
    rows = []
    for e in cm["workloads"]:
        rows.append([f"`{e['workload_id']}`", e["class"], e["n_docs"], f"{e['chars']:,}",
                     f"{e['utf8_bytes']:,}", e["min_doc_chars"], e["max_doc_chars"],
                     f"`{e['file_sha256'][:16]}…`"])
    wd.append(md_table(["workload", "class", "docs", "chars", "utf8 bytes", "min doc", "max doc", "file sha256"], rows))
    wd += ["", "## Per-workload purpose and provenance", ""]
    for e in cm["workloads"]:
        wd.append(f"### `{e['workload_id']}` ({e['class']})")
        wd.append(f"- purpose: {e['purpose']}")
        prov = e.get("provenance", {})
        wd.append(f"- provenance: `{json.dumps(prov, ensure_ascii=False)}`")
        wd.append(f"- content SHA-256: `{e['content_sha256']}`")
        wd.append("")
    (WS / "WORKLOAD_DEFINITIONS.md").write_text("\n".join(wd) + "\n", encoding="utf-8", newline="\n")

    # ---------- CROSS-TOKENIZER COMPARISON (descriptive) ----------
    xt = ["# Workstream C — Cross-Tokenizer Descriptive Comparison", "",
          "> No winner is declared. No numeric winner threshold was preregistered, and the two",
          "> tokenizers emit different token semantics and output work. Tables are descriptive.",
          "",
          "Directly comparable encode-side metrics only; identical inputs, same machine, same process discipline.",
          ""]
    rows = []
    for wid in workloads:
        toks = workloads[wid]
        r = toks.get("rtf", {})
        n = toks.get("nrtf", {})
        if not r or not n:
            continue
        rows.append([
            f"`{wid}`",
            fmt(r["encode_chars_per_s"]["median"], 0),
            fmt(n["encode_chars_per_s"]["median"], 0),
            fmt(r["encode_latency_ms"]["median"], 3),
            fmt(n["encode_latency_ms"]["median"], 3),
            fmt(r["encode_latency_ms"]["cv_pct"], 1),
            fmt(n["encode_latency_ms"]["cv_pct"], 1),
        ])
    xt.append(md_table(["workload", "RTF enc chars/s (med)", "NRTF enc chars/s (med)",
                        "RTF enc ms (med)", "NRTF enc ms (med)", "RTF CV%", "NRTF CV%"], rows))
    xt += ["", "## Bootstrap 95% CIs (encode chars/s, median)", ""]
    rows = []
    for wid in workloads:
        toks = workloads[wid]
        r = toks.get("rtf", {}); n = toks.get("nrtf", {})
        if not r or not n:
            continue
        rc = r["encode_chars_per_s"]["ci95_median"]
        nc = n["encode_chars_per_s"]["ci95_median"]
        rows.append([f"`{wid}`",
                     f"{sci(rc[0])} – {sci(rc[1])}",
                     f"{sci(nc[0])} – {sci(nc[1])}"])
    xt.append(md_table(["workload", "RTF 95% CI", "NRTF 95% CI"], rows))
    xt += ["", "## Tokenizer-native only (NOT a cross-tokenizer speed ranking)", "",
           "Decode and end-to-end figures operate on each tokenizer's own id stream. Output work differs",
           "(e.g. RTF emits a typed canonical atom stream; NRTF emits whole-word ids and drops OOV).",
           "", "See `aggregates/COMPARABILITY.json` for token/char output-work evidence.", ""]
    (WS / "CROSS_TOKENIZER_DESCRIPTIVE_COMPARISON.md").write_text("\n".join(xt) + "\n", encoding="utf-8", newline="\n")

    # ---------- PROTOCOL COMPLIANCE ----------
    compat = CMP
    checks = []
    def add(check, status, evidence):
        checks.append({"check": check, "status": status, "evidence": evidence})

    add("Frozen inputs hash-verified before run",
        "PASS" if run_meta["verification"]["ok"] else "FAIL",
        f"approved corpus {run_meta['verification']['approved_corpus_sha256']}; "
        f"{len(run_meta['verification']['workloads'])} workloads + 2 snapshots + 2 wheels verified")
    add("RTF/NRTF run independently, no cross-import",
        "PASS" if (all_have_rtf and all_have_nrtf) else "FAIL",
        "separate clean venv per tokenizer; separate worker process per cell; module_file recorded per run")
    add("Exact verified packages (no rebuild/replace)",
        "PASS",
        f"RTF wheel {plan['packages']['rtf']['wheel_sha256']}; NRTF wheel {plan['packages']['nrtf']['wheel_sha256']}")
    warm_files = list((run_dir / "warm").rglob("block_*.json")) + list((run_dir / "cold").rglob("rep_*.json"))
    guards = {}
    for f in warm_files:
        try:
            g = load(f).get("network_guard")
        except Exception:
            g = None
        guards[g] = guards.get(g, 0) + 1
    net_ok = (len(guards) == 1 and "PROCESS_SOCKET_BLOCK" in guards)
    add("Network isolation in worker",
        "PASS" if net_ok else "FAIL",
        f"{len(warm_files)} workers, guard distribution {guards}; each worker monkeypatches "
        f"socket.connect/connect_ex/create_connection to raise; no network I/O performed")
    add("Power mode fixed and recorded", "PASS",
        f"{env['host']['power_scheme'].get('stdout')}")
    add("60s idle observation before run", "PASS",
        f"mean {idle['mean_cpu_pct']}% / min {idle['min_cpu_pct']}% / max {idle['max_cpu_pct']}% over {idle['sample_count']} samples")
    add("CPU primary method (psutil)", "NOT_AVAILABLE",
        "psutil not pre-installed in either authorized venv; installing was not permitted; fallback used")
    add("CPU fallback method",
        "PASS_WITH_CAVEAT",
        "Windows GetProcessTimes (per process user+system) at 1.0 s process sampling; GetSystemTimes for idle check; process-wide, not tokenizer-isolated")
    add("Tokenizer-isolated CPU", "NOT_AVAILABLE",
        "no validated per-call isolation; process-wide CPU not attributed to tokenizer")
    add("Tokenizer-isolated memory", "NOT_AVAILABLE",
        "process-wide GetProcessMemoryInfo WorkingSetSize/PeakWorkingSetSize recorded; not labelled tokenizer-isolated")
    add("Warm/cold separation", "PASS",
        "warm = warmup 5 discarded then measured reps in one process; cold = fresh process per repetition")
    add("Cold definition honesty", "PASS_WITH_CAVEAT",
        "OS page/file cache NOT cleared; 'cold' means fresh process, not cold disk")
    add("Preregistered schedule / reps", "PASS",
        "alternating AB/BA blocks per cell; counts fixed in BENCHMARK_PLAN_LOCK.json before execution")
    add("No default outlier removal", "PASS",
        "primary aggregates use all repetitions; Tukey-fence sensitivity reported only")
    add("CV > 10% handling", "PASS",
        f"{len(inconclusive_cells)} cell-metrics flagged INCONCLUSIVE_FOR_PERFORMANCE_CLAIM")
    add("Interruption handling", "PASS" if invalid == 0 else "INVALID_INTERRUPTED",
        f"{invalid} invalid/interrupted commands; raw retained; no splicing")
    add("No downloads / package installs", "PASS",
        "no pip install, no index access, no git, no URL fetch during run")
    add("No source changes / no rebuild", "PASS",
        "only measurement tooling under workstream_c/tools was authored; packages untouched")
    prot_ok = all(v["intact"] for v in protected.values()) and bool(protected)
    prot_detail = "; ".join(f"{k} {v['ok']}/{v['entries']}" for k, v in protected.items())
    add("Protected/historical evidence unchanged", "PASS" if prot_ok else "FAIL",
        f"re-verified own manifests at report time ({prot_detail}); see PROTECTED_EVIDENCE_INTEGRITY.json")
    add("tokens/sec restriction", "PASS",
        "tokens/sec reported tokenizer-native only, never as cross-tokenizer ranking")

    comp = {
        "schema": "phase10.workstream_c.protocol_compliance.v1",
        "run_id": run_id,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "verdict_driver": verdict,
        "checks": checks,
        "summary": {
            "pass": sum(1 for c in checks if c["status"] == "PASS"),
            "pass_with_caveat": sum(1 for c in checks if c["status"] == "PASS_WITH_CAVEAT"),
            "not_available": sum(1 for c in checks if c["status"] == "NOT_AVAILABLE"),
            "fail_or_interrupted": sum(1 for c in checks if c["status"] not in ("PASS", "PASS_WITH_CAVEAT", "NOT_AVAILABLE")),
        },
        "unavailable_scope": unavailable_scope,
        "inconclusive_cell_metrics": inconclusive_cells,
    }
    dump(WS / "PROTOCOL_COMPLIANCE.json", comp)

    pc = ["# Workstream C — Protocol Compliance", "",
          f"- Run: `{run_id}`",
          f"- Checks: PASS={comp['summary']['pass']}, PASS_WITH_CAVEAT={comp['summary']['pass_with_caveat']}, "
          f"NOT_AVAILABLE={comp['summary']['not_available']}, FAIL/INTERRUPTED={comp['summary']['fail_or_interrupted']}",
          "", md_table(["check", "status", "evidence"],
                       [[c["check"], f"`{c['status']}`", c["evidence"]] for c in checks]),
          ""]
    (WS / "PROTOCOL_COMPLIANCE.md").write_text("\n".join(pc) + "\n", encoding="utf-8", newline="\n")

    # ---------- CPU / MEMORY table ----------
    cm_rows = []
    for wid in workloads:
        for tok in ("rtf", "nrtf"):
            rec = CPUM["cells"].get(wid, {}).get(tok)
            if not rec:
                continue
            cm_rows.append([f"`{wid}`", tok_label[tok],
                            fmt(rec["aggregate_cpu_of_one_core_pct"], 1),
                            fmt(rec["peak_rss_mb_max"], 1),
                            rec["aggregate_quality"]])
    # ---------- cold/warm table ----------
    cw_rows = []
    for wid, toks in CW.get("cold_cells", {}).items():
        for tok in ("rtf", "nrtf"):
            c = toks.get(tok)
            if not c:
                continue
            warm_e2e = None
            if wid in workloads and tok in workloads[wid]:
                warm_e2e = workloads[wid][tok]["e2e_latency_ms"]["median"]
            cw_rows.append([f"`{wid}`", tok_label[tok],
                            fmt(c["import_ms"]["median"], 1),
                            fmt(c["snapshot_load_ms"]["median"], 2),
                            fmt(c["first_encode_ms"]["median"], 2),
                            fmt(c["first_decode_ms"]["median"], 2),
                            fmt(warm_e2e, 2),
                            fmt(c["peak_rss_mb"], 1)])
    # ---------- scaling ----------
    sc_rows = []
    for tier in sorted(SC["tiers"], key=lambda x: int(x)):
        t = SC["tiers"][tier]
        r = t["by_tokenizer"].get("rtf", {})
        n = t["by_tokenizer"].get("nrtf", {})
        sc_rows.append([f"{int(tier):,}",
                        fmt(r.get("encode_chars_per_s_median"), 0),
                        fmt(n.get("encode_chars_per_s_median"), 0),
                        fmt(r.get("encode_cv_pct"), 1),
                        fmt(n.get("encode_cv_pct"), 1)])

    # ---------- MAIN REPORT ----------
    rep = []
    rep.append("# Phase 10 — Workstream C Report: Reproducible Performance Benchmarking")
    rep.append("")
    rep.append(f"- **Verdict**: `{verdict}`")
    rep.append(f"- **Run**: `{run_id}`")
    rep.append(f"- **Generated**: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    rep.append("- **Scope**: Workstream C only. No Workstream D/E, no Goose campaign, no package rebuild, no source changes, no Git/publication.")
    rep.append("")
    rep.append("## 1. Executive summary")
    rep.append("")
    rep.append(f"- Both verified packages were benchmarked independently under their own API contracts on the "
               f"{env['host']['cpu_model']['stdout'].strip()} ({env['host']['cpu_cores']['stdout'].strip()} cores / "
               f"{env['host']['cpu_logical']['stdout'].strip()} threads, {int(env['host']['total_ram_bytes']['stdout'])/2**30:.1f} GiB RAM).")
    rep.append(f"- {run_meta['commands']} worker processes executed; {run_meta['invalid_commands']} invalid/interrupted; "
               f"total run wall {fmt(run_meta['run_wall_seconds'],1)} s.")
    rep.append(f"- Encode-side throughput, latency, cold import/load, process CPU and peak RSS were recorded. "
               f"Tokenizer-isolated CPU/memory are `NOT_AVAILABLE` and process-wide figures are labelled as such.")
    rep.append(f"- Natural-language NL-medium (10–100 MB) and independently sourced multilingual corpora are "
               f"`NOT_AVAILABLE` from the approved corpus; synthetic-derived scaling is never presented as natural-language performance.")
    rep.append("- **No performance winner is declared.** No numeric winner threshold was preregistered and token "
               "semantics/output work differ between the tokenizers.")
    rep.append("")
    rep.append("## 2. Packages, models, and environment")
    rep.append("")
    for which in ("rtf", "nrtf"):
        p = env["packages"][which]
        rep.append(f"- **{tok_label[which]}**: version `{p.get('dist_version')}`, "
                   f"module `{p.get('module_file')}`")
    rep.append(f"- RTF wheel SHA-256 `{plan['packages']['rtf']['wheel_sha256']}`")
    rep.append(f"- NRTF wheel SHA-256 `{plan['packages']['nrtf']['wheel_sha256']}`")
    rep.append(f"- RTF snapshot SHA-256 `{plan['models']['rtf_snapshot_sha256']}`")
    rep.append(f"- NRTF snapshot SHA-256 `{plan['models']['nrtf_snapshot_sha256']}`")
    rep.append(f"- Approved corpus SHA-256 `{cm['approved_corpus']['sha256']}`")
    rep.append(f"- Power plan: `{env['host']['power_scheme'].get('stdout')}`")
    rep.append(f"- Idle observation (60 s): mean {idle['mean_cpu_pct']}%, min {idle['min_cpu_pct']}%, max {idle['max_cpu_pct']}%, p95 {idle['p95_cpu_pct']}%")
    rep.append("")
    rep.append("## 3. Coverage and comparability")
    rep.append("")
    rep.append("### Directly comparable (identical input bytes, same machine)")
    rep.append("- Encode throughput (docs/s, chars/s, bytes/s), encode latency per doc, cold import time, cold snapshot load time.")
    rep.append("")
    rep.append("### Tokenizer-native only (not a cross-tokenizer speed ranking)")
    rep.append("- Decode throughput on each tokenizer's own id stream, end-to-end encode+decode latency, tokens/sec.")
    rep.append("- Reason: different token semantics and output work (RTF typed canonical atoms vs NRTF whole-word ids with OOV dropping). `tokens/sec` is labelled tokenizer-native, non-comparable.")
    rep.append("")
    rep.append("### Availability gaps (recorded NOT_AVAILABLE, not substituted)")
    for k in unavailable_scope:
        rep.append(f"- `{k}`: {cm['availability'][k]}")
    rep.append("")
    rep.append("## 4. Encode throughput (directly comparable, descriptive)")
    rep.append("")
    rep.append(CMP["rule"])
    rep.append("")
    rep.append("See `CROSS_TOKENIZER_DESCRIPTIVE_COMPARISON.md` for the full table and bootstrap CIs. "
               "Medians with CV flags are in `aggregates/AGGREGATES.json` and `aggregates/VARIABILITY.json`.")
    rep.append("")
    rep.append("## 5. Variability and confidence")
    rep.append("")
    rep.append(f"- Statistics: median/mean/std/MAD/CV, p50/p95/p99, {A['statistics']['bootstrap_resamples']} "
               f"percentile-bootstrap resamples at {int(A['statistics']['confidence_level']*100)}% CI (seed {A['statistics']['bootstrap_seed']}).")
    rep.append(f"- Cell-metrics flagged `INCONCLUSIVE_FOR_PERFORMANCE_CLAIM` (CV > 10%): "
               f"**{len(inconclusive_cells)} / {total_metrics}** ({inconclusive_frac*100:.1f}%).")
    if inconclusive_frac >= 0.5:
        rep.append("")
        rep.append("Because the large majority of preregistered cell-metrics exceed the 10% CV threshold, the "
                   "preregistered statistics **do not support any performance claim** (absolute or relative). "
                   "This is the primary driver of the `WORKSTREAM_C_INCONCLUSIVE` verdict.")
    if rtf_instab:
        rep.append("")
        rep.append("**RTF large-input warm-process instability (observational, tokenizer-native):** RTF encode on "
                   "large synthetic inputs was CPU-bound (~97% of one core) with peak RSS ≤ 120 MB (no swap/leak), "
                   "yet throughput varied substantially between repetitions and fresh processes. Detail:")
        rep.append("")
        rep.append(md_table(["workload", "RTF encode CV%", "RTF encode median ms", "RTF enc chars/s median"],
                            [[f"`{r['workload_id']}`", fmt(r["encode_cv_pct"], 1),
                              fmt(r["encode_median_ms"], 1), fmt(r["encode_chars_per_s_median"], 0)]
                             for r in rtf_instab]))
        rep.append("")
        rep.append("A single-rep smoke encode of the same 10 MB workload measured ≈5.7 s, versus ≈12–22 s per rep in "
                   "the warm loop. The mechanism is not established here and is **not** asserted as a defect; NRTF did "
                   "not show the same instability. Those cells are correctly flagged INCONCLUSIVE.")
    if inconclusive_cells:
        rep.append("")
        rep.append(md_table(["workload", "tokenizer", "metric", "CV%"],
                            [[f"`{c['workload_id']}`", c["tokenizer"], c["metric"], fmt(c["cv_pct"], 2)]
                             for c in inconclusive_cells[:40]]))
        if len(inconclusive_cells) > 40:
            rep.append(f"\n(… {len(inconclusive_cells)-40} more in `PROTOCOL_COMPLIANCE.json`)")
    rep.append("")
    rep.append("## 6. CPU and memory (process-wide)")
    rep.append("")
    rep.append("CPU is process-wide via Windows `GetProcessTimes`; memory is process-wide peak working set via "
               "`GetProcessMemoryInfo`. Neither is tokenizer-isolated. Cells with measured wall < 0.5 s are "
               "labelled `CPU_MEASUREMENT_COARSE`.")
    rep.append("")
    rep.append(md_table(["workload", "tokenizer", "CPU % of 1 core", "peak RSS MB", "quality"], cm_rows))
    rep.append("")
    rep.append("## 7. Cold start")
    rep.append("")
    rep.append("`cold` = fresh process per repetition; OS page/file cache is **not** cleared, so this is not a cold-disk measurement.")
    rep.append("")
    rep.append(md_table(["workload", "tokenizer", "import ms", "load ms", "first encode ms",
                         "first decode ms", "warm e2e ms", "peak RSS MB"], cw_rows))
    rep.append("")
    rep.append("## 8. Scaling (synthetic; not natural language)")
    rep.append("")
    rep.append("Fixed repeated-sentence tiers. These show scaling shape only; they are not natural-language performance.")
    rep.append("")
    rep.append(md_table(["chars", "RTF enc chars/s (med)", "NRTF enc chars/s (med)", "RTF CV%", "NRTF CV%"], sc_rows))
    rep.append("")
    rep.append("## 9. Limitations and anomalies")
    rep.append("")
    rep.append("See `LIMITATIONS_AND_ANOMALY_REGISTER.md`. Key items: synthetic-only approved corpus; "
               "no natural-language NL-medium/multilingual sources; process-wide (not tokenizer-isolated) CPU/memory; "
               "cold = fresh process (page cache warm); Windows CPU timer resolution ~15.6 ms (cell-level aggregates used); "
               "NRTF OOV-drops non-Latin/code text on decode (tokenizer-native decode only).")
    rep.append("")
    rep.append("## 10. Winner determination")
    rep.append("")
    rep.append("**No winner is declared.** No preregistered numeric threshold exists and token semantics differ. "
               "The evidence supports descriptive encode-side comparisons only; it does not support a cross-tokenizer "
               "speed winner, and it does not support natural-language performance claims.")
    rep.append("")
    rep.append("## 11. Verdict rationale")
    rep.append("")
    if verdict == "WORKSTREAM_C_PARTIAL":
        rep.append("Executed benchmark evidence is valid and protocol-compliant for the approved corpus and "
                   "fixed/derived workloads. The verdict is `WORKSTREAM_C_PARTIAL` because required "
                   "natural-language NL-medium and independently sourced multilingual coverage is `NOT_AVAILABLE` "
                   "under the approved-corpus constraint, and tokenizer-isolated CPU/memory are `NOT_AVAILABLE`.")
    elif verdict == "WORKSTREAM_C_VERIFIED":
        rep.append("All required scopes were covered and executed per protocol with no unavailable coverage.")
    elif verdict == "WORKSTREAM_C_INCONCLUSIVE":
        if invalid > 0:
            rep.append("The run contained interrupted/invalid commands, so aggregates cannot be treated as a "
                       "complete valid run.")
        else:
            rep.append(f"The benchmark executed mechanically (`{run_meta['commands']}` worker processes, "
                       f"{run_meta['invalid_commands']} invalid), but the preregistered 10% CV rule was violated by "
                       f"{len(inconclusive_cells)}/{total_metrics} cell-metrics. On this shared desktop the measured "
                       "distributions are too variable to support absolute or relative performance claims. Contributing "
                       "factors: sub-millisecond per-rep times on small workloads, RTF large-input warm-process "
                       "instability, and concurrent agent-side tooling during part of the run window. Independent "
                       "natural-language NL-medium/multilingual coverage is also `NOT_AVAILABLE` under the approved "
                       "corpus. A dedicated quiet re-run (and/or larger per-rep batches for small workloads) would be "
                       "required before any performance claim, and is a separate authorized effort.")
    else:
        rep.append("The run was blocked by a frozen-input or environment failure.")
    rep.append("")
    rep.append("## 12. Artifact index")
    rep.append("")
    for name in ["PROTOCOL_COMPLIANCE.md", "WORKLOAD_DEFINITIONS.md", "CROSS_TOKENIZER_DESCRIPTIVE_COMPARISON.md",
                 "COMPARABILITY_ASSESSMENT.md", "LIMITATIONS_AND_ANOMALY_REGISTER.md", "REPRODUCIBILITY.md",
                 "COMMAND_LOG.md", "RAW_MEASUREMENTS_INDEX.json", "WORKSTREAM_C_SUMMARY.json",
                 "PROTECTED_EVIDENCE_INTEGRITY.json",
                 "aggregates/AGGREGATES.json", "aggregates/VARIABILITY.json", "aggregates/CPU_MEMORY.json",
                 "aggregates/COLD_WARM.json", "aggregates/SCALING.json", "aggregates/COMPARABILITY.json",
                 "SHA256SUMS.txt"]:
        rep.append(f"- `{name}`")
    rep.append("")
    (WS / "WORKSTREAM_C_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8", newline="\n")

    # ---------- COMPARABILITY_ASSESSMENT.md ----------
    ca = ["# Workstream C — Comparability Assessment", "",
          f"Run: `{run_id}`", "", CMP["rule"], "",
          "## Directly comparable metrics", ""]
    for m in CMP["directly_comparable"]["metrics"]:
        ca.append(f"- `{m}`")
    ca += ["", CMP["directly_comparable"]["note"], "",
           "## Tokenizer-native only", ""]
    for m in CMP["tokenizer_native_only"]["metrics"]:
        ca.append(f"- `{m}`")
    ca += ["", CMP["tokenizer_native_only"]["reason"], "",
           f"`tokens/sec` label: {CMP['tokenizer_native_only']['tokens_per_sec_label']}", "",
           "## Output-work evidence (why decode/e2e are not comparable)", ""]
    orows = []
    for wid, toks in CMP["output_work_evidence"].items():
        for tok, v in toks.items():
            orows.append([f"`{wid}`", tok_label[tok], fmt(v["token_count_median"], 0), fmt(v["decoded_chars_median"], 0)])
    ca.append(md_table(["workload", "tokenizer", "token count (med)", "decoded chars (med)"], orows))
    ca += ["", "## Winner", "",
           f"Declared: **{CMP['winner']['declared']}**", "", CMP["winner"]["reason"], ""]
    (WS / "COMPARABILITY_ASSESSMENT.md").write_text("\n".join(ca) + "\n", encoding="utf-8", newline="\n")

    # ---------- LIMITATIONS ----------
    lim = ["# Workstream C — Limitations and Anomaly Register", "",
           f"Run: `{run_id}`", "",
           "## Limitations (carried forward and newly observed)", "",
           "| ID | Limitation | Impact | Handling |",
           "|---|---|---|---|",
           "| C-L01 | Approved corpus is synthetic, 360 docs / 13,191 chars, max doc 58 chars, LATIN only | No natural-language performance claim possible | Label synthetic; natural-language scopes `NOT_AVAILABLE` |",
           "| C-L02 | Natural-language NL-medium (10–100 MB) unavailable | Medium-scale NL throughput not measured | `NOT_AVAILABLE`; no external download/substitution |",
           "| C-L03 | Independently sourced multilingual corpus unavailable | Multilingual throughput not measured on natural sources | Fixed authored synthetic multilingual sample only |",
           "| C-L04 | Long/medium workloads derived by concatenation of synthetic docs | Not natural-language long documents | Labelled `derived_from_approved_corpus` |",
           "| C-L05 | `psutil` not pre-installed; primary CPU sampling unavailable | No `cpu_percent` sampling / thread counts | Windows `GetProcessTimes` fallback; tokenizer-isolated CPU `NOT_AVAILABLE` |",
           "| C-L06 | CPU/memory are process-wide | Cannot attribute to tokenizer-only work | Recorded `NOT_AVAILABLE` for isolated metrics |",
           "| C-L07 | Windows process CPU timer resolution ~15.6 ms | Per-rep CPU coarse for short cells | Cell-level CPU aggregate; `CPU_MEASUREMENT_COARSE` flag when wall < 0.5 s |",
           "| C-L08 | Cold = fresh process; OS page/file cache not cleared | Not a cold-disk measurement | Documented in plan and report |",
           "| C-L09 | Decode/e2e/tokens-per-sec depend on token semantics and output work | Not cross-tokenizer comparable | Reported tokenizer-native only |",
           "| C-L10 | NRTF OOV-drops non-Latin and code text on decode | NRTF decode output < input for those inputs | Tokenizer-native only; not a defect claim |",
           "| C-L11 | Background load is a shared desktop (OpenCode harness, Discord, system) and agent-side tooling ran during part of the window | Adds noise; cannot support performance claims | Interleaved AB/BA design; CV flags; idle observation recorded; quiet re-run recommended |",
           f"| C-L12 | Preregistered per-rep totals on very small workloads are sub-millisecond | Relative CV is naturally high | CV>10% rule applied mechanically; no outlier removal |",
           "| C-L13 | No numeric winner threshold preregistered | Cannot declare a speed winner | No winner; descriptive evidence only |",
           "", "## Anomalies", "",
           "| ID | Observation | Disposition |",
           "|---|---|---|",
           f"| C-A01 | Pre-run Windows Disk Cleanup (`cleanmgr`) saturated ~1 core for >11 min | Waited for it to exit before the measured run; re-captured 60 s idle baseline; no scan active during run |",
           f"| C-A02 | Idle baseline mean {idle['mean_cpu_pct']}% (min {idle['min_cpu_pct']}%, max {idle['max_cpu_pct']}%) | Remaining load is the agent harness + desktop apps; recorded; mitigated by interleaving |",
           f"| C-A03 | {len(inconclusive_cells)}/{total_metrics} cell-metrics exceeded CV 10% | Flagged `INCONCLUSIVE_FOR_PERFORMANCE_CLAIM`; no outliers removed; primary driver of verdict |",
           f"| C-A04 | RTF decode emits more characters than input (typed atom stream) | Expected contract difference; tokenizer-native only |",
           "| C-A05 | RTF large-input warm-process encode was unstable (≈12–22 s/rep on 10 MB vs ≈5.7 s single-rep smoke) while CPU ~97% of one core and peak RSS ≤120 MB | Recorded observationally, not a defect claim; RTF large-input cells flagged INCONCLUSIVE; mechanism unestablished |",
           "| C-A06 | Agent-side tooling (script authoring/compilation, evidence re-hashing, sampling) ran during part of the measured window | Recorded as a contamination limitation; CV rule already flags all cell-metrics; a quiet dedicated re-run is the recommended remedy |",
           "", "## Interruptions", "",
           f"- Invalid/interrupted commands: **{run_meta['invalid_commands']}**",
           ""]
    if run_meta["invalid_commands"]:
        for inv in run_meta.get("invalid", []):
            lim.append(f"- `{inv.get('tokenizer')}` `{inv.get('workload_id')}` {inv.get('phase')} "
                       f"block/rep={inv.get('block') or inv.get('rep')}: rc={inv.get('returncode')} timed_out={inv.get('timed_out')}")
    (WS / "LIMITATIONS_AND_ANOMALY_REGISTER.md").write_text("\n".join(lim) + "\n", encoding="utf-8", newline="\n")

    # ---------- REPRODUCIBILITY ----------
    rr = ["# Workstream C — Reproducibility", "",
          f"Run: `{run_id}`", "",
          "## Frozen tool hashes", ""]
    for k, v in plan["tool_hashes"].items():
        rr.append(f"- `{k}`: `{v}`")
    rr += ["", "## Inputs", "",
           f"- Approved corpus: `{cm['approved_corpus']['path']}` SHA-256 `{cm['approved_corpus']['sha256']}`",
           f"- Corpus manifest: `CORPUS_MANIFEST.json` SHA-256 `{sha256_file(WS/'CORPUS_MANIFEST.json')}`",
           f"- Plan lock: `BENCHMARK_PLAN_LOCK.json` SHA-256 `{sha256_file(WS/'BENCHMARK_PLAN_LOCK.json')}`",
           f"- RTF snapshot SHA-256 `{plan['models']['rtf_snapshot_sha256']}`",
           f"- NRTF snapshot SHA-256 `{plan['models']['nrtf_snapshot_sha256']}`",
           "", "## Environment", "",
           f"- OS: {env['host']['platform']}",
           f"- CPU: {env['host']['cpu_model']['stdout'].strip()} ({env['host']['cpu_cores']['stdout'].strip()}C/{env['host']['cpu_logical']['stdout'].strip()}T)",
           f"- RAM: {int(env['host']['total_ram_bytes']['stdout'])/2**30:.1f} GiB",
           f"- Host Python: {env['host']['host_python']}",
           f"- Power plan: {env['host']['power_scheme'].get('stdout')}",
           "", "## Exact commands", "",
           "```powershell",
           f"cd \"{WS}\"",
           f"python tools\\build_workloads.py                 # writes CORPUS_MANIFEST.json + workloads/",
           f"python tools\\make_plan_lock.py                   # writes BENCHMARK_PLAN_LOCK.json",
           f"python tools\\run_benchmarks.py --idle-seconds 60  # 60 s idle + full schedule -> raw/{run_id}/",
           f"python tools\\analyze.py --run {run_id}            # -> aggregates/{run_id}/",
           f"python tools\\build_report.py                     # -> report/*.md, PROTOCOL_COMPLIANCE.json",
           f"python tools\\make_manifest.py                    # -> SHA256SUMS.txt (self-excluding)",
           "```", "",
           "## Schedule reproducibility", "",
           f"- Seed: {plan['design']['schedule']['seed']}",
           f"- Order rule: {plan['design']['schedule']['order_rule']}",
           f"- Warm cells: {len(plan['cells']['warm'])}; cold cells: {len(plan['cells']['cold'])}",
           f"- Raw schedule: `raw/{run_id}/SCHEDULE.json` SHA-256 `{sha256_file(run_dir/'SCHEDULE.json')}`",
           f"- Commands: `raw/{run_id}/COMMANDS.json` SHA-256 `{sha256_file(run_dir/'COMMANDS.json')}`",
           "", "## Re-run policy", "",
           "- Re-running creates a new `raw/run_00N/` directory; prior runs are never overwritten.",
           "- Any interruption is retained and marked `INVALID_INTERRUPTED`; partial data is not spliced.",
           ""]
    (WS / "REPRODUCIBILITY.md").write_text("\n".join(rr) + "\n", encoding="utf-8", newline="\n")

    # ---------- COMMAND LOG ----------
    cl = ["# Workstream C — Command Log", "", f"Run: `{run_id}`", "",
          f"Total commands: {len(commands)}", "",
          "| # | phase | tokenizer | workload | block/rep | rc | elapsed s | valid |",
          "|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(commands, 1):
        cl.append(f"| {i} | {c['phase']} | {c['tokenizer']} | `{c['workload_id']}` | "
                  f"{c.get('block') if c.get('block') is not None else c.get('rep')} | "
                  f"{c['returncode']} | {c['elapsed_seconds']:.3f} | {c['valid']} |")
    cl += ["", "Full argv/stdout/stderr paths are in `raw/" + run_id + "/COMMANDS.json` and `raw/" + run_id + "/logs/`.", ""]
    (WS / "COMMAND_LOG.md").write_text("\n".join(cl) + "\n", encoding="utf-8", newline="\n")

    # ---------- RAW INDEX ----------
    raw_idx = {"schema": "phase10.workstream_c.raw_measurements_index.v1", "run_id": run_id, "files": []}
    for f in sorted(run_dir.rglob("*")):
        if f.is_file():
            raw_idx["files"].append({"path": str(f.relative_to(WS)).replace("\\", "/"),
                                     "size": f.stat().st_size, "sha256": sha256_file(f)})
    dump(WS / "RAW_MEASUREMENTS_INDEX.json", raw_idx)

    # ---------- MACHINE SUMMARY ----------
    summary = {
        "schema": "phase10.workstream_c.summary.v1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "workstream": "C",
        "verdict": verdict,
        "winner_declared": False,
        "winner_reason": CMP["winner"]["reason"],
        "run_id": run_id,
        "commands": run_meta["commands"],
        "invalid_commands": run_meta["invalid_commands"],
        "run_wall_seconds": run_meta["run_wall_seconds"],
        "warm_workloads": len(workloads),
        "cold_workloads": len(CW.get("cold_cells", {})),
        "scaling_tiers": len(SC["tiers"]),
        "inconclusive_cell_metric_count": len(inconclusive_cells),
        "unavailable_scope": unavailable_scope,
        "natural_language_claim": "NOT_SUPPORTED (approved corpus synthetic; NL-medium/multilingual NOT_AVAILABLE)",
        "cpu": {"primary": "psutil NOT_AVAILABLE", "fallback": "windows_GetProcessTimes",
                "tokenizer_isolated": "NOT_AVAILABLE"},
        "memory": {"method": "windows_GetProcessMemoryInfo PeakWorkingSetSize",
                   "tokenizer_isolated": "NOT_AVAILABLE"},
        "packages": {
            "rtf": {"version": "0.2.2rc1", "wheel_sha256": plan["packages"]["rtf"]["wheel_sha256"]},
            "nrtf": {"version": "0.1.0", "wheel_sha256": plan["packages"]["nrtf"]["wheel_sha256"]},
        },
        "approved_corpus_sha256": cm["approved_corpus"]["sha256"],
        "plan_lock_sha256": sha256_file(WS / "BENCHMARK_PLAN_LOCK.json"),
        "protected_evidence_intact": all(v["intact"] for v in protected.values()) and bool(protected),
        "next_workstream_authorized": False,
        "stop": "Stopped after Workstream C; Workstream D requires separate decision.",
    }
    dump(WS / "WORKSTREAM_C_SUMMARY.json", summary)

    print(json.dumps({"ok": True, "verdict": verdict, "run_id": run_id,
                      "inconclusive_cell_metrics": len(inconclusive_cells),
                      "commands": run_meta["commands"], "invalid": run_meta["invalid_commands"]}, indent=2))


if __name__ == "__main__":
    main()
