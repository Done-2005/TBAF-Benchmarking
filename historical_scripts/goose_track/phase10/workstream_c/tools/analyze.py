"""Workstream C aggregation and statistics.

Reads a completed raw run directory and produces:
  aggregates/AGGREGATES.json      per-cell warm statistics
  aggregates/VARIABILITY.json     CV flags + Tukey-fence sensitivity
  aggregates/COLD_WARM.json       cold-start statistics
  aggregates/CPU_MEMORY.json      process CPU + RSS records
  aggregates/SCALING.json         scaling tier throughput/latency
  aggregates/COMPARABILITY.json   cross-tokenizer comparability matrix

No default outlier removal: primary aggregates keep every repetition.
Tukey fences are reported only as a sensitivity view.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261205
CONF = 0.95
CV_INCONCLUSIVE = 10.0
COARSE_WALL_S = 0.5


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8", newline="\n")


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def pctl(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def median(vals: list[float]) -> float:
    return statistics.median(vals) if vals else float("nan")


def mad(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    m = median(vals)
    return median([abs(v - m) for v in vals])


def bootstrap_ci(vals: list[float], stat: str, rng: random.Random) -> list[float]:
    if len(vals) < 2:
        return [float("nan"), float("nan")]
    n = len(vals)
    draws = []
    fn = statistics.mean if stat == "mean" else statistics.median
    for _ in range(BOOTSTRAP_RESAMPLES):
        draws.append(fn([vals[rng.randrange(n)] for _ in range(n)]))
    draws.sort()
    lo = pctl(draws, (1 - CONF) / 2)
    hi = pctl(draws, 1 - (1 - CONF) / 2)
    return [lo, hi]


def describe(vals: list[float], rng: random.Random) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    med = median(vals)
    cv = (sd / mean * 100.0) if mean else float("nan")
    q1, q3 = pctl(s, 0.25), pctl(s, 0.75)
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = [v for v in vals if lo_f <= v <= hi_f]
    return {
        "n": len(vals),
        "mean": mean,
        "median": med,
        "std_sample": sd,
        "mad": mad(vals),
        "cv_pct": cv,
        "min": s[0],
        "max": s[-1],
        "p50": pctl(s, 0.50),
        "p95": pctl(s, 0.95),
        "p99": pctl(s, 0.99),
        "ci95_mean": bootstrap_ci(vals, "mean", rng),
        "ci95_median": bootstrap_ci(vals, "median", rng),
        "tukey_fences": [lo_f, hi_f],
        "tukey_outliers": len(vals) - len(inside),
        "tukey_mean_retained": statistics.mean(inside) if inside else float("nan"),
        "tukey_median_retained": median(inside) if inside else float("nan"),
        "cv_flag": ("INCONCLUSIVE_FOR_PERFORMANCE_CLAIM" if cv > CV_INCONCLUSIVE
                    else "WITHIN_CV_THRESHOLD"),
    }


def collect_warm(run_dir: Path) -> dict:
    """{workload_id: {tokenizer: [rep dicts]}} plus cell meta."""
    out: dict[str, dict[str, list[dict]]] = {}
    meta: dict[str, dict[str, dict]] = {}
    warm_root = run_dir / "warm"
    for tok_dir in sorted(warm_root.iterdir()):
        if not tok_dir.is_dir():
            continue
        tok = tok_dir.name
        for wl_dir in sorted(tok_dir.iterdir()):
            if not wl_dir.is_dir():
                continue
            wid = wl_dir.name
            reps = []
            blocks = []
            for f in sorted(wl_dir.glob("block_*.json")):
                d = load(f)
                blocks.append({
                    "file": f.name,
                    "worker_process_wall_ns": d.get("worker_process_wall_ns"),
                    "cell_cpu": d.get("cell_cpu"),
                    "memory": d.get("memory"),
                    "import_ns": d.get("import_ns"),
                    "load_ns": d.get("load_ns"),
                })
                for r in d["reps"]:
                    rr = dict(r)
                    rr["block"] = f.stem
                    reps.append(rr)
                meta.setdefault(wid, {})[tok] = {
                    "adapter": d.get("adapter"), "kind": d.get("kind"),
                    "package": d.get("package"), "package_version": d.get("package_version"),
                    "module_file": d.get("module_file"),
                    "n_docs": d.get("n_docs"), "total_chars": d.get("total_chars"),
                    "total_utf8_bytes": d.get("total_utf8_bytes"),
                    "workload_sha256": d.get("workload_sha256"),
                    "snapshot_sha256": d.get("snapshot_sha256"),
                    "warmup_reps": d.get("warmup_reps"),
                    "blocks": blocks,
                    "network_guard": d.get("network_guard"),
                }
            if reps:
                out.setdefault(wid, {})[tok] = sorted(reps, key=lambda r: (r["block"], r["rep"]))
    return {"reps": out, "meta": meta}


def metrics_for_cell(reps: list[dict], meta: dict, rng: random.Random) -> dict:
    n_docs = meta["n_docs"]
    chars = meta["total_chars"]
    ub = meta["total_utf8_bytes"]
    enc_ns = [r["encode_ns"] for r in reps]
    dec_ns = [r["decode_ns"] for r in reps]
    e2e_ns = [r["e2e_ns"] for r in reps]
    tok = [r["token_count"] for r in reps]
    dchars = [r["decoded_chars"] for r in reps]

    enc_ms = [x / 1e6 for x in enc_ns]
    dec_ms = [x / 1e6 for x in dec_ns]
    e2e_ms = [x / 1e6 for x in e2e_ns]

    enc_chars_s = [chars / (x / 1e9) for x in enc_ns]
    enc_bytes_s = [ub / (x / 1e9) for x in enc_ns]
    enc_docs_s = [n_docs / (x / 1e9) for x in enc_ns]
    enc_ms_per_doc = [x / 1e6 / n_docs for x in enc_ns]

    dec_chars_s = [dchars[i] / (dec_ns[i] / 1e9) for i in range(len(reps))]
    dec_tokens_s = [tok[i] / (dec_ns[i] / 1e9) for i in range(len(reps))]

    cell = {
        "n_reps": len(reps),
        "encode_latency_ms": describe(enc_ms, rng),
        "decode_latency_ms": describe(dec_ms, rng),
        "e2e_latency_ms": describe(e2e_ms, rng),
        "encode_docs_per_s": describe(enc_docs_s, rng),
        "encode_chars_per_s": describe(enc_chars_s, rng),
        "encode_bytes_per_s": describe(enc_bytes_s, rng),
        "encode_ms_per_doc": describe(enc_ms_per_doc, rng),
        "decode_chars_per_s_on_own_stream": describe(dec_chars_s, rng),
        "decode_tokens_per_s_tokenizer_native": describe(dec_tokens_s, rng),
        "token_count_median": median([float(x) for x in tok]),
        "decoded_chars_median": median([float(x) for x in dchars]),
    }
    return cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run).resolve()
    out_dir = WS / "aggregates" / run_dir.name
    rng = random.Random(BOOTSTRAP_SEED)

    warm = collect_warm(run_dir)
    cm = {e["workload_id"]: e for e in load(WS / "CORPUS_MANIFEST.json")["workloads"]}
    plan = load(WS / "BENCHMARK_PLAN_LOCK.json")
    cell_classes = {}
    for c in plan["cells"]["warm"]:
        cell_classes[c["workload_id"]] = c["class"]

    aggregates = {}
    variability = {}
    for wid, by_tok in warm["reps"].items():
        aggregates[wid] = {}
        variability[wid] = {"workload_id": wid, "class": cm.get(wid, {}).get("class")}
        for tok, reps in by_tok.items():
            m = warm["meta"][wid][tok]
            cell = metrics_for_cell(reps, m, rng)
            cell["class"] = cell_classes.get(wid)
            cell["workload_chars"] = m["total_chars"]
            cell["workload_utf8_bytes"] = m["total_utf8_bytes"]
            cell["n_docs"] = m["n_docs"]
            cell["adapter"] = m["adapter"]
            cell["package_version"] = m["package_version"]
            aggregates[wid][tok] = cell
            variability[wid][tok] = {
                "e2e_cv_pct": cell["e2e_latency_ms"]["cv_pct"],
                "encode_cv_pct": cell["encode_latency_ms"]["cv_pct"],
                "decode_cv_pct": cell["decode_latency_ms"]["cv_pct"],
                "e2e_cv_flag": cell["e2e_latency_ms"]["cv_flag"],
                "encode_cv_flag": cell["encode_latency_ms"]["cv_flag"],
                "decode_cv_flag": cell["decode_latency_ms"]["cv_flag"],
                "tukey_outliers_e2e": cell["e2e_latency_ms"]["tukey_outliers"],
                "tukey_mean_retained_e2e_ms": cell["e2e_latency_ms"]["tukey_mean_retained"],
                "primary_mean_e2e_ms": cell["e2e_latency_ms"]["mean"],
            }

    dump(out_dir / "AGGREGATES.json", {
        "schema": "phase10.workstream_c.aggregates.v1",
        "run_id": run_dir.name,
        "statistics": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_level": CONF,
            "cv_inconclusive_threshold_pct": CV_INCONCLUSIVE,
            "outlier_removal": "none (Tukey sensitivity only)",
        },
        "workloads": aggregates,
    })
    dump(out_dir / "VARIABILITY.json", {
        "schema": "phase10.workstream_c.variability.v1",
        "run_id": run_dir.name,
        "rule": "CV > 10% -> INCONCLUSIVE_FOR_PERFORMANCE_CLAIM for that metric/cell",
        "cells": variability,
    })

    # ---- CPU / memory ----
    cpu_mem = {"schema": "phase10.workstream_c.cpu_memory.v1", "run_id": run_dir.name,
               "note": "Process-wide CPU and RSS; tokenizer-isolated CPU/memory NOT_AVAILABLE.",
               "cells": {}}
    for wid, by_tok in warm["meta"].items():
        cpu_mem["cells"][wid] = {}
        for tok, m in by_tok.items():
            blocks = m["blocks"]
            walls = [b["worker_process_wall_ns"] for b in blocks if b.get("worker_process_wall_ns")]
            cpu_rows = []
            peak = []
            for b in blocks:
                cc = b.get("cell_cpu") or {}
                wall_s = (cc.get("wall_ns") or 0) / 1e9
                cpu_s = (cc.get("cpu_user_s") or 0) + (cc.get("cpu_system_s") or 0)
                cpu_rows.append({
                    "block": b["file"], "cell_wall_s": wall_s, "cell_cpu_s": cpu_s,
                    "cpu_of_one_core_pct": (cpu_s / wall_s * 100.0) if wall_s else None,
                    "measurement_quality": ("OK" if wall_s >= COARSE_WALL_S else "CPU_MEASUREMENT_COARSE"),
                })
                mem = b.get("memory") or {}
                if mem.get("peak_rss_bytes"):
                    peak.append(mem["peak_rss_bytes"])
            total_cpu = sum(r["cell_cpu_s"] for r in cpu_rows)
            total_wall = sum(r["cell_wall_s"] for r in cpu_rows)
            cpu_mem["cells"][wid][tok] = {
                "blocks": cpu_rows,
                "aggregate_cell_cpu_s": total_cpu,
                "aggregate_cell_wall_s": total_wall,
                "aggregate_cpu_of_one_core_pct": (total_cpu / total_wall * 100.0) if total_wall else None,
                "aggregate_quality": ("OK" if total_wall >= COARSE_WALL_S else "CPU_MEASUREMENT_COARSE"),
                "peak_rss_bytes_max": max(peak) if peak else None,
                "peak_rss_mb_max": (max(peak) / 1048576.0) if peak else None,
                "process_cpu_source": "windows_GetProcessTimes_user_and_kernel",
                "process_rss_source": "windows_GetProcessMemoryInfo_PeakWorkingSetSize",
                "tokenizer_isolated_cpu": "NOT_AVAILABLE",
                "tokenizer_isolated_memory": "NOT_AVAILABLE",
            }
    dump(out_dir / "CPU_MEMORY.json", cpu_mem)

    # ---- cold ----
    cold = {"schema": "phase10.workstream_c.cold_warm.v1", "run_id": run_dir.name,
            "definition": {
                "cold": "fresh process per repetition; OS page cache is NOT cleared",
                "warm": "warmup discarded, then measured reps in one process",
            },
            "cold_cells": {}}
    cold_root = run_dir / "cold"
    if cold_root.exists():
        for tok_dir in sorted(cold_root.iterdir()):
            if not tok_dir.is_dir():
                continue
            tok = tok_dir.name
            for wl_dir in sorted(tok_dir.iterdir()):
                if not wl_dir.is_dir():
                    continue
                wid = wl_dir.name
                reps = [load(f) for f in sorted(wl_dir.glob("rep_*.json"))]
                if not reps:
                    continue
                def col(key):
                    return [r[key] / 1e6 for r in reps if r.get(key) is not None]
                cold["cold_cells"].setdefault(wid, {})[tok] = {
                    "n_reps": len(reps),
                    "import_ms": describe(col("import_ns"), rng),
                    "snapshot_load_ms": describe(col("load_ns"), rng),
                    "first_encode_ms": describe(col("first_encode_ns"), rng),
                    "first_decode_ms": describe(col("first_decode_ns"), rng),
                    "worker_total_ms": describe(col("worker_total_ns"), rng),
                    "peak_rss_mb": max((r.get("peak_rss_bytes") or 0) / 1048576.0 for r in reps),
                    "cpu_user_s_median": median([r.get("cpu_user_s") or 0 for r in reps]),
                    "cpu_system_s_median": median([r.get("cpu_system_s") or 0 for r in reps]),
                    "tokenizer_isolated_cpu": "NOT_AVAILABLE",
                }
    dump(out_dir / "COLD_WARM.json", cold)

    # ---- scaling ----
    scaling = {"schema": "phase10.workstream_c.scaling.v1", "run_id": run_dir.name,
               "note": "Synthetic repeated-sentence scaling; NOT natural-language performance.",
               "tiers": {}}
    tier_chars = []
    for wid in aggregates:
        if wid.startswith("scaling_"):
            try:
                n = int(wid.split("_")[1])
            except ValueError:
                continue
            tier_chars.append((n, wid))
    tier_chars.sort()
    for n, wid in tier_chars:
        scaling["tiers"][str(n)] = {"workload_id": wid, "by_tokenizer": {}}
        for tok, cell in aggregates[wid].items():
            scaling["tiers"][str(n)]["by_tokenizer"][tok] = {
                "encode_chars_per_s_median": cell["encode_chars_per_s"]["median"],
                "encode_chars_per_s_ci95": cell["encode_chars_per_s"]["ci95_median"],
                "encode_latency_ms_median": cell["encode_latency_ms"]["median"],
                "decode_ms_median": cell["decode_latency_ms"]["median"],
                "encode_cv_pct": cell["encode_latency_ms"]["cv_pct"],
                "n_reps": cell["n_reps"],
            }
    dump(out_dir / "SCALING.json", scaling)

    # ---- comparability ----
    comparability = {
        "schema": "phase10.workstream_c.comparability.v1",
        "run_id": run_dir.name,
        "rule": plan["design"]["comparability"]["reason"],
        "directly_comparable": {
            "metrics": plan["design"]["comparability"]["directly_comparable"],
            "note": "Same input text, same machine, same process discipline; encode-side throughput and cold import/load are the cleanest cross-tokenizer comparisons.",
        },
        "tokenizer_native_only": {
            "metrics": plan["design"]["comparability"]["tokenizer_native_only"],
            "reason": "Decode work and token semantics differ; not a cross-tokenizer speed ranking.",
            "tokens_per_sec_label": "tokenizer-native, non-comparable across differing token semantics",
        },
        "output_work_evidence": {
            wid: {
                tok: {
                    "token_count_median": aggregates[wid][tok]["token_count_median"],
                    "decoded_chars_median": aggregates[wid][tok]["decoded_chars_median"],
                } for tok in aggregates[wid]
            } for wid in ("nl_train_251", "nl_all_360", "longform_100x10k")
            if wid in aggregates
        },
        "winner": {
            "declared": False,
            "reason": "No numeric winner threshold was preregistered; token semantics and output work differ. Evidence is descriptive only.",
        },
    }
    dump(out_dir / "COMPARABILITY.json", comparability)

    print(json.dumps({
        "ok": True,
        "run_id": run_dir.name,
        "out_dir": str(out_dir),
        "warm_workloads": len(aggregates),
        "cold_workloads": len(cold.get("cold_cells", {})),
        "scaling_tiers": len(scaling["tiers"]),
    }, indent=2))


if __name__ == "__main__":
    main()
