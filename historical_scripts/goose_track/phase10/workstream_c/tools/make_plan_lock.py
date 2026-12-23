"""Generate the frozen Workstream C benchmark plan lock.

Run after the corpus manifest and all benchmark tools are final, and before the
first measured benchmark run. The lock records the exact workload hashes, cells,
repetitions, schedule rule, statistics, and claim rules.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
ROOT = WS.parents[2]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def dump(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8", newline="\n")


def main() -> None:
    cm = json.loads((WS / "CORPUS_MANIFEST.json").read_text(encoding="utf-8"))
    wl = {e["workload_id"]: e for e in cm["workloads"]}
    approved = {e["workload_id"] for e in cm["workloads"] if e["class"] == "approved_corpus"}

    thirty = ["nl_train_251", "nl_all_360", "len_short", "len_medium", "len_long",
              "multilingual_11docs", "scaling_64", "scaling_256", "scaling_1024",
              "scaling_4096", "scaling_16384", "scaling_65536"]
    ten = ["longform_100x10k", "derived_medium_10mb", "code_mixed_1mb",
           "adversarial_boundary", "scaling_262144", "scaling_1048576"]

    warm_cells = []
    for wid in thirty:
        warm_cells.append({"workload_id": wid, "reps": 30, "blocks": 3, "warmup": 5,
                           "timeout_seconds": 300, "class": wl[wid]["class"]})
    for wid in ten:
        warm_cells.append({"workload_id": wid, "reps": 10, "blocks": 2, "warmup": 5,
                           "timeout_seconds": 900, "class": wl[wid]["class"]})

    cold_ids = ["nl_train_251", "nl_all_360", "longform_100x10k", "derived_medium_10mb",
                "multilingual_11docs", "code_mixed_1mb", "adversarial_boundary",
                "scaling_1048576"]
    cold_cells = [{"workload_id": wid, "reps": 10,
                   "timeout_seconds": 900 if wid in ("derived_medium_10mb", "code_mixed_1mb",
                                                     "longform_100x10k", "scaling_1048576") else 300,
                   "class": wl[wid]["class"]} for wid in cold_ids]

    lock = {
        "lock_id": "PHASE10_WORKSTREAM_C_BENCHMARK_PLAN_LOCK_V1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "Workstream C reproducible performance benchmark execution (user-authorized)",
        "authorization": {
            "workstream": "C",
            "not_authorized": ["D", "E", "Goose five-seed campaign"],
            "package_rebuild_or_replacement": False,
            "source_changes": False,
            "git_or_publication": False,
        },
        "packages": {
            "rtf": {"name": "relational-token-framework", "version": "0.2.2rc1",
                    "wheel_sha256": "e1ffdb9bbf8e62897508259ba26e4df0806aafb70e196a3f1118698a30204b64",
                    "venv_python": r"C:\Users\Done m s\AppData\Local\Temp\opencode\phase10_a\venv_rtf_022rc1\Scripts\python.exe"},
            "nrtf": {"name": "nrtf-aww-cleanroom-prototype", "version": "0.1.0",
                     "wheel_sha256": "ce475cd380e04beaf452455b0790f353ae75675678816135b0bdfc6232f98c17",
                     "venv_python": r"C:\Users\Done m s\AppData\Local\Temp\opencode\phase10_a\venv_nrtf_cleanroom\Scripts\python.exe"},
        },
        "models": {
            "rtf_snapshot_source": "evidence/phase10/workstream_b/rtf/snapshot_rtf.json",
            "rtf_snapshot_sha256": "731e7389b67deb0946301f988bce761ea2f34060d3bd3c5427d59a140edb7ef5",
            "nrtf_snapshot_source": "evidence/phase10/workstream_b/nrtf/snapshot_nrtf.json",
            "nrtf_snapshot_sha256": "ed2b81ff1c9bdb0a04209ad77f3fd380a3c618538ad74286c7df21c0fee75df2",
            "note": "Fitted snapshots from Workstream B are copied into workstream_c/models/ and hash-verified; they are not refitted.",
        },
        "corpus": {
            "approved_corpus_path": "evidence/phase9/stage_d/datasets/corpus.json",
            "approved_corpus_sha256": cm["approved_corpus"]["sha256"],
            "corpus_manifest": "workstream_c/CORPUS_MANIFEST.json",
            "corpus_manifest_sha256": sha256_file(WS / "CORPUS_MANIFEST.json"),
            "corpus_manifest_entries_sha256": sha256_file(WS / "CORPUS_MANIFEST.sha256"),
            "workloads": [{"workload_id": e["workload_id"], "class": e["class"],
                           "file_sha256": e["file_sha256"], "content_sha256": e["content_sha256"],
                           "n_docs": e["n_docs"], "chars": e["chars"], "utf8_bytes": e["utf8_bytes"]}
                          for e in cm["workloads"]],
            "natural_language_availability": cm["availability"],
        },
        "cells": {"warm": warm_cells, "cold": cold_cells},
        "design": {
            "execution_modes": {
                "warm": "one fresh worker process per (cell, block); 5 warmup reps discarded, then measured reps",
                "cold": "one fresh worker process per (cell, rep); measures import, snapshot load, first encode, first decode",
                "cache_policy": "Fresh process per cold rep. OS page/file cache is NOT cleared (no administrator cache-clear); cold here means fresh process, with page cache possibly warm. Documented, not equated to cold disk.",
            },
            "schedule": {
                "order_rule": "alternating AB/BA by block index for warm and by repetition index for cold",
                "interleaving": "paired tokenizer blocks within each cell",
                "seed": 20261205,
                "outlier_removal": "none by default; Tukey-fence sensitivity reported only",
            },
            "cpu": {
                "primary_method": "psutil_process_sampling",
                "primary_available": False,
                "fallback_used": "windows_GetProcessTimes_user_and_kernel (per process) with 1.0 s process sampler",
                "system_idle_check": "windows_GetSystemTimes 1.0 s sampling",
                "tokenizer_isolated_cpu": "NOT_AVAILABLE",
                "cpu_reliability_rule": "Cell-level CPU is reliable only when measured cell wall >= 0.5 s; shorter cells are labelled CPU_MEASUREMENT_COARSE.",
            },
            "memory": {
                "process_rss": "windows_GetProcessMemoryInfo WorkingSetSize + PeakWorkingSetSize",
                "tokenizer_isolated_memory": "NOT_AVAILABLE",
                "label": "process-wide, not tokenizer-isolated",
            },
            "statistics": {
                "bootstrap_resamples": 10000,
                "bootstrap_seed": 20261205,
                "confidence_level": 0.95,
                "metrics": ["mean", "median", "std_sample", "mad", "cv_pct", "min", "max",
                            "p50", "p95", "p99", "ci95_mean", "ci95_median"],
                "cv_inconclusive_threshold_pct": 10.0,
                "outlier_sensitivity": "Tukey fences (Q1-1.5*IQR, Q3+1.5*IQR) on e2e_ms; primary aggregates keep all points",
            },
            "comparability": {
                "directly_comparable": ["encode_chars_per_s", "encode_bytes_per_s",
                                        "encode_docs_per_s", "encode_latency_ms_per_doc",
                                        "cold_import_time", "cold_snapshot_load_time"],
                "tokenizer_native_only": ["decode throughput on own id stream",
                                          "end-to-end encode+decode latency", "tokens_per_second"],
                "reason": "RTF emits a typed canonical atom stream with EOS; NRTF emits whole-word ids with EOS. Output work and token semantics differ, so decode/e2e/tokens-per-second are not cross-tokenizer speed rankings.",
                "tokens_per_sec_rule": "Tokenizer-native, non-comparable across differing token semantics.",
            },
            "winner_policy": {
                "preregistered_winner_threshold": None,
                "rule": "No performance winner is declared because no numeric winner threshold was preregistered and token semantics differ.",
            },
        },
        "tool_hashes": {
            "build_workloads.py": sha256_file(WS / "tools" / "build_workloads.py"),
            "bench_worker.py": sha256_file(WS / "tools" / "bench_worker.py"),
            "run_benchmarks.py": sha256_file(WS / "tools" / "run_benchmarks.py"),
        },
        "stop_conditions": [
            "Any frozen input hash mismatch -> STOP",
            "Any worker timeout or nonzero exit -> mark INVALID_INTERRUPTED, retain raw, do not splice",
            "Network activity attempt in a worker -> RuntimeError, mark invalid",
            "Protected artifact hash change -> STOP",
            "No winner claim without preregistered threshold",
        ],
    }
    dump(WS / "BENCHMARK_PLAN_LOCK.json", lock)
    (WS / "BENCHMARK_PLAN_LOCK.sha256").write_text(
        f"{sha256_file(WS / 'BENCHMARK_PLAN_LOCK.json')}  BENCHMARK_PLAN_LOCK.json\n",
        encoding="utf-8", newline="\n")
    approved_n = sum(1 for e in cm["workloads"] if e["class"] == "approved_corpus")
    print(json.dumps({"ok": True, "lock_sha256": sha256_file(WS / "BENCHMARK_PLAN_LOCK.json"),
                      "warm_cells": len(warm_cells), "cold_cells": len(cold_cells),
                      "approved_corpus_workloads": approved_n}, indent=2))


if __name__ == "__main__":
    main()
