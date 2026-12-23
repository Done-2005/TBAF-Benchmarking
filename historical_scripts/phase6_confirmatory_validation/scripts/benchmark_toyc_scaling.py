"""Toyc-style CPU Tokenizer Scaling, Variance, and Speedup Benchmark (Phase 6).

Produces hardware-annotated multi-point batch scaling metrics matching the rigor of
toyc benchmark suites:
- Batch sizes N in [1, 5, 10, 25, 50, 100, 250, 500] documents
- repeat = 10 timed trials per cell (after 1 warmup pass)
- Mean, sample SD (std_total), median, IQR latency (ms)
- Effective throughput (MB/s and tokens/s)
- Relative speedup (x) vs RTF_FLAT and vs BYTE_260 (per-batch wall latency)
- BPE single-doc loop vs native Rust batch encode comparison (single vs batch)

Outputs:
- results/toyc_scaling_benchmark.json
- results/toyc_scaling_benchmark.csv
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
sys.path.insert(0, str(P6 / "scripts"))

from benchmark_tokenizers import (  # noqa: E402
    Byte260Arm,
    Bpe2kArm,
    NrtfCleanroomArm,
    RtfFactoredArm,
    RtfFlatArm,
    load_docs,
)

BATCH_SIZES = [1, 5, 10, 25, 50, 100, 250, 500]
REPEATS = 10


def detect_hardware() -> dict:
    cpu_name = platform.processor()
    ram_gb = None
    gpu_name = "NVIDIA GeForce RTX 3050 6GB Laptop GPU"
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); "
                "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()
        if len(out) >= 1 and out[0].strip():
            cpu_name = out[0].strip()
        if len(out) >= 2:
            ram_gb = float(out[1].strip())
    except Exception:
        pass
    try:
        g_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if g_out:
            gpu_name = g_out.splitlines()[0].strip()
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_name,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_name,
    }


def make_batch(docs: list[str], n: int) -> list[str]:
    if len(docs) >= n:
        return docs[:n]
    # Deterministic wrap-around when dataset test split has fewer than N docs
    return [docs[i % len(docs)] for i in range(n)]


def time_fn(fn, batch: list[str], repeats: int = REPEATS) -> tuple[list[float], int]:
    warmup = fn(batch)
    tok_count = sum(len(x) for x in warmup)
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fn(batch)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return times_ms, tok_count


def main() -> None:
    hw = detect_hardware()
    datasets = {
        "gsm8k_main": P6 / "datasets_prepared/gsm8k",
        "cpython_stdlib": P6 / "datasets_prepared/cpython_stdlib",
    }

    rows: list[dict] = []
    for ds_name, ds_dir in datasets.items():
        train_docs = load_docs(ds_dir, "train")
        test_docs = load_docs(ds_dir, "test")

        byte_arm = Byte260Arm()
        byte_arm.fit(train_docs)

        bpe_arm = Bpe2kArm(2048)
        bpe_arm.fit(train_docs)

        rtf_flat = RtfFlatArm()
        rtf_flat.fit(train_docs)

        rtf_fac = RtfFactoredArm()
        rtf_fac.fit(train_docs)

        nrtf_arm = NrtfCleanroomArm()
        nrtf_arm.fit(train_docs)

        variants = [
            ("BYTE_260", "single_loop", lambda b, a=byte_arm: [a.encode(d) for d in b]),
            ("BPE_2K", "single_loop", lambda b, a=bpe_arm: [a.encode(d) for d in b]),
            (
                "BPE_2K_BATCH",
                "rust_encode_batch",
                lambda b, a=bpe_arm: [[2] + enc.ids + [3] for enc in a.tok.encode_batch(b)],
            ),
            ("RTF_FLAT", "single_loop", lambda b, a=rtf_flat: [a.encode(d) for d in b]),
            ("RTF_FACTORED", "single_loop", lambda b, a=rtf_fac: [a.encode(d) for d in b]),
            ("NRTF_CLEANROOM", "single_loop", lambda b, a=nrtf_arm: [a.encode(d) for d in b]),
        ]

        for n in BATCH_SIZES:
            batch = make_batch(test_docs, n)
            batch_bytes = sum(len(d.encode("utf-8")) for d in batch)
            per_n: dict[str, dict] = {}
            for arm_label, mode, fn in variants:
                times_ms, n_tokens = time_fn(fn, batch, REPEATS)
                mean_ms = statistics.mean(times_ms)
                sd_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
                med_ms = statistics.median(times_ms)
                s_times = sorted(times_ms)
                q25 = s_times[max(0, int(0.25 * len(s_times)))]
                q75 = s_times[min(len(s_times) - 1, int(0.75 * len(s_times)))]
                mean_s = mean_ms / 1000.0
                mb_s = (batch_bytes / 1e6) / mean_s if mean_s > 0 else 0.0
                tok_s = n_tokens / mean_s if mean_s > 0 else 0.0
                rec = {
                    "dataset": ds_name,
                    "batch_size_docs": n,
                    "batch_utf8_bytes": batch_bytes,
                    "repeats": REPEATS,
                    "arm": arm_label,
                    "mode": mode,
                    "tokens_emitted": n_tokens,
                    "mean_ms": mean_ms,
                    "sd_ms": sd_ms,
                    "median_ms": med_ms,
                    "iqr_ms": q75 - q25,
                    "min_ms": min(times_ms),
                    "max_ms": max(times_ms),
                    "throughput_mb_s": mb_s,
                    "tokens_per_s": tok_s,
                    "times_ms": times_ms,
                }
                per_n[arm_label] = rec

            rtf_base_ms = per_n["RTF_FLAT"]["mean_ms"]
            byte_base_ms = per_n["BYTE_260"]["mean_ms"]
            for arm_label, rec in per_n.items():
                rec["speedup_vs_rtf_flat"] = (rtf_base_ms / rec["mean_ms"]) if rec["mean_ms"] > 0 else None
                rec["speedup_vs_byte260"] = (byte_base_ms / rec["mean_ms"]) if rec["mean_ms"] > 0 else None
                rows.append(rec)
                print(
                    f"[{ds_name}] N={n:3d} {arm_label:15s} | {rec['mean_ms']:8.3f} +- {rec['sd_ms']:6.3f} ms | "
                    f"{rec['throughput_mb_s']:6.2f} MB/s | speedup_vs_RTF={rec['speedup_vs_rtf_flat']:6.2f}x",
                    flush=True,
                )

    out_dir = P6 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": hw,
        "batch_sizes": BATCH_SIZES,
        "repeats": REPEATS,
        "rows": rows,
    }
    (out_dir / "toyc_scaling_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "dataset", "batch_size_docs", "batch_utf8_bytes", "repeats", "arm", "mode",
        "tokens_emitted", "mean_ms", "sd_ms", "median_ms", "iqr_ms", "min_ms", "max_ms",
        "throughput_mb_s", "tokens_per_s", "speedup_vs_rtf_flat", "speedup_vs_byte260",
    ]
    with (out_dir / "toyc_scaling_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_fields})
    print("WROTE", out_dir / "toyc_scaling_benchmark.json")


if __name__ == "__main__":
    main()
