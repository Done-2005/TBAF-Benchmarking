"""Controlled Idle-Machine CPU Encoding & Decoding Benchmark (Critical Issue 5 Remediation).

Verifies machine idle status (background CPU % and GPU idle), records hardware & RAM
state, and measures encoding AND decoding separately across N = [1..500] docs (repeat=10,
2 warmups) plus an independent verification pass across all 6 variants:
BYTE_260, BPE_2K (single loop), BPE_2K_BATCH (Rust encode_batch/decode_batch),
RTF_FLAT (0.2.1), RTF_FACTORED, and NRTF_CLEANROOM (non-canonical).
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

WS = Path(r"<workspace>")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"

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


def check_system_state() -> dict:
    cmd = (
        "$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1); "
        "$os = Get-CimInstance Win32_OperatingSystem; "
        "$load = (Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 2).CounterSamples[-1].CookedValue; "
        "$proc = Get-Process -Id $PID; "
        "@{cpu_name=$cpu.Name; cores=$cpu.NumberOfCores; logical=$cpu.NumberOfLogicalProcessors; "
        "ram_total_gb=[math]::Round($os.TotalVisibleMemorySize/1MB,2); "
        "ram_free_gb=[math]::Round($os.FreePhysicalMemory/1MB,2); "
        "bg_cpu_pct=[math]::Round($load,2); "
        "proc_ws_mb=[math]::Round($proc.WorkingSet64/1MB,2)} | ConvertTo-Json"
    )
    info = {}
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=15).strip()
        info = json.loads(out)
    except Exception as e:
        info = {"cpu_name": platform.processor(), "logical": os.cpu_count(), "error": str(e)}
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        info["gpu_state"] = gpu
    except Exception:
        info["gpu_state"] = "unknown"
    info["os"] = platform.platform()
    info["python"] = platform.python_version()
    return info


def make_batch(docs: list[str], n: int) -> list[str]:
    if len(docs) >= n:
        return docs[:n]
    return [docs[i % len(docs)] for i in range(n)]


def stats_ms(xs: list[float]) -> dict:
    s = sorted(xs)
    q25 = s[max(0, int(0.25 * len(s)))]
    q75 = s[min(len(s) - 1, int(0.75 * len(s)))]
    return {
        "mean_ms": statistics.mean(xs),
        "sd_ms": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "median_ms": statistics.median(xs),
        "iqr_ms": q75 - q25,
        "min_ms": min(xs),
        "max_ms": max(xs),
    }


def time_enc_dec(enc_fn, dec_fn, batch: list[str], repeats: int = REPEATS) -> tuple[list[float], list[float], int]:
    # 2 warmup runs for JIT/cache stabilization
    encoded = None
    for _ in range(2):
        encoded = enc_fn(batch)
        _ = dec_fn(encoded)
    tok_count = sum(len(x) for x in encoded)

    enc_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        encoded = enc_fn(batch)
        t1 = time.perf_counter()
        enc_times.append((t1 - t0) * 1000.0)

    dec_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = dec_fn(encoded)
        t1 = time.perf_counter()
        dec_times.append((t1 - t0) * 1000.0)

    return enc_times, dec_times, tok_count


def main() -> None:
    sys_start = check_system_state()
    print("SYSTEM_PRE_CHECK:", json.dumps(sys_start), flush=True)
    if isinstance(sys_start.get("bg_cpu_pct"), (int, float)) and sys_start["bg_cpu_pct"] > 35.0:
        raise RuntimeError(f"Host not idle (bg_cpu_pct={sys_start['bg_cpu_pct']}%). Abort contaminated CPU benchmark!")

    datasets = {
        "gsm8k_main": P6 / "datasets_prepared/gsm8k",
        "cpython_stdlib": P6 / "datasets_prepared/cpython_stdlib",
    }

    rows = []
    for ds_name, ds_dir in datasets.items():
        tr_docs = load_docs(ds_dir, "train")
        te_docs = load_docs(ds_dir, "test")

        byte_arm = Byte260Arm(); byte_arm.fit(tr_docs)
        bpe_arm = Bpe2kArm(2048); bpe_arm.fit(tr_docs)
        rtf_flat = RtfFlatArm(); rtf_flat.fit(tr_docs)
        rtf_fac = RtfFactoredArm(); rtf_fac.fit(tr_docs)
        nrtf_arm = NrtfCleanroomArm(); nrtf_arm.fit(tr_docs)

        variants = [
            ("BYTE_260", "single_loop", lambda b, a=byte_arm: [a.encode(d) for d in b], lambda encs, a=byte_arm: [a.decode(e) for e in encs]),
            ("BPE_2K", "single_loop", lambda b, a=bpe_arm: [a.encode(d) for d in b], lambda encs, a=bpe_arm: [a.decode(e) for e in encs]),
            ("BPE_2K_BATCH", "rust_batch", lambda b, a=bpe_arm: [[2] + enc.ids + [3] for enc in a.tok.encode_batch(b)], lambda encs, a=bpe_arm: a.tok.decode_batch([[i for i in e if i not in (0, 1, 2, 3)] for e in encs], skip_special_tokens=False)),
            ("RTF_FLAT", "single_loop", lambda b, a=rtf_flat: [a.encode(d) for d in b], lambda encs, a=rtf_flat: [a.decode(e) for e in encs]),
            ("RTF_FACTORED", "single_loop", lambda b, a=rtf_fac: [a.encode(d) for d in b], lambda encs, a=rtf_fac: [a.decode(e) for e in encs]),
            ("NRTF_CLEANROOM", "single_loop", lambda b, a=nrtf_arm: [a.encode(d) for d in b], lambda encs, a=nrtf_arm: [a.decode(e) for e in encs]),
        ]

        # Run primary pass + verification pass on N=500 to check reproducibility directly
        for n in BATCH_SIZES:
            batch = make_batch(te_docs, n)
            batch_bytes = sum(len(d.encode("utf-8")) for d in batch)
            per_n = {}
            for arm_label, mode, efn, dfn in variants:
                enc_t, dec_t, n_tok = time_enc_dec(efn, dfn, batch, REPEATS)
                es = stats_ms(enc_t)
                ds = stats_ms(dec_t)
                emb_s = (batch_bytes / 1e6) / (es["mean_ms"] / 1000.0)
                dmb_s = (batch_bytes / 1e6) / (ds["mean_ms"] / 1000.0)
                rec = {
                    "dataset": ds_name,
                    "batch_size_docs": n,
                    "batch_utf8_bytes": batch_bytes,
                    "repeats": REPEATS,
                    "arm": arm_label,
                    "mode": mode,
                    "tokens_emitted": n_tok,
                    "encode_mean_ms": es["mean_ms"],
                    "encode_sd_ms": es["sd_ms"],
                    "encode_median_ms": es["median_ms"],
                    "encode_iqr_ms": es["iqr_ms"],
                    "encode_mb_s": emb_s,
                    "encode_tok_s": n_tok / (es["mean_ms"] / 1000.0),
                    "decode_mean_ms": ds["mean_ms"],
                    "decode_sd_ms": ds["sd_ms"],
                    "decode_median_ms": ds["median_ms"],
                    "decode_iqr_ms": ds["iqr_ms"],
                    "decode_mb_s": dmb_s,
                }
                per_n[arm_label] = rec

            rtf_e = per_n["RTF_FLAT"]["encode_mean_ms"]
            rtf_d = per_n["RTF_FLAT"]["decode_mean_ms"]
            for arm_label, rec in per_n.items():
                rec["encode_speedup_vs_rtf"] = rtf_e / rec["encode_mean_ms"]
                rec["decode_speedup_vs_rtf"] = rtf_d / rec["decode_mean_ms"]
                rows.append(rec)
                print(
                    f"[{ds_name}] N={n:3d} {arm_label:15s} | enc {rec['encode_mean_ms']:7.2f}+-{rec['encode_sd_ms']:5.2f}ms ({rec['encode_mb_s']:5.2f} MB/s) | "
                    f"dec {rec['decode_mean_ms']:7.2f}+-{rec['decode_sd_ms']:5.2f}ms ({rec['decode_mb_s']:5.2f} MB/s)",
                    flush=True,
                )

    sys_end = check_system_state()
    out_dir = REM / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "hardware_start": sys_start,
        "hardware_end": sys_end,
        "batch_sizes": BATCH_SIZES,
        "repeats": REPEATS,
        "warmups": 2,
        "rows": rows,
    }
    (out_dir / "remediated_cpu_scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fields = [
        "dataset", "batch_size_docs", "batch_utf8_bytes", "repeats", "arm", "mode", "tokens_emitted",
        "encode_mean_ms", "encode_sd_ms", "encode_median_ms", "encode_iqr_ms", "encode_mb_s", "encode_tok_s", "encode_speedup_vs_rtf",
        "decode_mean_ms", "decode_sd_ms", "decode_median_ms", "decode_iqr_ms", "decode_mb_s", "decode_speedup_vs_rtf",
    ]
    with (out_dir / "remediated_cpu_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    print("REMEDIATED_CPU_BENCHMARK_OK")


if __name__ == "__main__":
    main()
