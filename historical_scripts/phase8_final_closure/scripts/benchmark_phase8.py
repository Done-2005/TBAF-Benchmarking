"""Phase 8 Controlled Benchmark & Validation Suite (Idle-Host, Apples-to-Apples).

Covers Objectives A, B, C, D and fixes DEF-P7-02:
- Checks `original_bytes == reconstructed_bytes` AND per-document SHA-256 equality.
- Separates raw-byte decoding (`decode_source`/`decode`) from symbol-string decoding cleanly.
- Measures warm-up + repeat=5 timings (mean, sd, median, p95 MB/s), peak memory (MiB),
  tokens/byte, OOV%, fallback token %, vocab size/utilization, snapshot JSON size, and encoded binary stream size.
- Logs host CPU/RAM/GPU idle telemetry.
"""
from __future__ import annotations

import array
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections import Counter
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"

sys.path.insert(0, str(WS / "packages/relational_token_framework/src"))
sys.path.insert(0, str(WS / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001/src"))
sys.path.insert(0, str(P7 / "packages/rtf_v0_3_0/src"))
sys.path.insert(0, str(P7 / "packages/nrtf_v0_2_0/src"))
sys.path.insert(0, str(P8 / "packages/rtf_v0_4_0/src"))
sys.path.insert(0, str(P8 / "packages/nrtf_v0_3_0/src"))

from rtf.tokenizer import RTFTokenizer as RTF021  # noqa: E402
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer as NRTF010, AwwTokenizerConfig  # noqa: E402
from rtf_v3 import RTFTokenizerV3 as RTF030  # noqa: E402
from nrtf_v2 import AwwCleanroomTokenizerV2 as NRTF020, AwwTokenizerConfigV2  # noqa: E402
from rtf_v4 import RTFTokenizerV4 as RTF040  # noqa: E402
from nrtf_v3 import AwwCleanroomTokenizerV3 as NRTF030, AwwTokenizerConfigV3, CANONICAL_STATUS as NRTF3_STATUS  # noqa: E402


def host_telemetry() -> dict:
    bg_cpu = None
    ram_free = None
    ram_total = None
    gpu = "N/A"
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        ms = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            ram_total = round(ms.ullTotalPhys / (1024**3), 2)
            ram_free = round(ms.ullAvailPhys / (1024**3), 2)

        def sys_times():
            i, k, u = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
            to_i = lambda ft: (ft.dwHighDateTime << 32) | ft.dwLowDateTime
            return to_i(i), to_i(k), to_i(u)

        i1, k1, u1 = sys_times()
        time.sleep(0.5)
        i2, k2, u2 = sys_times()
        tot = (k2 - k1) + (u2 - u1)
        idle = i2 - i1
        if tot > 0:
            bg_cpu = round(100.0 * (tot - idle) / tot, 2)
    except Exception:
        pass
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cores_logical": os.cpu_count(),
        "bg_cpu_pct": bg_cpu,
        "ram_free_gb": ram_free,
        "ram_total_gb": ram_total,
        "gpu_state": gpu,
    }


DS_DIR_MAP = {"gsm8k_main": "gsm8k", "cpython_stdlib": "cpython_stdlib", "mbpp_sanitized": "mbpp"}


def load_docs(ds: str, split: str) -> tuple[list[str], str]:
    p = P6 / "datasets_prepared" / DS_DIR_MAP[ds] / f"{split}.jsonl"
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    docs = [json.loads(l)["text"] for l in raw.decode("utf-8").splitlines() if l.strip()]
    return docs, h


def p95(xs: list[float]) -> float:
    s = sorted(xs)
    idx = min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)
    return s[idx]


def bench_variant(
    track: str,
    arm: str,
    version: str,
    ds: str,
    ds_sha: str,
    train_docs: list[str],
    test_docs: list[str],
    fit_fn,
    enc_fn,
    dec_raw_fn,
    dec_sym_fn,
    is_lossless_design: bool,
    repeats: int = 5,
) -> tuple[dict, dict, dict, dict]:
    tracemalloc.start()
    t0 = time.perf_counter()
    tok, vocab_size, unk_id, snap_bytes, fallback_ids = fit_fn(train_docs)
    fit_s = time.perf_counter() - t0
    _, fit_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Encode correctness, OOV, fallback counts, & encode peak memory
    tracemalloc.start()
    encoded = [enc_fn(tok, d) for d in test_docs]
    _, enc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tot_bytes = sum(len(d.encode("utf-8")) for d in test_docs)
    tot_toks = sum(len(s) for s in encoded)
    oov_cnt = sum(s.count(unk_id) for s in encoded if unk_id >= 0)
    fb_cnt = sum(1 for s in encoded for tid in s if tid in fallback_ids)

    # Vocab utilization
    used = {tid for s in encoded for tid in s}
    util_pct = 100.0 * len(used) / vocab_size if vocab_size else 0.0

    # Binary encoded stream size (uint32 compact vs uint16 when V <= 65535)
    stream_u32_bytes = tot_toks * 4
    stream_u16_bytes = tot_toks * 2 if vocab_size <= 65535 else None

    # Exact byte reconstruction & SHA-256 check (using dec_raw_fn cleanly)
    exact_byte_hits = 0
    exact_str_hits = 0
    for d, seq in zip(test_docs, encoded):
        orig_b = d.encode("utf-8")
        if dec_raw_fn is not None:
            rec_b = dec_raw_fn(tok, seq)
            if rec_b == orig_b and hashlib.sha256(rec_b).hexdigest() == hashlib.sha256(orig_b).hexdigest():
                exact_byte_hits += 1
            if rec_b.decode("utf-8", errors="replace") == d:
                exact_str_hits += 1
        elif dec_sym_fn is not None:
            rec_s = dec_sym_fn(tok, seq)
            if rec_s == d:
                exact_str_hits += 1
                if rec_s.encode("utf-8") == orig_b:
                    exact_byte_hits += 1

    # CPU Encode & Decode timing (1 warm-up + repeat=5)
    _ = [enc_fn(tok, d) for d in test_docs[:25]]
    enc_times = []
    for _r in range(repeats):
        s_t = time.perf_counter()
        _ = [enc_fn(tok, d) for d in test_docs]
        enc_times.append(time.perf_counter() - s_t)

    dec_fn_bench = dec_raw_fn if dec_raw_fn is not None else dec_sym_fn
    dec_mode_lbl = "raw_byte_decode" if dec_raw_fn is not None else "legacy_string_or_sym_decode"
    _ = [dec_fn_bench(tok, seq) for seq in encoded[:25]]
    dec_times = []
    for _r in range(repeats):
        s_t = time.perf_counter()
        _ = [dec_fn_bench(tok, seq) for seq in encoded]
        dec_times.append(time.perf_counter() - s_t)

    mb = tot_bytes / (1024 * 1024)
    enc_mbs = [mb / dt for dt in enc_times]
    dec_mbs = [mb / dt for dt in dec_times]

    bench_row = {
        "dataset": ds,
        "dataset_sha256_16": ds_sha[:16],
        "track": track,
        "arm": arm,
        "version": version,
        "is_lossless_design": is_lossless_design,
        "decode_bench_mode": dec_mode_lbl,
        "docs": len(test_docs),
        "input_utf8_bytes": tot_bytes,
        "total_tokens": tot_toks,
        "tokens_per_byte": round(tot_toks / tot_bytes, 4),
        "vocab_size": vocab_size,
        "vocab_utilization_pct": round(util_pct, 2),
        "snapshot_json_bytes": snap_bytes,
        "encoded_stream_u32_bytes": stream_u32_bytes,
        "encoded_stream_u16_bytes": stream_u16_bytes if stream_u16_bytes is not None else "",
        "fit_seconds": round(fit_s, 3),
        "fit_peak_mb": round(fit_peak / (1024 * 1024), 3),
        "encode_peak_mb": round(enc_peak / (1024 * 1024), 3),
        "enc_mean_mb_s": round(statistics.mean(enc_mbs), 2),
        "enc_sd_mb_s": round(statistics.stdev(enc_mbs), 2),
        "enc_median_mb_s": round(statistics.median(enc_mbs), 2),
        "enc_p95_s": round(p95(enc_times), 4),
        "dec_mean_mb_s": round(statistics.mean(dec_mbs), 2),
        "dec_sd_mb_s": round(statistics.stdev(dec_mbs), 2),
        "dec_median_mb_s": round(statistics.median(dec_mbs), 2),
        "dec_p95_s": round(p95(dec_times), 4),
    }
    rec_row = {
        "dataset": ds,
        "track": track,
        "arm": arm,
        "version": version,
        "docs_tested": len(test_docs),
        "exact_byte_sha256_hits": exact_byte_hits,
        "exact_byte_pct": round(100.0 * exact_byte_hits / len(test_docs), 2),
        "exact_str_hits": exact_str_hits,
        "exact_str_pct": round(100.0 * exact_str_hits / len(test_docs), 2),
        "decode_mode": dec_mode_lbl,
    }
    oov_row = {
        "dataset": ds,
        "track": track,
        "arm": arm,
        "version": version,
        "input_utf8_bytes": tot_bytes,
        "total_tokens": tot_toks,
        "oov_unk_count": oov_cnt,
        "oov_pct": round(100.0 * oov_cnt / tot_toks, 4),
        "fallback_token_count": fb_cnt,
        "fallback_pct": round(100.0 * fb_cnt / tot_toks, 2),
    }
    exp_row = {
        "exp_id": f"P8_{track}_{arm}_{ds}",
        "track": track,
        "arm": arm,
        "version": version,
        "dataset": ds,
        "dataset_sha256": ds_sha,
        "repeats": repeats,
        "warmup": 1,
        "status": "PASS",
    }
    print(
        f"[{ds:14s}] {arm:20s} | V={vocab_size:5d} | tok/B={bench_row['tokens_per_byte']:.4f} | "
        f"OOV={oov_row['oov_pct']:.2f}% | fb={oov_row['fallback_pct']:.1f}% | "
        f"byteRT={rec_row['exact_byte_pct']:.1f}% | enc={bench_row['enc_mean_mb_s']:.2f} MB/s | "
        f"dec={bench_row['dec_mean_mb_s']:.2f} MB/s | snap={snap_bytes//1024}KB"
    )
    return bench_row, rec_row, oov_row, exp_row


def get_snapshot_size(save_fn) -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "snap.json"
        save_fn(p)
        return p.stat().st_size


def main() -> None:
    tel_start = host_telemetry()
    print("HOST_START:", tel_start)

    bench_rows, rec_rows, oov_rows, exp_rows = [], [], [], []
    for ds in ("gsm8k_main", "cpython_stdlib", "mbpp_sanitized"):
        train_docs, _ = load_docs(ds, "train")
        test_docs, test_sha = load_docs(ds, "test")

        # --- TRACK A: RTF 0.2.1 -> 0.3.0 -> 0.4.0 ---
        def fit_rtf021(tr):
            t = RTF021(kind="atoms").fit_texts(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            return t, t.vocab_size, t.stoi["<unk>"], sz, set()

        def fit_rtf030_exact(tr):
            t = RTF030(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords=True).fit_texts(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            fb = {t.stoi[f"V:B_{b:02x}"] for b in range(256)}
            return t, t.vocab_size, t.stoi["<unk>"], sz, fb

        def fit_rtf040_exact(tr):
            t = RTF040(kind="atoms_v4", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords="fallback").fit_texts(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            fb = {t.stoi[f"V:B_{b:02x}"] for b in range(256)}
            return t, t.vocab_size, t.stoi["<unk>"], sz, fb

        def fit_rtf040_struct(tr):
            t = RTF040(kind="atoms_v4", min_freq=2, byte_fallback=True, preserve_whitespace=False, split_subwords="fallback").fit_texts(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            fb = {t.stoi[f"V:B_{b:02x}"] for b in range(256)}
            return t, t.vocab_size, t.stoi["<unk>"], sz, fb

        # --- TRACK B: NRTF 0.1.0 -> 0.2.0 -> 0.3.0 (NON-CANONICAL) ---
        def fit_nrtf010(tr):
            t = NRTF010(AwwTokenizerConfig()).fit(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            return t, t.vocab_size, 1, sz, set()

        def fit_nrtf020(tr):
            t = NRTF020(AwwTokenizerConfigV2(min_freq=2, max_vocab_size=8192)).fit(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            fb = {t._token_to_id[f"<0x{b:02x}>"] for b in range(256)}
            return t, t.vocab_size, 1, sz, fb

        def fit_nrtf030(tr):
            t = NRTF030(AwwTokenizerConfigV3(min_freq=2, max_vocab_size=8192)).fit(tr)
            sz = get_snapshot_size(lambda p: t.save(p))
            fb = {t._token_to_id[f"<0x{b:02x}>"] for b in range(256)}
            return t, t.vocab_size, 1, sz, fb

        variants = [
            ("TrackA_RTF", "RTF_0_2_1_orig", "0.2.1", fit_rtf021, lambda t, x: t.encode_text(x), None, lambda t, ids: " ".join(t.decode(ids)), False),
            ("TrackA_RTF", "RTF_0_3_0_exact", "0.3.0", fit_rtf030_exact, lambda t, x: t.encode_text(x), lambda t, ids: t.decode_source(ids).encode("utf-8"), None, True),
            ("TrackA_RTF", "RTF_0_4_0_struct_bf", "0.4.0", fit_rtf040_struct, lambda t, x: t.encode_text(x), None, lambda t, ids: " ".join(t.decode(ids)), False),
            ("TrackA_RTF", "RTF_0_4_0_exact", "0.4.0", fit_rtf040_exact, lambda t, x: t.encode_text(x), lambda t, ids: t.decode_bytes(ids), None, True),
            ("TrackB_NRTF", "NRTF_0_1_0_proto", "0.1.0_NON_CANON", fit_nrtf010, lambda t, x: t.encode(x), None, lambda t, ids: t.decode(ids), False),
            ("TrackB_NRTF", "NRTF_0_2_0_proto", "0.2.0_NON_CANON", fit_nrtf020, lambda t, x: t.encode(x), lambda t, ids: t.decode(ids).encode("utf-8"), None, True),
            ("TrackB_NRTF", "NRTF_0_3_0_proto", NRTF3_STATUS, fit_nrtf030, lambda t, x: t.encode(x), lambda t, ids: t.decode_bytes(ids), None, True),
        ]
        for trk, arm, ver, ffn, efn, draw, dsym, loss in variants:
            b, r, o, e = bench_variant(trk, arm, ver, ds, test_sha, train_docs, test_docs, ffn, efn, draw, dsym, loss)
            bench_rows.append(b); rec_rows.append(r); oov_rows.append(o); exp_rows.append(e)

    tel_end = host_telemetry()
    print("HOST_END:", tel_end)

    def write_csv(name: str, rows: list[dict]) -> None:
        p = P8 / name
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv("PHASE8_BENCHMARK_RESULTS.csv", bench_rows)
    write_csv("PHASE8_RECONSTRUCTION_RESULTS.csv", rec_rows)
    write_csv("PHASE8_OOV_RESULTS.csv", oov_rows)
    write_csv("PHASE8_EXPERIMENT_REGISTER.csv", exp_rows)

    (P8 / "results").mkdir(parents=True, exist_ok=True)
    (P8 / "results/phase8_benchmark_full.json").write_text(
        json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "host_start": tel_start, "host_end": tel_end, "benchmark": bench_rows, "reconstruction": rec_rows, "oov": oov_rows}, indent=2),
        encoding="utf-8",
    )
    print("PHASE8_BENCHMARK_COMPLETE")


if __name__ == "__main__":
    main()
