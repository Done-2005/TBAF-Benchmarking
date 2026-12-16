"""Latency, throughput, memory and input-length scaling benchmarks."""
from __future__ import annotations

import gc
import hashlib
import math
import statistics
import time
import tracemalloc
from typing import Any, Sequence

from tbaf_common.hashing import sha256_json
from tokenizer_adapters.base import TokenizerAdapter


def percentile(sorted_values: Sequence[int], p: float) -> int | None:
    """Nearest-rank percentile on a sorted sequence (no interpolation)."""
    n = len(sorted_values)
    if n == 0:
        return None
    if p <= 0:
        return int(sorted_values[0])
    index = max(0, math.ceil(p / 100.0 * n) - 1)
    return int(sorted_values[min(index, n - 1)])


def describe(samples: Sequence[int]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "mean_ns": None, "stdev_ns": None, "min_ns": None, "p50_ns": None, "p95_ns": None, "p99_ns": None, "max_ns": None}
    ordered = sorted(int(value) for value in samples)
    return {
        "n": len(ordered),
        "mean_ns": statistics.fmean(ordered),
        "stdev_ns": (statistics.stdev(ordered) if len(ordered) > 1 else None),
        "min_ns": ordered[0],
        "p50_ns": percentile(ordered, 50),
        "p95_ns": percentile(ordered, 95),
        "p99_ns": percentile(ordered, 99),
        "max_ns": ordered[-1],
    }


def _memory_probe(adapter: TokenizerAdapter, text: str) -> dict[str, Any]:
    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    ids = adapter.encode(text)
    peak_encode = tracemalloc.get_traced_memory()[1]
    del ids
    gc.collect()
    tracemalloc.reset_peak()
    ids = adapter.encode(text)
    decoded = adapter.decode(ids)
    peak_decode = tracemalloc.get_traced_memory()[1]
    del ids, decoded
    gc.collect()
    tracemalloc.stop()
    return {
        "method": "tracemalloc peak Python allocation during one full-split encode/decode; excludes interpreter baseline and untracked native allocations",
        "python_alloc_baseline_bytes": before,
        "encode_peak_bytes": peak_encode,
        "encode_plus_decode_peak_bytes": peak_decode,
        "note": "NOT process RSS",
    }


def benchmark_arm(
    adapter: TokenizerAdapter,
    documents: Sequence[str],
    *,
    runs: int,
    warmup_runs: int,
    scaling_lengths: Sequence[int],
    scaling_repeats: int,
    words_pool: Sequence[str],
) -> dict[str, Any]:
    encode_samples: list[int] = []
    decode_samples: list[int] = []
    total_samples: list[int] = []
    raw_rows: list[dict[str, Any]] = []

    # Warm-up (excluded from statistics).
    for _ in range(warmup_runs):
        for document in documents:
            ids = adapter.encode(document)
            adapter.decode(ids)

    total_source_bytes = sum(len(document.encode("utf-8")) for document in documents)
    total_tokens = 0
    total_encode_ns = 0
    total_decode_ns = 0

    for run_index in range(runs):
        for document_index, document in enumerate(documents):
            start = time.perf_counter_ns()
            ids = adapter.encode(document)
            after_encode = time.perf_counter_ns()
            decoded = adapter.decode(ids)
            after_decode = time.perf_counter_ns()
            encode_ns = after_encode - start
            decode_ns = after_decode - after_encode
            encode_samples.append(encode_ns)
            decode_samples.append(decode_ns)
            total_samples.append(after_decode - start)
            total_tokens += len(ids)
            total_encode_ns += encode_ns
            total_decode_ns += decode_ns
            raw_rows.append(
                {
                    "measurement": "document",
                    "run_index": run_index,
                    "sample_index": document_index,
                    "document_words": len(document.split()),
                    "source_bytes": len(document.encode("utf-8")),
                    "tokens": len(ids),
                    "encode_ns": encode_ns,
                    "decode_ns": decode_ns,
                    "decoded_characters": len(decoded),
                }
            )

    scaling: list[dict[str, Any]] = []
    for length in scaling_lengths:
        words = list(words_pool[:length])
        if len(words) < length:
            raise ValueError(f"not enough words for scaling length {length}: have {len(words)}")
        text = " ".join(words)
        for _ in range(2):
            adapter.decode(adapter.encode(text))
        encode_values: list[int] = []
        decode_values: list[int] = []
        tokens = 0
        for repeat in range(scaling_repeats):
            start = time.perf_counter_ns()
            ids = adapter.encode(text)
            after_encode = time.perf_counter_ns()
            decoded = adapter.decode(ids)
            after_decode = time.perf_counter_ns()
            encode_values.append(after_encode - start)
            decode_values.append(after_decode - after_encode)
            tokens = len(ids)
            raw_rows.append(
                {
                    "measurement": "scaling",
                    "run_index": repeat,
                    "sample_index": length,
                    "document_words": length,
                    "source_bytes": len(text.encode("utf-8")),
                    "tokens": len(ids),
                    "encode_ns": after_encode - start,
                    "decode_ns": after_decode - after_encode,
                    "decoded_characters": len(decoded),
                }
            )
        scaling.append(
            {
                "input_words": length,
                "source_bytes": len(text.encode("utf-8")),
                "tokens": tokens,
                "tokens_per_100_words": (100.0 * tokens / length),
                "encode": describe(encode_values),
                "decode": describe(decode_values),
            }
        )

    deterministic_hashes = []
    for _ in range(3):
        deterministic_hashes.append(sha256_json(adapter.encode(" ".join(words_pool[:64]))))
    determinism = {
        "repeats": 3,
        "hashes": deterministic_hashes,
        "identical": len(set(deterministic_hashes)) == 1,
    }

    full_text = " ".join(documents)
    memory = _memory_probe(adapter, full_text)

    encode_stats = describe(encode_samples)
    decode_stats = describe(decode_samples)
    return {
        "documents_per_run": len(documents),
        "runs": runs,
        "warmup_runs": warmup_runs,
        "samples": {"encode": len(encode_samples), "decode": len(decode_samples), "total": len(total_samples)},
        "latency": {
            "encode": encode_stats,
            "decode": decode_stats,
            "total": describe(total_samples),
        },
        "throughput": {
            "encode_bytes_per_second": (total_source_bytes * runs / (total_encode_ns / 1e9)) if total_encode_ns else None,
            "decode_bytes_per_second": (total_source_bytes * runs / (total_decode_ns / 1e9)) if total_decode_ns else None,
            "encode_tokens_per_second": (total_tokens / (total_encode_ns / 1e9)) if total_encode_ns else None,
            "documents_per_second_encode": (len(documents) * runs / (total_encode_ns / 1e9)) if total_encode_ns else None,
        },
        "totals": {
            "tokens_all_samples": total_tokens,
            "source_bytes_per_run": total_source_bytes,
            "encode_seconds_all_samples": total_encode_ns / 1e9,
            "decode_seconds_all_samples": total_decode_ns / 1e9,
        },
        "memory": memory,
        "scaling": scaling,
        "determinism_within_process": determinism,
        "raw_rows": raw_rows,
        "methodology": {
            "timer": "time.perf_counter_ns",
            "unit": "one fixed-window document",
            "warmup_excluded": True,
            "garbage_collection": "left enabled during timed measurements; gc.collect() only around the memory probe",
            "percentiles": "nearest-rank on sorted samples; p95/p99 index ceil(n*p)-1",
            "threading": "single process; library thread counts not forced",
        },
    }
