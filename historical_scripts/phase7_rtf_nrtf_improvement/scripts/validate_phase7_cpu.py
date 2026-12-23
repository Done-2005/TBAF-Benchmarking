"""Controlled Before-and-After CPU Validation for Phase 7 Improvements.

Compares on identical GSM8K, CPython Stdlib, and MBPP splits:
- Track A: RTF 0.2.1 (atoms) vs RTF 0.3.0 (atoms_v3 min_freq=2 byte-fallback; both ws-off & ws-exact)
- Track B: NRTF 0.1.0 (legacy clean-room) vs NRTF 0.2.0 (NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0 min_freq=2 exact byte-fallback)
Measures: tokens/byte, vocab size, OOV%, exact raw & structured round-trip%, vocab utilization%,
          singleton%, Renyi efficiency (alpha=2.5), fit peak memory, encode MB/s, decode MB/s.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"

sys.path.insert(0, str(WS / "packages/relational_token_framework/src"))
sys.path.insert(0, str(WS / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001/src"))
sys.path.insert(0, str(P7 / "packages/rtf_v0_3_0/src"))
sys.path.insert(0, str(P7 / "packages/nrtf_v0_2_0/src"))

from rtf.tokenizer import RTFTokenizer as RTF021  # noqa: E402
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer as NRTF010, AwwTokenizerConfig  # noqa: E402
from rtf_v3 import RTFTokenizerV3 as RTF030  # noqa: E402
from nrtf_v2 import AwwCleanroomTokenizerV2 as NRTF020, AwwTokenizerConfigV2  # noqa: E402


def load_docs(ds_dir: Path, split: str) -> list[str]:
    return [json.loads(l)["text"] for l in (ds_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def renyi_and_util(seqs: list[list[int]], vocab_size: int) -> dict:
    c: Counter = Counter()
    tot = 0
    for s in seqs:
        c.update(s)
        tot += len(s)
    alpha = 2.5
    sum_pa = sum((v / tot) ** alpha for v in c.values())
    renyi = (1.0 / (1.0 - alpha)) * math.log(sum_pa) if tot else 0.0
    sing = sum(1 for v in c.values() if v == 1)
    return {
        "vocab_utilization_pct": (len(c) / vocab_size) * 100.0 if vocab_size else 0.0,
        "singleton_pct_of_observed": (sing / len(c)) * 100.0 if c else 0.0,
        "renyi_efficiency_2_5": renyi / math.log(vocab_size) if vocab_size > 1 else 0.0,
    }


def eval_variant(name: str, track: str, fit_fn, enc_fn, dec_src_fn, unk_id: int, train_docs: list[str], test_docs: list[str]) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    tok, vsize = fit_fn(train_docs)
    fit_s = time.perf_counter() - t0
    _, fit_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Warmup + 5 timed repeats of encode & decode over test split
    test_bytes = sum(len(d.encode("utf-8")) for d in test_docs)
    seqs = enc_fn(tok, test_docs)
    _ = dec_src_fn(tok, seqs)

    enc_times = []
    for _ in range(5):
        a = time.perf_counter()
        seqs = enc_fn(tok, test_docs)
        enc_times.append((time.perf_counter() - a) * 1000.0)
    dec_times = []
    for _ in range(5):
        a = time.perf_counter()
        decs = dec_src_fn(tok, seqs)
        dec_times.append((time.perf_counter() - a) * 1000.0)

    tot_tok = sum(len(s) for s in seqs)
    unk_cnt = sum(s.count(unk_id) for s in seqs)
    exact_raw = sum(1 for d, r in zip(test_docs, decs) if d == r)
    ru = renyi_and_util(seqs, vsize)

    return {
        "track": track,
        "variant": name,
        "vocab_size": vsize,
        "fit_seconds": fit_s,
        "fit_peak_mb": fit_peak / (1024 * 1024),
        "tokens_per_utf8_byte": tot_tok / test_bytes,
        "oov_rate_pct": (unk_cnt / tot_tok) * 100.0 if tot_tok else 0.0,
        "exact_raw_roundtrip_pct": (exact_raw / len(test_docs)) * 100.0 if test_docs else 0.0,
        "vocab_utilization_pct": ru["vocab_utilization_pct"],
        "singleton_pct": ru["singleton_pct_of_observed"],
        "renyi_efficiency_2_5": ru["renyi_efficiency_2_5"],
        "encode_mb_s": (test_bytes / 1e6) / (statistics.mean(enc_times) / 1000.0),
        "decode_mb_s": (test_bytes / 1e6) / (statistics.mean(dec_times) / 1000.0),
    }


def main() -> None:
    datasets = {
        "gsm8k_main": P6 / "datasets_prepared/gsm8k",
        "cpython_stdlib": P6 / "datasets_prepared/cpython_stdlib",
        "mbpp_sanitized": P6 / "datasets_prepared/mbpp",
    }
    rows = []
    for ds_name, ds_dir in datasets.items():
        tr = load_docs(ds_dir, "train")
        te = load_docs(ds_dir, "test")

        # Track A: RTF 0.2.1 vs RTF 0.3.0
        rows.append({"dataset": ds_name, **eval_variant(
            "RTF_0_2_1_orig", "TrackA_RTF",
            lambda d: ((t := RTF021(kind="atoms").fit_texts(d)), t.vocab_size),
            lambda t, d: [t.encode_text(x) for x in d],
            lambda t, ss: [" ".join(t.decode(s)) for s in ss],
            1, tr, te,
        )})
        rows.append({"dataset": ds_name, **eval_variant(
            "RTF_0_3_0_struct_bf", "TrackA_RTF",
            lambda d: ((t := RTF030(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=False, split_subwords=True).fit_texts(d)), t.vocab_size),
            lambda t, d: t.encode_batch(d),
            lambda t, ss: t.decode_batch(ss),
            1, tr, te,
        )})
        rows.append({"dataset": ds_name, **eval_variant(
            "RTF_0_3_0_exact_ws", "TrackA_RTF",
            lambda d: ((t := RTF030(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords=True).fit_texts(d)), t.vocab_size),
            lambda t, d: t.encode_batch(d),
            lambda t, ss: t.decode_batch(ss),
            1, tr, te,
        )})

        # Track B: NRTF 0.1.0 vs NRTF 0.2.0 (NON-CANONICAL)
        rows.append({"dataset": ds_name, **eval_variant(
            "NRTF_0_1_0_orig_proto", "TrackB_NRTF",
            lambda d: ((t := NRTF010(AwwTokenizerConfig()).fit(d)), t.vocab_size),
            lambda t, d: [t.encode(x) for x in d],
            lambda t, ss: [t.decode(s) for s in ss],
            1, tr, te,
        )})
        rows.append({"dataset": ds_name, **eval_variant(
            "NRTF_0_2_0_exact_proto", "TrackB_NRTF",
            lambda d: ((t := NRTF020(AwwTokenizerConfigV2(min_freq=2, max_vocab_size=8192)).fit(d)), t.vocab_size),
            lambda t, d: t.encode_batch(d),
            lambda t, ss: t.decode_batch(ss),
            1, tr, te,
        )})

    out_dir = P7 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase7_cpu_before_after.json").write_text(
        json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "rows": rows}, indent=2),
        encoding="utf-8",
    )
    for track, fname in [("TrackA_RTF", "PHASE7_RTF_BASELINE_VS_IMPROVED.csv"), ("TrackB_NRTF", "PHASE7_NRTF_BASELINE_VS_IMPROVED.csv")]:
        sub = [r for r in rows if r["track"] == track]
        with (P7 / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sub[0].keys()))
            w.writeheader()
            w.writerows(sub)
    for r in rows:
        print(
            f"[{r['dataset']:14s}] {r['variant']:23s} | V={r['vocab_size']:6d} | tok/B={r['tokens_per_utf8_byte']:.4f} | "
            f"OOV={r['oov_rate_pct']:5.2f}% | rawRT={r['exact_raw_roundtrip_pct']:5.1f}% | "
            f"util={r['vocab_utilization_pct']:5.1f}% | Renyi={r['renyi_efficiency_2_5']:.3f} | "
            f"enc={r['encode_mb_s']:5.2f} MB/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
