#!/usr/bin/env python3
"""Independent reimplementation of the Goose seed-42..46 initializer.

Source of truth: `phase9/stage_d/logs/train_{nrtf,rtf}/train.goose`:
  :708-728  fill_seeded() and the per-region seed offsets
  :717-728  fill_seeded(p, off, n, seed+1..seed+9, 0.1)
  :719/724/727  LayerNorm gammas = 1.0; all other non-filled slots stay 0.0
  :120-127  identical LCG used by t_seeded()

This produces pre-registered initialization canaries and a vector fingerprint
that a future *authorized* init-only probe can be checked against. It does not
execute Goose and changes nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "seed_init_prediction.json"

# Region layout copied from tf_init_params (:684-730), vocab=37, seq=48,
# d_model=16, n_heads=2, d_ff=32, block=1.
REGIONS = [
    ("tok", 0, 37 * 16, 1, "lcg"),
    ("pos", 592, 48 * 16, 2, "lcg"),
    ("ln1g", 1360, 16, None, 1.0),
    ("ln1b", 1376, 16, None, 0.0),
    ("wq", 1392, 16 * 16, 3, "lcg"),
    ("bq", 1648, 16, None, 0.0),
    ("wk", 1664, 16 * 16, 4, "lcg"),
    ("bk", 1920, 16, None, 0.0),
    ("wv", 1936, 16 * 16, 5, "lcg"),
    ("bv", 2192, 16, None, 0.0),
    ("wo", 2208, 16 * 16, 6, "lcg"),
    ("bo", 2464, 16, None, 0.0),
    ("ln2g", 2480, 16, None, 1.0),
    ("ln2b", 2496, 16, None, 0.0),
    ("w1", 2512, 32 * 16, 7, "lcg"),
    ("b1", 3024, 32, None, 0.0),
    ("w2", 3056, 16 * 32, 8, "lcg"),
    ("b2", 3568, 16, None, 0.0),
    ("lnfg", 3584, 16, None, 1.0),
    ("lnfb", 3600, 16, None, 0.0),
    ("wvocab", 3616, 37 * 16, 9, "lcg"),
    ("bvocab", 4208, 37, None, 0.0),
]


def lcg_values(seed: int, n: int) -> list[float]:
    st = seed
    if st == 0:
        st = 1234567
    out = []
    for _ in range(n):
        st = (st * 1103515245 + 12345) % 2147483648
        if st < 0:
            st = -st
        u = float(st) / 2147483648.0
        out.append((u * 2.0 - 1.0) * 0.1)
    return out


def init_vector(seed: int) -> list[float]:
    vec = [0.0] * 4245
    for _name, off, n, seed_off, kind in REGIONS:
        if kind == "lcg":
            vals = lcg_values(seed + seed_off, n)
            for i, v in enumerate(vals):
                vec[off + i] = v
        else:
            for i in range(n):
                vec[off + i] = kind
    return vec


def fingerprint(vec: list[float]) -> str:
    text = ",".join(format(x, ".17g") for x in vec)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def main() -> int:
    canary_idx = [0, 591, 592, 1359, 1360, 1376, 1392, 1648, 1920, 3616, 4208, 4244]
    report = {
        "schema": "phase10.d_pilot_readiness_closure.seed_init_prediction.v1",
        "source": "phase9/stage_d/logs/train_nrtf/train.goose:117-127,684-730",
        "formula": "st=(st*1103515245+12345)%2147483648; if st<0 st=-st; u=st/2147483648.0; v=(u*2.0-1.0)*0.1",
        "fingerprint_method": "sha256 of ','.join(format(v,'.17g')) over the 4245-element vector",
        "layout": [{"region": r, "offset": o, "n": n} for r, o, n, _s, _k in REGIONS],
        "total": 4245,
        "seeds": {},
    }
    for seed in (42, 43, 44, 45, 46):
        vec = init_vector(seed)
        report["seeds"][str(seed)] = {
            "vector_fingerprint_sha256": fingerprint(vec),
            "canaries": {f"p.{i}": format(vec[i], ".17g") for i in canary_idx},
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for seed, d in report["seeds"].items():
        print(seed, d["vector_fingerprint_sha256"], "p.0=", d["canaries"]["p.0"],
              "p.3616=", d["canaries"]["p.3616"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
