#!/usr/bin/env python3
"""Static check that the data embedded in the Goose training programs equals
the recorded dataset JSON files.

The training programs read no files: they embed the split arrays as Goose
functions (`tr_n/tr_total/tr_off/tr_len/tr_tok`, and `va_*`, `te_*`). The
dataset JSON files are the provenance record. Nothing in the Stage D evidence
records that these two representations were ever compared. This script does
that comparison read-only.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
OUT = Path(__file__).resolve().parent.parent / "results" / "embedded_dataset_consistency.json"

SPLITS = {"train": "tr", "val": "va", "test": "te"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _function_body(src: str, fn: str) -> str:
    """Slice from `fn <name>(` to the next top-level `fn ` (functions end with
    `return ...; }` on the final data line, so matching a lone `}` is unreliable)."""
    m = re.search(r"fn " + re.escape(fn) + r"\(i:i64\)", src)
    if not m:
        raise ValueError(f"function {fn} not found")
    start = m.start()
    nxt = re.search(r"\nfn ", src[m.end():])
    end = m.end() + nxt.start() if nxt else len(src)
    return src[start:end]


def extract_pushes(src: str, fn: str) -> list[int]:
    return [int(x) for x in re.findall(r"a\.push\((-?\d+)\)", _function_body(src, fn))]


def extract_return(src: str, fn: str) -> int:
    m = re.search(r"fn " + re.escape(fn) + r"\(\)[^\n]*\{ return (\d+); \}", src)
    if not m:
        raise ValueError(f"function {fn} not found or not a constant return")
    return int(m.group(1))


def expected_from_json(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    seqs = d["seqs"]
    lengths = [len(s) for s in seqs]
    tokens = [t for s in seqs for t in s]
    starts = []
    acc = 0
    for ln in lengths:
        starts.append(acc)
        acc += ln
    return {
        "n": len(seqs),
        "total": len(tokens),
        "lengths": lengths,
        "tokens": tokens,
        "starts": starts,
        "vocab_size": d.get("vocab_size"),
        "tokenizer": d.get("tokenizer"),
        "sha256": sha(path),
    }


def compare(pipe: str, split: str, src: str) -> dict:
    prefix = SPLITS[split]
    exp = expected_from_json(STAGE_D / "datasets" / f"{pipe}_{split}.json")

    n = extract_return(src, f"{prefix}_n")
    total = extract_return(src, f"{prefix}_total")
    lengths = extract_pushes(src, f"{prefix}_len")
    tokens = extract_pushes(src, f"{prefix}_tok")
    offs = extract_pushes(src, f"{prefix}_off")

    starts = exp["starts"]
    if len(offs) == exp["n"]:
        offs_mode = "n_starts"
        offs_ok = offs == starts
    elif len(offs) == exp["n"] + 1:
        offs_mode = "n_plus_one_including_total"
        offs_ok = offs == starts + [exp["total"]]
    else:
        offs_mode = f"unexpected_length_{len(offs)}"
        offs_ok = False

    result = {
        "pipeline": pipe,
        "split": split,
        "dataset_path": str(STAGE_D / "datasets" / f"{pipe}_{split}.json"),
        "dataset_sha256": exp["sha256"],
        "dataset_tokenizer": exp["tokenizer"],
        "dataset_vocab_size": exp["vocab_size"],
        "embedded": {
            "n": n,
            "total": total,
            "len_count": len(lengths),
            "tok_count": len(tokens),
            "off_count": len(offs),
            "off_mode": offs_mode,
        },
        "match": {
            "n": n == exp["n"],
            "total": total == exp["total"],
            "lengths": lengths == exp["lengths"],
            "tokens": tokens == exp["tokens"],
            "offsets": offs_ok,
        },
    }
    result["all_match"] = all(result["match"].values())
    if not result["all_match"]:
        # Record a bounded diff, not the whole array.
        diffs = []
        if lengths != exp["lengths"]:
            for i, (a, b) in enumerate(zip(lengths, exp["lengths"])):
                if a != b:
                    diffs.append({"field": "lengths", "index": i, "embedded": a, "json": b})
                    if len(diffs) >= 10:
                        break
        if tokens != exp["tokens"]:
            for i, (a, b) in enumerate(zip(tokens, exp["tokens"])):
                if a != b:
                    diffs.append({"field": "tokens", "index": i, "embedded": a, "json": b})
                    if len(diffs) >= 20:
                        break
        result["diff_sample"] = diffs
    return result


def main() -> int:
    report = {
        "schema": "phase10.d_pilot_readiness_closure.embedded_dataset_consistency.v1",
        "note": "Read-only static comparison; the Goose programs embed dataset arrays and read no files.",
        "programs": {},
        "all_match": True,
    }
    for pipe in ("nrtf", "rtf"):
        src_path = STAGE_D / "logs" / f"train_{pipe}" / "train.goose"
        src = src_path.read_text(encoding="utf-8")
        entry = {
            "program_path": str(src_path),
            "program_sha256": sha(src_path),
            "splits": {},
        }
        for split in SPLITS:
            r = compare(pipe, split, src)
            entry["splits"][split] = r
            report["all_match"] = report["all_match"] and r["all_match"]
        report["programs"][pipe] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for pipe, entry in report["programs"].items():
        for split, r in entry["splits"].items():
            print(f"{pipe:5s} {split:5s} n={r['embedded']['n']:3d} tok={r['embedded']['tok_count']:4d} "
                  f"off={r['embedded']['off_count']:4d} match={r['all_match']}")
    print("ALL_MATCH", report["all_match"])
    return 0 if report["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
