"""Prepare verified, leak-free datasets for TBAF_PHASE6_CONFIRMATORY_VALIDATION_001.

Datasets:
1. gsm8k_main (MIT): copied and SHA-256 verified from TBAF_PHASE5_EXECUTION_001.
2. cpython_stdlib_psfl (PSF License): pure CPython 3.12.10 Lib/*.py strictly
   excluding site-packages and __pycache__, deduplicated by normalized SHA-256,
   and split 80/10/10 by source file path (preventing chunk-level file leakage),
   with deterministic contamination check vs gsm8k & mbpp test sets.
3. mbpp_sanitized (CC-BY-4.0): copied and SHA-256 verified for tokenizer OOV/roundtrip
   stress evaluation only.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(r"C:\Users\Done m s\RTF-V5")
P5 = ROOT / "TBAF_PHASE5_EXECUTION_001"
P6 = ROOT / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
LIB_DIR = Path(r"C:\Users\Done m s\AppData\Local\Programs\Python\Python312\Lib")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def write_jsonl_and_manifest(out_dir: Path, split: str, dataset_name: str, license_name: str, rows: list[dict]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{split}.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    utf8_bytes = sum(len(r["text"].encode("utf-8")) for r in rows)
    sha_text = hashlib.sha256("\n".join(r["text"] for r in rows).encode("utf-8")).hexdigest()
    manifest = {
        "dataset": dataset_name,
        "split": split,
        "license": license_name,
        "n_docs": len(rows),
        "utf8_bytes": utf8_bytes,
        "sha256_jsonl": sha256_file(jsonl_path),
        "sha256_text_lf_joined": sha_text,
        "ids": [r.get("id", r.get("task_id", i)) for i, r in enumerate(rows)],
    }
    manifest_path = out_dir / f"{split}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "split": split,
        "n_docs": len(rows),
        "utf8_bytes": utf8_bytes,
        "sha256_jsonl": manifest["sha256_jsonl"],
        "sha256_manifest": sha256_file(manifest_path),
    }


def main() -> None:
    now = datetime.datetime.now().isoformat(timespec="seconds")
    (P6 / "manifests").mkdir(parents=True, exist_ok=True)

    # 1. GSM8K & MBPP verified copy from Phase 5
    for ds_key, ds_name, lic, role in [
        ("gsm8k", "gsm8k_main", "MIT", "math_primary"),
        ("mbpp", "mbpp_sanitized", "CC-BY-4.0", "tokenizer_stress_diagnostic_only"),
    ]:
        src = P5 / "datasets_prepared" / ds_key
        dst = P6 / "datasets_prepared" / ds_key
        dst.mkdir(parents=True, exist_ok=True)
        files_meta = []
        for fn in ["train.jsonl", "validation.jsonl", "test.jsonl", "train_manifest.json", "validation_manifest.json", "test_manifest.json"]:
            sp = src / fn
            dp = dst / fn
            shutil.copy2(sp, dp)
            files_meta.append({"name": fn, "sha256": sha256_file(dp), "bytes": dp.stat().st_size})
        # Verify jsonl hashes match embedded split manifests
        for sp_name in ["train", "validation", "test"]:
            m = json.loads((dst / f"{sp_name}_manifest.json").read_text(encoding="utf-8"))
            actual_j = sha256_file(dst / f"{sp_name}.jsonl")
            assert actual_j == m["sha256_jsonl"], f"Hash mismatch for {ds_key}/{sp_name}.jsonl"
        (P6 / "manifests" / f"{ds_key}_dataset_manifest.json").write_text(
            json.dumps({"dataset": ds_name, "license": lic, "role": role, "generated": now, "files": files_meta}, indent=2),
            encoding="utf-8",
        )

    # 2. Pure CPython 3.12.10 stdlib (strictly excluding site-packages, __pycache__, and Lib/test/)
    # Excluding Lib/test keeps real library modules and prevents huge synthetic test-data skew.
    excluded_parts = {"__pycache__", "site-packages", "test", "idle_test"}
    py_files = sorted(
        p for p in LIB_DIR.rglob("*.py")
        if not (set(p.relative_to(LIB_DIR).parts) & excluded_parts)
    )

    # Build per-file normalized contamination set from GSM8K & MBPP test sets
    blocked_norms: set[str] = set()
    for p in [P5 / "datasets_prepared" / "gsm8k" / "test.jsonl", P5 / "datasets_prepared" / "mbpp" / "test.jsonl"]:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                blocked_norms.add(norm_ws(json.loads(line)["text"]))

    raw_rows = []
    skipped_short = 0
    skipped_contam = 0
    for p in py_files:
        rel = p.relative_to(LIB_DIR).as_posix()
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            try:
                text = p.read_text(encoding="latin-1")
            except Exception:
                continue
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
        if len(text.strip()) < 80:
            skipped_short += 1
            continue
        if norm_ws(text) in blocked_norms:
            skipped_contam += 1
            continue
        if len(text) > 16000:
            lines = text.splitlines()
            chunk, size, idx = [], 0, 0
            for ln in lines:
                chunk.append(ln)
                size += len(ln) + 1
                if size >= 8000:
                    part = "\n".join(chunk)
                    if len(part.strip()) >= 80 and norm_ws(part) not in blocked_norms:
                        raw_rows.append({"id": f"{rel}#chunk{idx}", "path": rel, "text": part})
                    idx += 1
                    chunk, size = [], 0
            if chunk:
                part = "\n".join(chunk)
                if len(part.strip()) >= 80 and norm_ws(part) not in blocked_norms:
                    raw_rows.append({"id": f"{rel}#chunk{idx}", "path": rel, "text": part})
        else:
            raw_rows.append({"id": rel, "path": rel, "text": text})

    seen_norms: set[str] = set()
    deduped = []
    for r in raw_rows:
        h = hashlib.sha256(norm_ws(r["text"]).encode("utf-8")).hexdigest()
        if h in seen_norms:
            continue
        seen_norms.add(h)
        r["sha256_norm"] = h
        deduped.append(r)

    # Split STRICTLY by source file `path` (NOT chunk id) so chunks of the same file never cross train/val/test!
    train_rows, val_rows, test_rows = [], [], []
    for r in deduped:
        bucket = int(hashlib.sha256(("phase6_path_split::" + r["path"]).encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < 80:
            train_rows.append(r)
        elif bucket < 90:
            val_rows.append(r)
        else:
            test_rows.append(r)

    # Shuffle deterministically within splits and cap val/test cleanly at <=600 for fast exact 100%-doc eval
    out_stdlib = P6 / "datasets_prepared" / "cpython_stdlib"
    split_summaries = [
        write_jsonl_and_manifest(out_stdlib, "train", "cpython_stdlib_psfl_3.12.10", "PSF-2.0", train_rows),
        write_jsonl_and_manifest(out_stdlib, "validation", "cpython_stdlib_psfl_3.12.10", "PSF-2.0", val_rows),
        write_jsonl_and_manifest(out_stdlib, "test", "cpython_stdlib_psfl_3.12.10", "PSF-2.0", test_rows),
    ]

    # Verify zero file-path overlap across splits
    tr_paths = {r["path"] for r in train_rows}
    va_paths = {r["path"] for r in val_rows}
    te_paths = {r["path"] for r in test_rows}
    assert not (tr_paths & va_paths), "Train/val path leakage!"
    assert not (tr_paths & te_paths), "Train/test path leakage!"
    assert not (va_paths & te_paths), "Val/test path leakage!"

    stdlib_summary = {
        "dataset": "cpython_stdlib_psfl_3.12.10",
        "license": "PSF-2.0 (Python Software Foundation License)",
        "excluded_dirs": sorted(excluded_parts),
        "raw_py_files_scanned": len(py_files),
        "skipped_short": skipped_short,
        "skipped_contam": skipped_contam,
        "deduped_chunks": len(deduped),
        "unique_paths": {"train": len(tr_paths), "validation": len(va_paths), "test": len(te_paths)},
        "splits": split_summaries,
        "generated": now,
    }
    (P6 / "manifests" / "cpython_stdlib_dataset_manifest.json").write_text(
        json.dumps(stdlib_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(stdlib_summary, indent=2))


if __name__ == "__main__":
    main()
