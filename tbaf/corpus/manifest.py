"""Build the corpus manifest.

The manifest is a pure description of the measured corpus. It records
SHA-256 for every split, rights/provenance, domain labels, split statistics and
cross-split vocabulary overlap. It performs no tokenization and makes no
modelling claim.
"""
from __future__ import annotations

import collections
import statistics
from pathlib import Path
from typing import Any

from tbaf_common.context import Context
from tbaf_common.hashing import sha256_file
from tbaf_common.jsonio import read_json


def _is_control(character: str) -> bool:
    return ord(character) < 32 and character not in "\n\t\r"


def split_statistics(text: str) -> dict[str, Any]:
    words = text.split()
    word_lengths = [len(word) for word in words]
    characters = list(text)
    non_ascii = [character for character in characters if ord(character) > 127]
    control = [character for character in characters if _is_control(character)]
    distinct = collections.Counter(characters)
    return {
        "characters": len(text),
        "bytes_utf8": len(text.encode("utf-8")),
        "words": len(words),
        "unique_words": len(set(words)),
        "lines": text.count("\n") + (0 if text.endswith("\n") or not text else 1),
        "distinct_characters": len(distinct),
        "non_ascii_characters": len(non_ascii),
        "distinct_non_ascii_characters": len(set(non_ascii)),
        "control_characters": len(control),
        "empty": len(text) == 0,
        "word_length": {
            "mean": (statistics.fmean(word_lengths) if word_lengths else None),
            "min": (min(word_lengths) if word_lengths else None),
            "max": (max(word_lengths) if word_lengths else None),
            "n": len(word_lengths),
        },
        "top_characters": [
            {"character": character, "count": count}
            for character, count in distinct.most_common(12)
        ],
    }


def _cross_split_overlap(texts: dict[str, str]) -> dict[str, Any]:
    vocabularies = {name: set(text.split()) for name, text in texts.items()}
    tokens = {name: text.split() for name, text in texts.items()}
    result: dict[str, Any] = {}
    train = vocabularies.get("train", set())
    for name in ("validation", "test"):
        if name not in vocabularies:
            continue
        vocabulary = vocabularies[name]
        unseen_types = vocabulary - train
        unseen_tokens = sum(1 for token in tokens[name] if token not in train)
        result[name] = {
            "types": len(vocabulary),
            "types_unseen_in_train": len(unseen_types),
            "type_oov_rate_vs_train": (len(unseen_types) / len(vocabulary) if vocabulary else 0.0),
            "tokens": len(tokens[name]),
            "tokens_unseen_in_train": unseen_tokens,
            "token_oov_rate_vs_train": (unseen_tokens / len(tokens[name]) if tokens[name] else 0.0),
            "jaccard_vs_train": (
                len(vocabulary & train) / len(vocabulary | train) if (vocabulary | train) else 0.0
            ),
        }
    return result


def _verify_upstream(ctx: Context, provenance: dict[str, Any]) -> dict[str, Any]:
    rel = provenance.get("upstream_split_manifest_relative_to_workspace")
    if not rel:
        return {"status": "NOT VERIFIED", "reason": "no upstream split manifest declared"}
    path = ctx.workspace_root / rel
    if not path.exists():
        return {"status": "NOT VERIFIED", "reason": f"upstream split manifest missing: {path}"}
    record: dict[str, Any] = {
        "status": "checked",
        "path": rel,
        "sha256": sha256_file(path),
        "splits": {},
    }
    try:
        upstream = read_json(path)
    except Exception as exc:  # noqa: BLE001 - recorded, not suppressed
        record["status"] = "NOT VERIFIED"
        record["reason"] = f"{type(exc).__name__}: {exc}"
        return record
    record["upstream_raw_sha256"] = upstream.get("raw_sha256")
    record["upstream_processed_corpus_sha256"] = upstream.get("processed_corpus_sha256")
    for split, item in (upstream.get("splits") or {}).items():
        record["splits"][split] = {
            "upstream_path": item.get("path"),
            "upstream_sha256": item.get("sha256"),
            "upstream_words": item.get("words"),
            "upstream_characters": item.get("characters"),
        }
    expected_raw = provenance.get("upstream_raw_sha256")
    record["raw_hash_matches_declared"] = (
        None if expected_raw is None else record.get("upstream_raw_sha256") == expected_raw
    )
    return record


def build_corpus_manifest(ctx: Context) -> dict[str, Any]:
    corpus = ctx.config["corpus"]
    data_root = ctx.project_path(corpus["root"])
    texts: dict[str, str] = {}
    files: dict[str, dict[str, Any]] = {}
    split_records: dict[str, dict[str, Any]] = {}

    for split, filename in corpus["splits"].items():
        path = data_root / filename
        if not path.exists():
            raise FileNotFoundError(f"declared corpus split missing: {path}")
        text = path.read_text(encoding="utf-8")
        texts[split] = text
        files[split] = {
            "path": f"{corpus['root']}/{filename}",
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        split_records[split] = {
            "file": files[split],
            "language": corpus["language"],
            "domain_labels": list(corpus["domain_labels"]),
            "normalization": corpus["preparation"]["normalization"],
            "statistics": split_statistics(text),
        }

    overlap = _cross_split_overlap(texts)
    for split, record in split_records.items():
        if split in overlap:
            record["overlap_vs_train"] = overlap[split]

    excluded = []
    for candidate in corpus.get("excluded_candidates", []):
        rel = candidate["root_relative_to_workspace"]
        root = ctx.workspace_root / rel
        entry: dict[str, Any] = {
            "path": rel,
            "reason": candidate["reason"],
            "status": candidate["status"],
            "exists": root.exists(),
            "files": [],
        }
        if root.is_dir():
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                entry["files"].append(
                    {
                        "path": path.relative_to(ctx.workspace_root).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
        elif root.is_file():
            entry["files"].append(
                {
                    "path": rel,
                    "bytes": root.stat().st_size,
                    "sha256": sha256_file(root),
                }
            )
        excluded.append(entry)

    total_words = sum(record["statistics"]["words"] for record in split_records.values())
    total_characters = sum(record["statistics"]["characters"] for record in split_records.values())

    warnings = [
        "Single domain only; cross-domain generalisation cannot be measured from this corpus.",
        "Corpus is small (12,000 words upstream); estimates are descriptive, not population-level inference.",
        "Word counts use Python str.split() after the declared whitespace normalisation.",
        "Fit and evaluation splits derive from one public-domain literary source.",
    ]

    return {
        "schema": "tbaf.corpus_manifest.v1",
        "status": "COMPLETE",
        "dataset_id": corpus["dataset_id"],
        "description": "TinyShakespeare experiment subset used by the Phase 5 prototype, copied byte-for-byte into TBAF.",
        "language": corpus["language"],
        "domain_labels": list(corpus["domain_labels"]),
        "provenance": corpus["provenance"],
        "preparation": corpus["preparation"],
        "upstream_verification": _verify_upstream(ctx, corpus["provenance"]),
        "splits": split_records,
        "files": files,
        "aggregate": {
            "splits": len(split_records),
            "words": total_words,
            "characters": total_characters,
            "bytes_utf8": sum(record["file"]["bytes"] for record in split_records.values()),
        },
        "excluded_candidates": excluded,
        "warnings": warnings,
        "notes": [
            "No dataset was modified; the split files are byte-identical copies of the prototype's processed splits.",
            "Domain labels describe the source; they are not inferred by a classifier.",
        ],
    }


def corpus_statistics(ctx: Context) -> dict[str, Any]:
    manifest = build_corpus_manifest(ctx)
    return {
        "dataset_id": manifest["dataset_id"],
        "splits": {
            name: record["statistics"] for name, record in manifest["splits"].items()
        },
        "overlap": {
            name: record.get("overlap_vs_train")
            for name, record in manifest["splits"].items()
            if record.get("overlap_vs_train") is not None
        },
    }
