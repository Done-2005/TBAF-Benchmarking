#!/usr/bin/env python3
"""End-to-end data lineage audit (read-only).

Chain under test:

  corpus.json (text + id)
    -> split_manifest.json (doc-id lists per split)
    -> interchange/{nrtf,rtf}_encoded.json (text_hash + token ids per doc)
    -> datasets/{pipeline}_{split}.json (seqs in manifest order)
    -> embedded arrays in logs/train_{pipeline}/train.goose (tr/va/te_*)

For every document in every split it checks:
  * corpus text sha256 == interchange text_hash
  * dataset seq[doc] == interchange ids[doc]
  * embedded arrays == dataset JSON arrays
and for RTF additionally that the historical and Cycle 2 revalidated
interchanges carry identical ids for every document.

No file is modified. Writes results/data_lineage.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_embedded_dataset import extract_pushes, extract_return  # noqa: E402

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
OUT = HERE.parent / "results" / "data_lineage.json"
SPLITS = ("train", "val", "test")
PREFIX = {"train": "tr", "val": "va", "test": "te"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    corpus = load(STAGE_D / "datasets" / "corpus.json")
    manifest = load(EV / "phase9" / "stage_d_completion" / "datasets" / "split_manifest.json")
    text_by_id = {d["id"]: d["text"] for d in corpus["docs"]}

    inter = {
        "nrtf": load(STAGE_D / "interchange" / "nrtf_encoded.json"),
        "rtf_historical": load(STAGE_D / "interchange" / "rtf_encoded.json"),
        "rtf_cycle2": load(EV / "phase9" / "stage_d_completion" / "results" / "cycle2" /
                           "rtf_revalidation" / "rtf_interchange_cycle2.json"),
    }
    ids = {k: {r["id"]: r["ids"] for r in v["encoded"]} for k, v in inter.items()}
    hashes = {k: {r["id"]: r["text_hash"] for r in v["encoded"]} for k, v in inter.items()}

    inter_paths = {
        "nrtf": STAGE_D / "interchange" / "nrtf_encoded.json",
        "rtf_historical": STAGE_D / "interchange" / "rtf_encoded.json",
        "rtf_cycle2": EV / "phase9" / "stage_d_completion" / "results" / "cycle2" /
                      "rtf_revalidation" / "rtf_interchange_cycle2.json",
    }

    report = {
        "schema": "phase10.d_pilot_readiness_closure.data_lineage.v1",
        "mode": "READ_ONLY",
        "inputs": {
            "corpus": {"path": str(STAGE_D / "datasets" / "corpus.json"),
                       "sha256": sha(STAGE_D / "datasets" / "corpus.json"),
                       "docs": len(corpus["docs"])},
            "split_manifest": {"path": str(EV / "phase9" / "stage_d_completion" / "datasets" / "split_manifest.json"),
                               "sha256": sha(EV / "phase9" / "stage_d_completion" / "datasets" / "split_manifest.json")},
            "interchange": {k: {"path": str(p), "sha256": sha(p)} for k, p in inter_paths.items()},
        },
        "rtf_interchanges_token_identical": all(
            ids["rtf_historical"].get(doc) == ids["rtf_cycle2"].get(doc) for doc in ids["rtf_historical"]
        ) and set(ids["rtf_historical"]) == set(ids["rtf_cycle2"]),
        "pipelines": {},
        "all_checks_pass": True,
    }

    for pipe, inter_keys in (("nrtf", ["nrtf"]), ("rtf", ["rtf_historical", "rtf_cycle2"])):
        prog = STAGE_D / "logs" / f"train_{pipe}" / "train.goose"
        src = prog.read_text(encoding="utf-8")
        entry = {"program": str(prog), "program_sha256": sha(prog), "splits": {}}
        for split in SPLITS:
            doc_ids = manifest["doc_ids"][split]
            ds_path = STAGE_D / "datasets" / f"{pipe}_{split}.json"
            ds = load(ds_path)
            seqs = ds["seqs"]

            text_hash_ok = all(
                hashes[k].get(doc) == hashlib.sha256(text_by_id[doc].encode("utf-8")).hexdigest()
                for k in inter_keys for doc in doc_ids
            )
            dataset_ok = all(
                ids[k].get(doc) == seq
                for k in inter_keys for doc, seq in zip(doc_ids, seqs)
            )

            pre = PREFIX[split]
            embedded = {
                "n": extract_return(src, f"{pre}_n"),
                "total": extract_return(src, f"{pre}_total"),
                "lengths": extract_pushes(src, f"{pre}_len"),
                "tokens": extract_pushes(src, f"{pre}_tok"),
                "offsets": extract_pushes(src, f"{pre}_off"),
            }
            lengths = [len(s) for s in seqs]
            tokens = [t for s in seqs for t in s]
            starts, acc = [], 0
            for n in lengths:
                starts.append(acc)
                acc += n
            embedded_ok = (
                embedded["n"] == len(seqs)
                and embedded["total"] == len(tokens)
                and embedded["lengths"] == lengths
                and embedded["tokens"] == tokens
                and embedded["offsets"] == starts
            )

            r = {
                "dataset": str(ds_path), "dataset_sha256": sha(ds_path),
                "documents": len(doc_ids), "sequences": len(seqs),
                "tokens": len(tokens),
                "corpus_text_hash_matches_interchange": text_hash_ok,
                "dataset_seqs_equal_interchange_ids": dataset_ok,
                "embedded_equals_dataset": embedded_ok,
                "embedded_n": embedded["n"], "embedded_total": embedded["total"],
            }
            r["all_ok"] = text_hash_ok and dataset_ok and embedded_ok
            entry["splits"][split] = r
            report["all_checks_pass"] = report["all_checks_pass"] and r["all_ok"]
        report["pipelines"][pipe] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("rtf historical vs cycle2 token-identical:", report["rtf_interchanges_token_identical"])
    for pipe, e in report["pipelines"].items():
        for split, r in e["splits"].items():
            print(f"{pipe:4s} {split:5s} docs={r['documents']:3d} tokens={r['tokens']:4d} "
                  f"text_hash={r['corpus_text_hash_matches_interchange']} "
                  f"dataset={r['dataset_seqs_equal_interchange_ids']} embedded={r['embedded_equals_dataset']}")
    print("ALL_LINEAGE_OK", report["all_checks_pass"])
    return 0 if report["all_checks_pass"] and report["rtf_interchanges_token_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
