#!/usr/bin/env python3
"""Read-only semantic-equivalence audit: historical vs Cycle 2 revalidated RTF interchange.

IR-C2-011 records that a read-only diff was never performed and that semantic
equivalence is NOT_VERIFIED. This script performs the *evidence* half of that
audit without changing any register status: it compares per-document
`text_hash`, token-id stream, token count, and decoded representation.

It does not approve anything. ODR-D-008 remains the owner's disposition.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
HIST = EV / "phase9" / "stage_d" / "interchange" / "rtf_encoded.json"
C2 = EV / "phase9" / "stage_d_completion" / "results" / "cycle2" / "rtf_revalidation" / "rtf_interchange_cycle2.json"
OUT = Path(__file__).resolve().parent.parent / "results" / "rtf_semantic_equivalence_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    h = json.loads(HIST.read_text(encoding="utf-8"))
    c = json.loads(C2.read_text(encoding="utf-8"))
    hb = {r["id"]: r for r in h["encoded"]}
    cb = {r["id"]: r for r in c["encoded"]}

    ids = sorted(set(hb) | set(cb))
    per_doc = []
    stats = {
        "documents_historical": len(hb),
        "documents_cycle2": len(cb),
        "id_sets_equal": set(hb) == set(cb),
        "text_hash_equal": 0,
        "ids_equal": 0,
        "token_count_equal": 0,
        "decoded_tokens_equal": 0,
        "decoded_str_equal": 0,
        "mismatches": [],
    }

    for doc_id in ids:
        a = hb.get(doc_id)
        b = cb.get(doc_id)
        if a is None or b is None:
            stats["mismatches"].append({"id": doc_id, "kind": "missing_in_one_file"})
            continue
        th = a.get("text_hash") == b.get("text_hash")
        idq = a.get("ids") == b.get("ids")
        tc = len(a.get("ids", [])) == len(b.get("ids", []))
        # historical: decoded_tokens (list) + decoded_str (space-joined);
        # cycle 2: decoded (list). Compare list-to-list and join-to-string.
        dj = a.get("decoded_tokens") == b.get("decoded")
        ds = a.get("decoded_str") == " ".join(b.get("decoded") or [])
        stats["text_hash_equal"] += int(th)
        stats["ids_equal"] += int(idq)
        stats["token_count_equal"] += int(tc)
        stats["decoded_tokens_equal"] += int(dj)
        stats["decoded_str_equal"] += int(ds)
        if not (th and idq and tc):
            stats["mismatches"].append({
                "id": doc_id,
                "text_hash_equal": th,
                "ids_equal": idq,
                "token_count_equal": tc,
                "hist_len": len(a.get("ids", [])),
                "c2_len": len(b.get("ids", [])),
                "hist_ids_head": a.get("ids", [])[:12],
                "c2_ids_head": b.get("ids", [])[:12],
            })
        per_doc.append({
            "id": doc_id,
            "text_hash_equal": th,
            "ids_equal": idq,
            "token_count_equal": tc,
            "decoded_str_equal": ds,
            "decoded_tokens_equal": dj,
            "n_tokens": len(a.get("ids", [])),
        })

    hist_tokens = sum(len(r.get("ids", [])) for r in h["encoded"])
    c2_tokens = sum(len(r.get("ids", [])) for r in c["encoded"])
    vocab_ids = sorted({t for r in h["encoded"] for t in r.get("ids", [])} |
                       {t for r in c["encoded"] for t in r.get("ids", [])})

    report = {
        "schema": "phase10.d_pilot_readiness_closure.rtf_semantic_equivalence_audit.v1",
        "mode": "READ_ONLY_DIFF (does not change IR-C2-011 or ODR-D-008 status)",
        "historical": {
            "path": str(HIST), "sha256": sha(HIST),
            "documents": len(h["encoded"]), "total_tokens": hist_tokens,
            "note": h.get("note"),
        },
        "cycle2_revalidated": {
            "path": str(C2), "sha256": sha(C2),
            "documents": len(c["encoded"]), "total_tokens": c2_tokens,
            "note": c.get("note"),
        },
        "stats": stats,
        "vocab_token_ids_observed": vocab_ids,
        "total_tokens_equal": hist_tokens == c2_tokens,
        "equivalence_evidence": (
            "TOKEN_IDENTICAL_360_OF_360"
            if stats["ids_equal"] == len(ids) and stats["id_sets_equal"]
            else "DIFFERENCES_PRESENT"
        ),
        "per_document": per_doc,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("historical sha256", report["historical"]["sha256"])
    print("cycle2     sha256", report["cycle2_revalidated"]["sha256"])
    print("docs", stats["documents_historical"], stats["documents_cycle2"], "ids_equal", stats["ids_equal"])
    print("text_hash_equal", stats["text_hash_equal"], "token_count_equal", stats["token_count_equal"])
    print("decoded_tokens_equal", stats["decoded_tokens_equal"], "decoded_str_equal", stats["decoded_str_equal"], "total_tokens", hist_tokens, c2_tokens)
    print("equivalence", report["equivalence_evidence"])
    print("mismatches", len(stats["mismatches"]))
    return 0 if report["equivalence_evidence"] == "TOKEN_IDENTICAL_360_OF_360" else 1


if __name__ == "__main__":
    sys.exit(main())
