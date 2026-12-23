#!/usr/bin/env python3
"""
Interchange artifact verification for the D-entry remediation.

Recomputes SHA-256 for the two recorded interchange files and compares against
(a) the interchange manifest and (b) the controlling campaign config. Records
whether a semantic-equivalence record and an authority/approval record exist.
Read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--campaign-config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sd = Path(args.stage_d)
    campaign = json.loads(Path(args.campaign_config).read_text(encoding="utf-8"))
    manifest = json.loads((sd / "interchange" / "INTERCHANGE_MANIFEST.json").read_text(encoding="utf-8"))

    out = {
        "schema": "phase10.d_entry_remediation.interchange_verification.v1",
        "manifest_sha256": sha256(sd / "interchange" / "INTERCHANGE_MANIFEST.json"),
        "corpus_sha256_recomputed": sha256(sd / "datasets" / "corpus.json"),
        "pipelines": {},
        "authority_status": {
            "cam_rtf_auth": "PROPOSED_REQUIRES_APPROVAL",
            "approval_record_present": False,
            "semantic_equivalence_record_present": False,
            "ir_c2_011": "NOT_VERIFIED",
        },
        "scope_decision_present": False,
    }
    for key, fname, cfg_key in (
        ("nrtf_cleanroom", "nrtf_encoded.json", "nrtf_cleanroom"),
        ("rtf_frozen", "rtf_encoded.json", "rtf_frozen"),
    ):
        p = sd / "interchange" / fname
        actual = sha256(p)
        m = manifest["pipelines"][key]
        c = campaign["tokenizers"][cfg_key]
        out["pipelines"][key] = {
            "file": str(p),
            "bytes": p.stat().st_size,
            "sha256_recomputed": actual,
            "sha256_manifest": m["interchange_sha256"],
            "sha256_campaign_config": c.get("interchange_sha256"),
            "matches_manifest": actual == m["interchange_sha256"],
            "matches_campaign_config": actual == c.get("interchange_sha256"),
            "vocab_size_manifest": m["vocab_size"],
            "total_tokens_manifest": m["total_tokens"],
        }
    out["all_hashes_match"] = all(
        v["matches_manifest"] and v["matches_campaign_config"] for v in out["pipelines"].values()
    )
    out["corpus_hash_matches_manifest"] = (
        out["corpus_sha256_recomputed"] == manifest["corpus"]["sha256"]
    )
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_hashes_match"] and out["corpus_hash_matches_manifest"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
