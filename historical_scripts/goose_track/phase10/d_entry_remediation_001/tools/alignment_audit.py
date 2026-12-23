#!/usr/bin/env python3
"""
Token -> source-character alignment audit for the Stage D interchangeable encodings.

Purpose
-------
Determine whether a common, source-normalized evaluation unit (bits per source
character, BPC) is *constructible* for both tokenizers given the recorded
artifacts. The audit does not train, does not call any model, and does not
modify historical evidence. It only re-derives a token -> source-span map from
the recorded interchange files plus the frozen corpus and checks it exactly.

Definitions
-----------
For a document with canonical source string S (len = number of characters):
  * NRTF tokens are the whitespace-delimited words of S (atomic whole-word
    tokenizer; see nrtf_aww_cleanroom/tokenizer.py). Token i charges the
    separator gap before it plus its own length, so the sum of charges equals
    len(S).
  * RTF tokens are the CanonicalTokenizer token stream. Structural tokens
    (schema/header/EOS) charge 0 characters. Value tokens (immediately after a
    'V:' marker) charge their preceding space plus their length. Punctuation
    tokens charge their length and attach with no space. So the sum of charges
    equals len(S).

The audit passes for a pipeline iff, for every document, the reconstructed
string equals S exactly and the per-token character charges sum to len(S).

Usage:
  py -3 alignment_audit.py --stage-d <path> --out <path.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

# RTF schema tokens that carry no source characters.
RTF_STRUCTURAL = {
    "Q", ":", "T:", "ENGLISH", "E", "ASK", "V:",
    "<pad>", "<unk>", "<sep>", "<eos>",
}
# Punctuation tokens attach directly to the preceding value token.
# Note: ':' is NOT punctuation here; the RTF schema uses a dedicated structural
# ':' token in the header, so including it would corrupt reconstruction.
RTF_PUNCT = {".", ",", "!", "?", ";"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corpus(stage_d: Path) -> dict[str, str]:
    corpus = json.loads((stage_d / "datasets" / "corpus.json").read_text(encoding="utf-8"))
    return {d["id"]: d["text"] for d in corpus["docs"]}


def align_nrtf_doc(src: str, ids: list[int]) -> tuple[str, list[int], str]:
    """Return (reconstructed, token_char_charges, error)."""
    tokens = src.split()
    # ids should equal len(tokens) + 1 (EOS) under the atomic tokenizer contract.
    if len(ids) != len(tokens) + 1:
        return "", [], f"id_count {len(ids)} != words+EOS {len(tokens)+1}"
    # Reconstruct by single-space join (tokenizer.decode contract).
    recon = " ".join(tokens)
    src_norm = unicodedata.normalize("NFC", src)
    if recon != src_norm:
        return recon, [], "join(tokens) != normalized source"
    charges: list[int] = []
    cursor = 0
    for tok in tokens:
        start = src_norm.find(tok, cursor)
        if start < 0:
            return recon, [], f"token {tok!r} not found at/after {cursor}"
        # charge = gap (separator) + token length; first gap is 0.
        charges.append((start - cursor) + len(tok))
        cursor = start + len(tok)
    if cursor != len(src_norm):
        return recon, charges, f"cursor {cursor} != source len {len(src_norm)}"
    return recon, charges, ""


def align_rtf_doc(src: str, decoded_tokens: list[str]) -> tuple[str, list[int], str]:
    """Schema-aware reconstruction with per-token character attribution."""
    src_norm = unicodedata.normalize("NFC", src)
    out: list[str] = []
    charges: list[int] = []
    i = 0
    while i < len(decoded_tokens):
        tok = decoded_tokens[i]
        if tok == "V:" and i + 1 < len(decoded_tokens):
            word = decoded_tokens[i + 1]
            if word in RTF_STRUCTURAL:
                return "".join(out), charges, f"value token is structural: {word!r}"
            if word in RTF_PUNCT:
                # Punctuation is emitted as a V: value but attaches directly.
                out.append(word)
                charges.append(len(word))
            elif out:
                out.append(" ")
                out.append(word)
                charges.append(1 + len(word))
            else:
                out.append(word)
                charges.append(len(word))
            i += 2
            continue
        if tok in RTF_PUNCT:
            out.append(tok)
            charges.append(len(tok))
            i += 1
            continue
        if tok in RTF_STRUCTURAL:
            i += 1
            continue
        # Any other token is unexpected: fail loudly rather than guess.
        return "".join(out), charges, f"unclassified token {tok!r}"
    recon = "".join(out)
    if recon != src_norm:
        return recon, charges, "reconstruction != normalized source"
    if sum(charges) != len(src_norm):
        return recon, charges, f"charge sum {sum(charges)} != source len {len(src_norm)}"
    return recon, charges, ""


def audit_pipeline(stage_d: Path, name: str, docs: dict[str, str]) -> dict:
    inter = json.loads((stage_d / "interchange" / f"{name}_encoded.json").read_text(encoding="utf-8"))
    records = inter["encoded"]
    aligned = 0
    failed = []
    total_tokens = 0
    total_source_chars = 0
    total_charged_chars = 0
    for rec in records:
        src = docs.get(rec["id"])
        if src is None:
            failed.append({"id": rec["id"], "error": "id missing from corpus"})
            continue
        ids = rec["ids"]
        total_tokens += len(ids)
        total_source_chars += len(unicodedata.normalize("NFC", src))
        if name == "nrtf":
            recon, charges, err = align_nrtf_doc(src, ids)
        else:
            recon, charges, err = align_rtf_doc(src, rec.get("decoded_tokens", []))
        if err:
            failed.append({"id": rec["id"], "error": err})
            continue
        aligned += 1
        total_charged_chars += sum(charges)
    return {
        "pipeline": name,
        "interchange_sha256": sha256(stage_d / "interchange" / f"{name}_encoded.json"),
        "documents": len(records),
        "documents_aligned_exactly": aligned,
        "documents_failed": len(failed),
        "failures": failed[:20],
        "total_tokens": total_tokens,
        "total_source_chars": total_source_chars,
        "total_charged_chars": total_charged_chars,
        "charges_equal_source_chars": total_charged_chars == total_source_chars,
        "roundtrip_field": {
            "nrtf": inter.get("roundtrip_exact_normalized_rate"),
            "rtf": inter.get("roundtrip_exact_original_rate"),
        }[name],
        "alignment_feasible": aligned == len(records) and not failed
        and total_charged_chars == total_source_chars,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    stage_d = Path(args.stage_d)
    docs = load_corpus(stage_d)
    result = {
        "schema": "phase10.d_entry_remediation.alignment_audit.v1",
        "stage_d": str(stage_d),
        "corpus_sha256": sha256(stage_d / "datasets" / "corpus.json"),
        "n_corpus_docs": len(docs),
        "pipelines": {
            "nrtf": audit_pipeline(stage_d, "nrtf", docs),
            "rtf": audit_pipeline(stage_d, "rtf", docs),
        },
        "common_denominator_source_chars_equal": True,
        "bpc_constructible": False,
    }
    n = result["pipelines"]["nrtf"]
    r = result["pipelines"]["rtf"]
    result["common_denominator_source_chars_equal"] = (
        n["total_source_chars"] == r["total_source_chars"]
    )
    result["bpc_constructible"] = (
        n["alignment_feasible"]
        and r["alignment_feasible"]
        and result["common_denominator_source_chars_equal"]
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 0 if result["bpc_constructible"] else 1


if __name__ == "__main__":
    sys.exit(main())
