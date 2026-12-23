"""Generate the fixed, hashable Workstream B fixture set.

Outputs: fixtures/FIXTURES.json
No package code is imported or modified here. The fixture definitions are
frozen before any functional execution; the runner only reads them.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase10\workstream_b")
CORPUS = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase9\stage_d\datasets\corpus.json")
OUT = ROOT / "fixtures" / "FIXTURES.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def lit(text: str) -> dict:
    return {"kind": "literal", "text": text}


def rep_chars(text: str, chars: int) -> dict:
    return {"kind": "repeat_to_chars", "base": text, "chars": chars}


cases: list[dict] = []


def add(case_id: str, category: str, op: str, inp: dict, note: str = "") -> None:
    cases.append({"case_id": case_id, "category": category, "op": op, "input": inp, "note": note})


# ---------------- B-01 smoke / contract ----------------
add("B01_ascii_min", "B-01", "encode_decode", lit("Hello world 123"))
add("B01_single_word", "B-01", "encode_decode", lit("tokenizer"))
add("B01_single_char", "B-01", "encode_decode", lit("a"))
add("B01_punctuation", "B-01", "encode_decode", lit("Hello, world! (test): a-b; c/d?"))
add("B01_numbers", "B-01", "encode_decode", lit("value 12345 and 3.14159 -7"))

# ---------------- B-02 empty / boundary ----------------
add("B02_empty", "B-02", "encode_decode", lit(""))
add("B02_space", "B-02", "encode_decode", lit(" "))
add("B02_whitespace_mixed", "B-02", "encode_decode", lit(" \t\n\r\n "))
add("B02_single_char", "B-02", "encode_decode", lit("x"))
add("B02_boundary_64k", "B-02", "encode_decode",
    rep_chars("the robot finds a cup because the dog sees a cup. ", 65536))
add("B02_boundary_262k", "B-02", "encode_decode",
    rep_chars("the cat holds a map because a bird likes the key. ", 262144))

# ---------------- B-03 Unicode / multilingual ----------------
unicode_cases = {
    "latin_diacritics": "café naïve résumé São Paulo Ångström façade",
    "combining": "e\u0301 n\u0303 a\u0308 o\u0302 u\u0308",
    "nfd": unicodedata.normalize("NFD", "café naïve résumé"),
    "cyrillic": "Привет мир как дела",
    "greek": "Γειά σου κόσμε",
    "arabic": "مرحبا بالعالم",
    "hebrew": "שלום עולם",
    "devanagari": "नमस्ते दुनिया",
    "cjk": "你好 世界 日本語",
    "emoji": "robot 🤖 map 🗺️ cat 🐈",
    "zwj_family": "family 👨\u200d👩\u200d👧\u200d👦 end",
    "rtl_mark": "abc \u200f مرحبا",
    "bidi_override": "abc \u202e cba",
    "zero_width": "zero\u200bwidth \ufeffBOM \u2060wj",
    "mixed_scripts": "hello Привет 你好 café 42",
    "supplementary": "𐍈 𠀀 𝕳𝖊𝖑𝖑𝖔",
}
for name, text in unicode_cases.items():
    add(f"B03_{name}", "B-03", "encode_decode", lit(text))

# ---------------- B-04 malformed / adversarial ----------------
add("B04_null_byte", "B-04", "encode_decode", lit("hello\u0000world"))
add("B04_control_chars", "B-04", "encode_decode", {"kind": "control_chars", "start": 0, "end": 32})
add("B04_surrogate_escape_literal", "B-04", "encode_decode", lit("\\ud800 \\udfff surrogate-like escape"))
add("B04_long_token_50k", "B-04", "encode_decode", {"kind": "repeat_char", "char": "x", "count": 50000})
add("B04_repeated_punct_50k", "B-04", "encode_decode", {"kind": "repeat_char", "char": "!", "count": 50000})
add("B04_huge_repeat_100k", "B-04", "encode_decode", {"kind": "repeat_char", "char": "a", "count": 100000})
add("B04_format_controls", "B-04", "encode_decode", lit("test\u200c\u200d\u2060\ufeff"))
add("B04_path_like", "B-04", "encode_decode", lit("C:\\Users\\test\\..\\etc\\passwd; rm -rf /"))
add("B04_invalid_utf8_bytes", "B-04", "bytes_contract", {"kind": "bytes_literal", "hex": "fffe80c328"},
    "APIs accept str; invalid UTF-8 bytes case is CONTRACT_NOT_APPLICABLE / rejection expected")
add("B04_mixed_adversarial", "B-04", "encode_decode",
    lit("a\u0000b \u202e text\u0007 \U0001F4A9 " + "!" * 1000))

# ---------------- B-05 long-form ----------------
add("B05_long_10k", "B-05", "encode_decode",
    rep_chars("the cat sees the map because the dog finds the key. ", 12000))
add("B05_long_100k", "B-05", "encode_decode",
    rep_chars("the robot holds a cup because a child likes the book. ", 105000))

# ---------------- B-06 determinism ----------------
add("B06_determinism_30_inprocess", "B-06", "determinism_inprocess",
    lit("the robot finds a cup."), "30 in-process repeats")
add("B06_determinism_5_fresh", "B-06", "determinism_fresh",
    lit("the robot finds a cup."), "5 fresh processes load the saved snapshot")

# ---------------- B-07 encode/decode consistency ----------------
corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
train_ids = list(corpus["split"]["train"])
covered_docs = train_ids[:5]
add("B07_contract_doc_1", "B-07", "roundtrip", {"kind": "corpus_doc", "doc_id": covered_docs[0]})
add("B07_contract_doc_2", "B-07", "roundtrip", {"kind": "corpus_doc", "doc_id": covered_docs[1]})
add("B07_contract_doc_3", "B-07", "roundtrip", {"kind": "corpus_doc", "doc_id": covered_docs[2]})
add("B07_contract_whitespace", "B-07", "roundtrip",
    lit("  the   robot   finds a cup.  "))
add("B07_contract_punctuation", "B-07", "roundtrip", lit("Hello, world! (test): a-b; c/d?"))
add("B07_contract_oov", "B-07", "roundtrip",
    lit("zzzqqq unmistakableword unrepresentedterm"), "OOV behavior must be documented, not silent")
add("B07_contract_unicode_covered", "B-07", "roundtrip", lit("café résumé"))
add("B07_contract_ascii_covered", "B-07", "roundtrip", lit("the dog sees the key."))

# ---------------- B-08 stability / idempotence ----------------
add("B08_idempotence_doc", "B-08", "idempotence", {"kind": "corpus_doc", "doc_id": covered_docs[0]})
add("B08_idempotence_ascii", "B-08", "idempotence", lit("a bird likes the book."))
add("B08_idempotence_unicode", "B-08", "idempotence", lit("café naïve résumé"))
add("B08_double_decode_stable", "B-08", "double_decode", lit("when the cat holds a cup, the cat likes a ball."))
add("B08_snapshot_reload_encode_equal", "B-08", "snapshot", lit("the robot finds a cup."))

# ---------------- B-09 batch / ordering ----------------
ordering_ids = train_ids[:25]
add("B09_order_25_docs", "B-09", "ordering", {"kind": "corpus_docs", "doc_ids": ordering_ids})
add("B09_order_repeat_interleaved", "B-09", "ordering_repeat",
    {"kind": "corpus_docs", "doc_ids": train_ids[:10]})

# ---------------- B-11 error handling ----------------
err_cases = [
    ("B11_encode_none", "encode", "none"),
    ("B11_encode_int", "encode", "int"),
    ("B11_encode_list", "encode", "list"),
    ("B11_encode_bytes", "encode", "bytes"),
    ("B11_decode_none", "decode", "none"),
    ("B11_decode_str", "decode", "str"),
    ("B11_decode_mixed", "decode", "mixed_ids"),
    ("B11_decode_empty", "decode", "empty_ids"),
]
for cid, target, value_kind in err_cases:
    add(cid, "B-11", "error", {"target": target, "value_kind": value_kind})
add("B11_invalid_config", "B-11", "invalid_config", {"kind": "literal", "text": ""})
add("B11_unknown_policy_error", "B-11", "unknown_policy_error", lit("zzzqqq unrepresentedword"))

# ---------------- B-12 resource / limits ----------------
add("B12_repeated_calls_10000", "B-12", "resource_repeat", lit("the robot finds a cup."))
add("B12_long_line_1m", "B-12", "resource_longline", {"kind": "repeat_char", "char": "a", "count": 1048576})
add("B12_deep_repetition", "B-12", "resource_repeat_text",
    {"kind": "repeat_text", "text": "ab ", "times": 300000})
add("B12_memory_plateau", "B-12", "resource_memory", {"kind": "corpus_docs", "doc_ids": train_ids[:20]})

payload = {
    "schema": "phase10.workstream_b.fixtures.v1",
    "generated": "2026-12-05T00:00:00+05:30",
    "frozen_before_execution": True,
    "corpus": {
        "path": str(CORPUS),
        "sha256": sha256_file(CORPUS),
        "train_doc_count": len(train_ids),
    },
    "covered_doc_ids": covered_docs,
    "ordering_doc_ids": ordering_ids,
    "case_count": len(cases),
    "categories": sorted({c["category"] for c in cases}),
    "cases": cases,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

manifest_lines = [
    f"{sha256_file(OUT)}  FIXTURES.json",
    f"{payload['corpus']['sha256']}  CORPUS_REFERENCE({CORPUS.name})",
]
(OUT.parent / "FIXTURE_MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"ok": True, "out": str(OUT), "case_count": len(cases), "sha256": sha256_file(OUT)}))
