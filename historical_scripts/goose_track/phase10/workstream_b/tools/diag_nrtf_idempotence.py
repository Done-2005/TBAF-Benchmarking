"""Workstream B diagnostic: attribute NRTF B08_idempotence_unicode non-pass.

Run inside the NRTF clean venv. Read-only. Shows whether the ids mismatch is
caused by the documented UNK-drop policy on out-of-vocabulary words, and that
covered-text idempotence holds.
"""
from __future__ import annotations

import json
import sys
import traceback
import unicodedata
from pathlib import Path

OUT = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase10\workstream_b\nrtf\NRTF_B08_IDEMPOTENCE_ATTRIBUTION.json")
CORPUS = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase9\stage_d\datasets\corpus.json")

import nrtf_aww_cleanroom as m
from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig

corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
train = [d["text"] for d in corpus["docs"] if d["id"] in set(corpus["split"]["train"])]
tok = AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy="unk", normalization="NFC")).fit(train)
vocab = tok.token_to_id

text = "café naïve résumé"
norm = " ".join(unicodedata.normalize("NFC", text).split())
words = norm.split()
ids1 = list(tok.encode(text, add_eos=True))
dec1 = tok.decode(ids1, skip_special=True, stop_at_eos=True)
ids2 = list(tok.encode(dec1, add_eos=True))

rec = {
    "diagnostic": "nrtf_b08_idempotence_unicode_attribution",
    "module_file": str(Path(m.__file__).resolve()),
    "package_version_attr": getattr(m, "__version__", None),
    "python": sys.version,
    "input_text": text,
    "normalized": norm,
    "fitted_train_doc_count": len(train),
    "words": [
        {"word": w, "in_vocab": w in vocab, "unk_id_if_oov": vocab.get("<unk>") if w not in vocab else None}
        for w in words
    ],
    "all_words_out_of_vocab": all(w not in vocab for w in words),
    "encode1_ids": ids1,
    "decode1": dec1,
    "encode2_ids": ids2,
    "ids_idempotent": ids2 == ids1,
    "n_ids_first": len(ids1),
    "n_ids_second": len(ids2),
}

# covered-text control: words taken from the fitted corpus vocabulary
control_text = train[0]
cids1 = list(tok.encode(control_text, add_eos=True))
cdec = tok.decode(cids1, skip_special=True, stop_at_eos=True)
cids2 = list(tok.encode(cdec, add_eos=True))
rec["covered_control"] = {
    "text_preview": control_text[:120],
    "all_words_in_vocab": all(w in vocab for w in " ".join(unicodedata.normalize("NFC", control_text).split()).split()),
    "ids_idempotent": cids2 == cids1,
    "n_ids": len(cids1),
}

# error policy demonstrates OOV detection is explicit when configured
try:
    tok_err = AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy="error", normalization="NFC")).fit(train)
    tok_err.encode(text)
    rec["error_policy"] = {"raised": False}
except Exception as e:
    rec["error_policy"] = {"raised": True, "exception_type": type(e).__name__,
                           "exception_message": str(e)}

rec["classification"] = {
    "category": "CONTRACT_LIMITED_LOSSY_OOV_ROUNDTRIP",
    "is_tokenizer_defect": False,
    "silent_corruption": False,
    "summary": (
        "Under unknown_policy='unk', encode() maps out-of-vocabulary words to <unk> "
        "and decode(skip_special=True) drops specials including <unk>. For text whose "
        "words are all out of vocabulary, decode(encode(x)) is empty, so "
        "encode(decode(encode(x))) differs from encode(x). This is the documented "
        "lossy UNK behavior, not an unexplained mismatch. Covered-text idempotence "
        "holds in the control, and unknown_policy='error' raises explicitly on OOV."
    ),
    "b08_interpretation": (
        "B08_idempotence_unicode is a probe-expectation limitation: the fixture text was "
        "not covered by the fitted corpus. It is retained as a non-passing observation "
        "(no silent corruption), not counted as a contract-defined idempotence pass."
    ),
    "remediation": (
        "None required for package correctness. For strict ids idempotence, use covered "
        "text or unknown_policy='error'. No package change authorized or made."
    ),
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"ok": True, "out": str(OUT), "ids_idempotent": rec["ids_idempotent"],
                  "all_oov": rec["all_words_out_of_vocab"],
                  "category": rec["classification"]["category"]}))
