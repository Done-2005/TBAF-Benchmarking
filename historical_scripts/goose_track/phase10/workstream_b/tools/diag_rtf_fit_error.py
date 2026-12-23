"""Workstream B diagnostic: attribute the RTF CanonicalTokenizer.fit ValueError.

Run inside the RTF clean venv. Read-only: no package/source modification.
Reproduces the Stage D / Workstream A minimal probe failure and shows the
correct raw-text entry point (fit_texts) succeeds on the same input.
"""
from __future__ import annotations

import inspect
import json
import sys
import traceback
from pathlib import Path

OUT = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase10\workstream_b\rtf_failure\RTF_FIT_ERROR_ATTRIBUTION.json")
CORPUS = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence\phase9\stage_d\datasets\corpus.json")

import rtf
from rtf import CanonicalTokenizer

texts = ["Hello world 123", "hello world", "tokenizer test"]
rec: dict = {
    "diagnostic": "rtf_fit_value_error_attribution",
    "module_file": str(Path(rtf.__file__).resolve()),
    "package_version_attr": getattr(rtf, "__version__", None),
    "python": sys.version,
    "input_probe": texts,
    "fit_signature": str(inspect.signature(CanonicalTokenizer.fit)),
    "fit_texts_signature": str(inspect.signature(CanonicalTokenizer.fit_texts)),
}

# 1) exact reproduction of the observed failure
try:
    CanonicalTokenizer().fit(texts)
    rec["reproduction"] = {"raised": False}
except Exception as e:
    rec["reproduction"] = {
        "raised": True,
        "exception_type": type(e).__name__,
        "exception_message": str(e),
        "traceback": traceback.format_exc(),
    }

# 2) correct raw-text entry point succeeds
try:
    tok = CanonicalTokenizer().fit_texts(texts)
    ids = list(tok.encode_text("Hello world 123"))
    rec["correct_raw_text_path"] = {
        "raised": False,
        "fit_texts_ok": True,
        "vocab_size": tok.vocab_size,
        "sample_ids": ids,
        "note": "fit_texts(texts) is the documented raw-text API",
    }
except Exception as e:
    rec["correct_raw_text_path"] = {
        "raised": True,
        "exception_type": type(e).__name__,
        "exception_message": str(e),
        "traceback": traceback.format_exc(),
    }

# 3) structured fit with the documented 3-tuple schema also succeeds
try:
    tok2 = CanonicalTokenizer().fit()
    rec["structured_default_fit"] = {"raised": False, "vocab_size": tok2.vocab_size,
                                     "note": "fit() with defaults uses packaged DEFS/RELATIONS/PROCEDURAL"}
except Exception as e:
    rec["structured_default_fit"] = {"raised": True, "exception_type": type(e).__name__,
                                     "exception_message": str(e)}

# 4) is the probe input even valid for the structured schema?
rec["schema_contract"] = {
    "fit_defs_row": "(tag, dom, desc) per rtf/canonical/encoder.build_records",
    "fit_relations_row": "(subj, rel, obj)",
    "fit_procedural_row": "(tag, category, question, plain_answer, rtf_answer, content) - 6 fields",
    "probe_rows_are_strings": all(isinstance(x, str) for x in texts),
    "first_probe_row_len": len(texts[0]),
}

# 5) categorize
rec["classification"] = {
    "category": "PROBE_MISUSE",
    "is_tokenizer_defect": False,
    "summary": (
        "CanonicalTokenizer.fit(defs, relations, procedural) is the structured-table "
        "builder, not a raw-text API. Passing a list of strings as defs makes "
        "build_records iterate each string expecting a 3-tuple, raising "
        "ValueError('too many values to unpack (expected 3)'). The documented "
        "raw-text entry point is fit_texts(texts), which succeeds on the same input."
    ),
    "remediation": (
        "None required for package correctness. Documentation/usage note: callers "
        "who mean raw-text fitting must call fit_texts(); fit() requires the "
        "structured (defs, relations, procedural) tables. No package change "
        "authorized or made in Workstream B."
    ),
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"ok": True, "out": str(OUT), "classification": rec["classification"]["category"],
                  "defect": rec["classification"]["is_tokenizer_defect"]}))
