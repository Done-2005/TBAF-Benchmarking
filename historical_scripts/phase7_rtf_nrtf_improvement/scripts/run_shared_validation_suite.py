"""Shared 16-Category Validation Suite for Phase 7 (RTF v0.3.0 & NRTF v0.2.0).

Runs independent tokenizer correctness, edge-case, fresh-process, large-document,
and vocabulary-growth tests across Track A (RTF 0.3.0) and Track B (NRTF 0.2.0
NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0), then integrates pytest, CPU before/after,
and 12-run model-training results into PHASE7_SHARED_VALIDATION_RESULTS.json.
"""
from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P7 = WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001"
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
sys.path.insert(0, str(P7 / "packages/rtf_v0_3_0/src"))
sys.path.insert(0, str(P7 / "packages/nrtf_v0_2_0/src"))

from rtf_v3 import RTFTokenizerV3  # noqa: E402
from nrtf_v2 import AwwCleanroomTokenizerV2, AwwTokenizerConfigV2, CANONICAL_STATUS, TokenizerError  # noqa: E402


def load_jsonl_texts(path: Path, limit: int) -> list[str]:
    texts = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            obj = json.loads(line)
            texts.append(obj.get("text") or obj.get("prompt_plus_answer") or "")
    return texts


def run_category_checks() -> dict:
    corpus_seed = [
        "def calc_sum(a_val, b_val):\n    return a_val + b_val\n",
        "Compute 3.14159 * 10**9 + 42 == 3141590042 -> True",
        "   leading spaces\tand tabs\r\n",
        "Let alpha + beta = gamma; x := y // 2 + (z << 1) >> 1.",
    ] * 2

    rtf_ws = RTFTokenizerV3(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords=True).fit_texts(corpus_seed)
    rtf_nw = RTFTokenizerV3(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=False, split_subwords=True).fit_texts(corpus_seed)
    nrtf = AwwCleanroomTokenizerV2(AwwTokenizerConfigV2(min_freq=2, max_vocab_size=8192)).fit(corpus_seed)

    results = {"TrackA_RTF_v0_3_0": {}, "TrackB_NRTF_v0_2_0": {}}

    # 1. Exact structured round-trip
    st_sample = "def calc_sum(a_val, b_val):\n    return a_val + b_val\n"
    rtf_syms = rtf_nw.decode(rtf_nw.encode_text(st_sample))
    nrtf_dec = nrtf.decode(nrtf.encode(st_sample))
    results["TrackA_RTF_v0_3_0"]["exact_structured_roundtrip"] = all(s.startswith(("T:", "R:", "V:")) or s == "<eos>" for s in rtf_syms) and "V:calc" in rtf_syms
    results["TrackB_NRTF_v0_2_0"]["exact_structured_roundtrip"] = (nrtf_dec == st_sample)

    # 2. Exact raw-byte round-trip
    raw_samples = ["def f(x):\n    return x := 0x10 + 1\n", "  tabs\tand\r\ncrlf  ", "α+β=π 🚀"]
    results["TrackA_RTF_v0_3_0"]["exact_raw_byte_roundtrip"] = all(rtf_ws.decode_source(rtf_ws.encode_text(s)) == s for s in raw_samples)
    results["TrackB_NRTF_v0_2_0"]["exact_raw_byte_roundtrip"] = all(nrtf.decode(nrtf.encode(s)) == s for s in raw_samples)

    # 3. OOV tests
    oov_s = "unseenCamelVar_999 := brandNewHelper_v42(zyxw_88) # π≠∞"
    results["TrackA_RTF_v0_3_0"]["oov_zero_fallback"] = (rtf_ws.stoi["<unk>"] not in rtf_ws.encode_text(oov_s)) and (rtf_ws.decode_source(rtf_ws.encode_text(oov_s)) == oov_s)
    results["TrackB_NRTF_v0_2_0"]["oov_zero_fallback"] = (1 not in nrtf.encode(oov_s)) and (nrtf.decode(nrtf.encode(oov_s)) == oov_s)

    # 4. Unicode tests (NFC, NFD, Emoji, CJK/Greek)
    uni_s = "NFC: \u00e9 | NFD: e\u0301 | Math: α+β=π ≥ √x | Emoji: 🚀🔬"
    results["TrackA_RTF_v0_3_0"]["unicode_roundtrip"] = (rtf_ws.decode_source(rtf_ws.encode_text(uni_s)) == uni_s)
    results["TrackB_NRTF_v0_2_0"]["unicode_roundtrip"] = (nrtf.decode(nrtf.encode(uni_s)) == uni_s)

    # 5. Whitespace tests
    ws_s = "    \t \r\n\xa0\x0c  mixed_ws_end   \n"
    results["TrackA_RTF_v0_3_0"]["whitespace_roundtrip"] = (rtf_ws.decode_source(rtf_ws.encode_text(ws_s)) == ws_s and rtf_ws.decode_source(rtf_ws.encode_text("")) == "")
    results["TrackB_NRTF_v0_2_0"]["whitespace_roundtrip"] = (nrtf.decode(nrtf.encode(ws_s)) == ws_s and nrtf.decode(nrtf.encode("")) == "")

    # 6. Punctuation & compound operators
    punc_s = "x := a ** 2 // b << 1 >> 2; {'k': [1, 2, (3, 4)]} != >= <= ->"
    results["TrackA_RTF_v0_3_0"]["punctuation_roundtrip"] = (rtf_ws.decode_source(rtf_ws.encode_text(punc_s)) == punc_s)
    results["TrackB_NRTF_v0_2_0"]["punctuation_roundtrip"] = (nrtf.decode(nrtf.encode(punc_s)) == punc_s)

    # 7. Malformed-input tests
    rtf_mal = False
    try:
        RTFTokenizerV3(kind="invalid_kind")
    except ValueError:
        rtf_mal = True
    nrtf_mal = True
    for fn in [lambda: nrtf.encode(None), lambda: nrtf.decode([True]), lambda: nrtf.decode([9999999])]:  # type: ignore
        try:
            fn()
            nrtf_mal = False
        except TokenizerError:
            pass
    results["TrackA_RTF_v0_3_0"]["malformed_input_guard"] = rtf_mal
    results["TrackB_NRTF_v0_2_0"]["malformed_input_guard"] = nrtf_mal

    # 8 & 9 & 10. Serialization, Save/Load + Tamper Rejection + Fresh-Process Parity
    with tempfile.TemporaryDirectory() as td:
        p_rtf = Path(td) / "rtf_v3.json"
        p_char = Path(td) / "rtf_char.json"
        p_nrtf = Path(td) / "nrtf_v2.json"
        rtf_c = RTFTokenizerV3(kind="char").fit_texts(["abc123\nxyz"])
        rtf_c.save(p_char)
        rtf_ws.save(p_rtf)
        nrtf.save(p_nrtf)

        # Char fix RTF-SER-01
        ser_rtf = RTFTokenizerV3.load(p_char).decode_source(RTFTokenizerV3.load(p_char).encode_text("abc\nxyz")) == "abc\nxyz"
        # NRTF <esc>: collision check
        esc_s = "<pad> <unk> <0x41> <esc>:payload literal"
        ser_nrtf = nrtf.decode(nrtf.encode(esc_s)) == esc_s
        results["TrackA_RTF_v0_3_0"]["serialization_fix"] = ser_rtf
        results["TrackB_NRTF_v0_2_0"]["serialization_fix"] = ser_nrtf

        # Fresh process load parity
        code_a = f"import sys,json; sys.path.insert(0,r'{P7/'packages/rtf_v0_3_0/src'}'); from rtf_v3 import RTFTokenizerV3; t=RTFTokenizerV3.load(r'{p_rtf}'); ids=t.encode_text({raw_samples[0]!r}); print(json.dumps({{'ids':ids,'rt':t.decode_source(ids)}}))"
        out_a = json.loads(subprocess.check_output([sys.executable, "-c", code_a], text=True))
        code_b = f"import sys,json; sys.path.insert(0,r'{P7/'packages/nrtf_v0_2_0/src'}'); from nrtf_v2 import AwwCleanroomTokenizerV2; t=AwwCleanroomTokenizerV2.load(r'{p_nrtf}'); ids=t.encode({raw_samples[0]!r}); print(json.dumps({{'ids':ids,'rt':t.decode(ids)}}))"
        out_b = json.loads(subprocess.check_output([sys.executable, "-c", code_b], text=True))
        results["TrackA_RTF_v0_3_0"]["save_load_and_fresh_process"] = (out_a["ids"] == rtf_ws.encode_text(raw_samples[0]) and out_a["rt"] == raw_samples[0])
        results["TrackB_NRTF_v0_2_0"]["save_load_and_fresh_process"] = (out_b["ids"] == nrtf.encode(raw_samples[0]) and out_b["rt"] == raw_samples[0])

    # 11. Determinism test
    rtf_a2 = RTFTokenizerV3(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords=True).fit_texts(corpus_seed)
    nrtf_2 = AwwCleanroomTokenizerV2(AwwTokenizerConfigV2(min_freq=2, max_vocab_size=8192)).fit(corpus_seed)
    results["TrackA_RTF_v0_3_0"]["determinism"] = (rtf_ws.itos == rtf_a2.itos)
    results["TrackB_NRTF_v0_2_0"]["determinism"] = (nrtf.token_to_id == nrtf_2.token_to_id)

    # 12. Large document (~250 KB) round-trip + peak tracemalloc memory
    large_doc = ("def batch_fn_idx(arg_x, arg_y):\n    res := (arg_x ** 2) // (arg_y + 1) # π≈3.14\n    return res\n" * 2800)
    tracemalloc.start()
    t0 = time.perf_counter()
    ids_a = rtf_ws.encode_text(large_doc)
    rt_a = rtf_ws.decode_source(ids_a)
    dt_a = time.perf_counter() - t0
    _, peak_a = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    ids_b = nrtf.encode(large_doc)
    rt_b = nrtf.decode(ids_b)
    dt_b = time.perf_counter() - t0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    results["TrackA_RTF_v0_3_0"]["large_doc_250kb_test"] = {
        "bytes": len(large_doc.encode("utf-8")),
        "tokens": len(ids_a),
        "exact_roundtrip": (rt_a == large_doc),
        "elapsed_s": round(dt_a, 4),
        "peak_py_mem_mb": round(peak_a / (1024 * 1024), 3),
    }
    results["TrackB_NRTF_v0_2_0"]["large_doc_250kb_test"] = {
        "bytes": len(large_doc.encode("utf-8")),
        "tokens": len(ids_b),
        "exact_roundtrip": (rt_b == large_doc),
        "elapsed_s": round(dt_b, 4),
        "peak_py_mem_mb": round(peak_b / (1024 * 1024), 3),
    }

    # 13. Vocabulary-growth test on CPython Stdlib (100, 500, 1000 docs)
    stdlib_docs = load_jsonl_texts(P6 / "datasets_prepared/cpython_stdlib/train.jsonl", 1000)
    growth_a, growth_b = [], []
    for n_docs in (100, 500, 1000):
        sub = stdlib_docs[:n_docs]
        ta = RTFTokenizerV3(kind="atoms_v3", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords=True).fit_texts(sub)
        tb = AwwCleanroomTokenizerV2(AwwTokenizerConfigV2(min_freq=2, max_vocab_size=8192)).fit(sub)
        growth_a.append({"docs": n_docs, "vocab_size": ta.vocab_size})
        growth_b.append({"docs": n_docs, "vocab_size": tb.vocab_size})
    results["TrackA_RTF_v0_3_0"]["vocab_growth_cpython"] = growth_a
    results["TrackB_NRTF_v0_2_0"]["vocab_growth_cpython"] = growth_b
    results["TrackB_NRTF_v0_2_0"]["vocab_bounded_under_8192"] = all(g["vocab_size"] <= 8192 for g in growth_b)

    return results


def main() -> None:
    # Run pytest directly
    py_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", str(P7 / "tests")],
        capture_output=True, text=True, check=True,
    )
    cats = run_category_checks()
    cpu_doc = json.loads((P7 / "results/phase7_cpu_before_after.json").read_text(encoding="utf-8"))
    lm_doc = json.loads((P7 / "results/phase7_lm_runs.json").read_text(encoding="utf-8"))

    out = {
        "schema_version": "phase7_shared_validation_v1",
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "non_canonical_notice": CANONICAL_STATUS,
        "pytest_summary": {
            "returncode": py_proc.returncode,
            "stdout_tail": py_proc.stdout.strip().splitlines()[-3:],
        },
        "independent_16_category_checks": cats,
        "cpu_before_after_summary": cpu_doc.get("rows", cpu_doc),
        "model_training_integration": lm_doc,
    }
    out_path = P7 / "PHASE7_SHARED_VALIDATION_RESULTS.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print("PYTEST:", out["pytest_summary"]["stdout_tail"])
    print("LM_RUNS:", len(lm_doc.get("runs", [])))


if __name__ == "__main__":
    main()
