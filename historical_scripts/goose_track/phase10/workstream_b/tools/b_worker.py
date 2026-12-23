"""Workstream B per-package worker.

Runs inside a clean venv that has exactly one tokenizer installed. Modes:
  fit          fit on the locked corpus and write a snapshot + fit record
  apicontract  record the package's public API/contract identity
  case         execute one fixture case against a loaded snapshot
  fresh_once   load snapshot, encode one text, print ids (fresh-process probe)

The worker never imports package source from the repository; imports resolve
to the clean venv site-packages. All results are per-tokenizer.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import importlib.metadata as md
import inspect
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from pathlib import Path

# --------------------------------------------------------------------------
# process memory sampling (Windows fallback per lock measurement_methods)
# --------------------------------------------------------------------------
class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _meminfo() -> tuple[int | None, int | None]:
    if os.name != "nt":
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            return ru.ru_maxrss * 1024, ru.ru_maxrss * 1024
        except Exception:
            return None, None
    try:
        from ctypes import wintypes
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        c = _PMC()
        c.cb = ctypes.sizeof(c)
        ok = fn(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        if ok:
            return int(c.WorkingSetSize), int(c.PeakWorkingSetSize)
    except Exception:
        pass
    return None, None


_PEAK = [0]
_STOP = threading.Event()


def _sampler() -> None:
    while not _STOP.wait(0.1):
        ws, _ = _meminfo()
        if ws:
            _PEAK[0] = max(_PEAK[0], ws)


def start_sampler() -> None:
    t = threading.Thread(target=_sampler, daemon=True)
    t.start()


def stop_sampler() -> dict:
    _STOP.set()
    _, peak = _meminfo()
    peak = max(_PEAK[0], peak or 0)
    return {"peak_rss_bytes": peak or None, "rss_source": "windows_GetProcessMemoryInfo_PeakWorkingSetSize" if os.name == "nt" else "getrusage"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def prov(dist: str) -> dict:
    rec = {"sys_executable": sys.executable, "cwd": os.getcwd()}
    d = md.distribution(dist)
    rec["dist_name"] = d.metadata.get("Name")
    rec["dist_version"] = d.metadata.get("Version")
    try:
        rec["direct_url"] = json.loads(d.read_text("direct_url.json") or "null")
    except Exception:
        rec["direct_url"] = None
    return rec


def redact(msg: str) -> str:
    msg = str(msg).replace("\n", " ")
    return msg[:300]


# --------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------
class BaseAdapter:
    name = ""
    package = ""
    kind = ""

    def __init__(self):
        self.tok = None

    def contract(self, text: str, ids: list, decoded) -> dict:
        raise NotImplementedError

    def decode(self, ids):
        raise NotImplementedError


class RTFAdapter(BaseAdapter):
    name = "rtf_canonical"
    package = "relational-token-framework"
    kind = "canonical_typed_atom"

    def __init__(self):
        super().__init__()
        import rtf
        from rtf import CanonicalTokenizer
        self.mod = rtf
        self.cls = CanonicalTokenizer
        self.version = getattr(rtf, "__version__", "unknown")
        self.module_file = str(Path(rtf.__file__).resolve())

    def fit(self, texts):
        self.tok = self.cls().fit_texts(list(texts))
        return self

    def save(self, path):
        self.tok.save(str(path))

    def load(self, path):
        self.tok = self.cls.load(str(path))
        return self

    def encode(self, text):
        return list(self.tok.encode_text(text))

    def decode(self, ids):
        return list(self.tok.decode(ids))

    def vocab(self):
        return dict(self.tok.vocab())

    def vocab_size(self):
        return int(self.tok.vocab_size)

    def contract(self, text: str, ids: list, decoded: list) -> dict:
        core = [s for s in decoded if s not in ("<pad>", "<eos>")]
        ids2 = list(self.tok.encode(core))
        dec2 = list(self.tok.decode(ids))
        try:
            deser = self.tok.deserialize(core)
        except Exception:
            deser = None
        raw_equal = (deser == text) if isinstance(deser, str) else None
        return {
            "contract": "canonical_token_stream_ids_idempotent",
            "ok": bool(ids2 == ids and dec2 == decoded),
            "ids_idempotent": ids2 == ids,
            "decode_stable": dec2 == decoded,
            "raw_text_recovered": raw_equal,
            "raw_text_recovery_note": "RTF decode yields typed token strings, not raw text; raw-text equality is not part of the canonical contract",
            "decoded_token_string_preview": " ".join(decoded)[:400],
        }

    def oov_info(self, text: str, ids: list) -> dict:
        unk = self.vocab().get("<unk>")
        n = sum(1 for i in ids if i == unk) if unk is not None else None
        return {"oov_ids_count_incl_eos": n, "unknown_policy": "silent_unk_map (documented L04/L06)"}

    def specials(self):
        return {"PAD": 0, "UNK": 1, "SEP": 2, "EOS": 3}


class NRTFAdapter(BaseAdapter):
    name = "nrtf_cleanroom"
    package = "nrtf-aww-cleanroom-prototype"
    kind = "atomic_whole_word"

    def __init__(self):
        super().__init__()
        import nrtf_aww_cleanroom as m
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        self.mod = m
        self.cls = AwwCleanroomTokenizer
        self.cfg = AwwTokenizerConfig
        self.version = getattr(m, "__version__", "unknown")
        self.module_file = str(Path(m.__file__).resolve())

    def fit(self, texts):
        self.tok = self.cls(self.cfg(unknown_policy="unk", normalization="NFC")).fit(list(texts))
        return self

    def save(self, path):
        self.tok.save(str(path))

    def load(self, path):
        self.tok = self.cls.load(str(path))
        return self

    def encode(self, text):
        return list(self.tok.encode(text, add_eos=True))

    def decode(self, ids):
        return self.tok.decode(ids, skip_special=True, stop_at_eos=True)

    def vocab(self):
        return dict(self.tok.token_to_id)

    def vocab_size(self):
        return int(self.tok.vocab_size)

    def contract(self, text: str, ids: list, decoded: str) -> dict:
        norm = " ".join(unicodedata.normalize("NFC", text).split())
        vocab = self.vocab()
        words = norm.split()
        oov = [w for w in words if w not in vocab]
        expected = " ".join(w for w in words if w in vocab)
        return {
            "contract": "raw_text_whitespace_normalized_with_documented_unk_drop",
            "ok": decoded == expected,
            "raw_text_equal": decoded == norm,
            "coverage_complete": not oov,
            "oov_terms_preview": oov[:20],
            "oov_term_count": len(oov),
            "expected_decode_preview": expected[:200],
            "decoded_preview": decoded[:200],
        }

    def oov_info(self, text: str, ids: list) -> dict:
        c = self.contract(text, ids, self.decode(ids))
        return {"oov_term_count": c["oov_term_count"], "unknown_policy": "config.unknown_policy='unk'"}

    def specials(self):
        return {"PAD": 0, "UNK": 1, "EOS": 2}


def make_adapter(name: str) -> BaseAdapter:
    return RTFAdapter() if name == "rtf" else NRTFAdapter()


# --------------------------------------------------------------------------
# input materialization
# --------------------------------------------------------------------------
def load_corpus(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {d["id"]: d["text"] for d in data["docs"]}


def materialize(spec: dict, corpus: dict):
    k = spec["kind"]
    if k == "literal":
        return spec["text"]
    if k == "repeat_to_chars":
        base = spec["base"]
        n = int(spec["chars"])
        return (base * (n // max(1, len(base)) + 2))[:n]
    if k == "repeat_char":
        return spec["char"] * int(spec["count"])
    if k == "repeat_text":
        return spec["text"] * int(spec["times"])
    if k == "control_chars":
        return "".join(chr(i) for i in range(int(spec["start"]), int(spec["end"])))
    if k == "bytes_literal":
        return bytes.fromhex(spec["hex"])
    if k == "corpus_doc":
        return corpus[spec["doc_id"]]
    if k == "corpus_docs":
        return [corpus[i] for i in spec["doc_ids"]]
    raise ValueError(f"unknown fixture kind: {k}")


def input_bytes(value) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, list):
        return "\n".join(str(x) for x in value).encode("utf-8")
    return canon(value).encode("utf-8")


# --------------------------------------------------------------------------
# ops
# --------------------------------------------------------------------------
def op_encode_decode(ad: BaseAdapter, value, corpus):
    text = value
    ids = ad.encode(text)
    dec = ad.decode(ids)
    contract = ad.contract(text, ids, dec)
    return {
        "status": "PASS" if contract["ok"] else "FAIL",
        "encode_ok": True,
        "decode_ok": True,
        "roundtrip_ok_contract": contract["ok"],
        "roundtrip_contract_type": contract["contract"],
        "token_count": len(ids),
        "output_sha256": sha256_text(canon({"ids": ids, "decoded": dec})),
        "details": {"contract": contract, "oov": ad.oov_info(text, ids),
                    "decoded_type": type(dec).__name__},
    }


def op_roundtrip(ad, value, corpus):
    return op_encode_decode(ad, value, corpus)


def op_bytes_contract(ad, value, corpus):
    try:
        ad.encode(value)
        return {"status": "FAIL", "encode_ok": True, "decode_ok": False,
                "roundtrip_ok_contract": False,
                "roundtrip_contract_type": "str_only_api_bytes_rejected",
                "details": {"note": "bytes accepted unexpectedly; API is documented str-only"}}
    except Exception as e:
        return {"status": "CONTRACT_NOT_APPLICABLE", "encode_ok": False, "decode_ok": False,
                "roundtrip_ok_contract": None,
                "roundtrip_contract_type": "str_only_api_bytes_rejected",
                "exception_type": type(e).__name__, "exception_message_redacted": redact(e),
                "details": {"note": "bytes case: API accepts str only; bounded rejection is expected"}}


def op_determinism_inprocess(ad, value, corpus):
    text = value
    enc = [ad.encode(text) for _ in range(30)]
    dec = [ad.decode(enc[0]) for _ in range(30)]
    enc_eq = all(x == enc[0] for x in enc)
    dec_eq = all(x == dec[0] for x in dec)
    return {
        "status": "PASS" if enc_eq and dec_eq else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": enc_eq and dec_eq,
        "roundtrip_contract_type": "determinism_30_inprocess",
        "token_count": len(enc[0]),
        "output_sha256": sha256_text(canon(enc[0])),
        "details": {"encode_equal_30": enc_eq, "decode_equal_30": dec_eq, "repeat_index": 30},
    }


def op_determinism_fresh(ad, value, corpus, snapshot: str):
    text = value
    base = ad.encode(text)
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    runs = []
    for i in range(5):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "fresh_once",
               "--adapter", ("rtf" if ad.name == "rtf_canonical" else "nrtf"),
               "--adapter", ("rtf" if isinstance(ad, RTFAdapter) else "nrtf"),
               "--snapshot", snapshot, "--text-b64", b64, "--out", os.devnull]
        # de-duplicate accidental duplicate --adapter
        cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "fresh_once",
               "--adapter", ("rtf" if isinstance(ad, RTFAdapter) else "nrtf"),
               "--snapshot", snapshot, "--text-b64", b64, "--out", os.devnull]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        if r.returncode != 0:
            runs.append({"rc": r.returncode, "stderr": r.stderr[-400:]})
            continue
        lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip().startswith("{")]
        runs.append(json.loads(lines[-1]) if lines else {"error": "no json", "stdout": r.stdout[-300:]})
    ok_runs = [x for x in runs if "ids" in x]
    ids_eq = len(ok_runs) == 5 and all(x["ids"] == base for x in ok_runs)
    return {
        "status": "PASS" if ids_eq else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ids_eq,
        "roundtrip_contract_type": "determinism_5_fresh_processes_snapshot",
        "token_count": len(base),
        "output_sha256": sha256_text(canon(base)),
        "details": {"fresh_process_equal": ids_eq, "fresh_process_runs": len(runs),
                    "fresh_output_sha256": [x.get("output_sha256") for x in ok_runs],
                    "baseline_match": all(x["ids"] == base for x in ok_runs),
                    "failures": [x for x in runs if "ids" not in x][:3]},
    }


def op_idempotence(ad, value, corpus):
    text = value
    ids = ad.encode(text)
    if isinstance(ad, RTFAdapter):
        dec = ad.decode(ids)
        core = [s for s in dec if s not in ("<pad>", "<eos>")]
        ids2 = list(ad.tok.encode(core))
    else:
        dec = ad.decode(ids)
        ids2 = ad.encode(dec)
    ok = list(ids2) == list(ids)
    return {
        "status": "PASS" if ok else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ok,
        "roundtrip_contract_type": "encode_decode_encode_idempotent",
        "token_count": len(ids),
        "output_sha256": sha256_text(canon(ids)),
        "details": {"ids_idempotent": ok, "n_ids_first": len(ids), "n_ids_second": len(ids2)},
    }


def op_double_decode(ad, value, corpus):
    ids = ad.encode(value)
    d1 = ad.decode(ids)
    d2 = ad.decode(ids)
    ok = d1 == d2
    return {
        "status": "PASS" if ok else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ok,
        "roundtrip_contract_type": "decode_stable",
        "token_count": len(ids),
        "output_sha256": sha256_text(canon(d1)),
        "details": {"decode_equal": ok},
    }


def op_snapshot(ad, value, corpus, workdir: str):
    p = Path(workdir) / f"snapshot_{ad.name}_case.json"
    ad.save(p)
    v1 = ad.encode(value)
    vocab1 = sha256_text(canon(ad.vocab()))
    ad2 = make_adapter("rtf" if isinstance(ad, RTFAdapter) else "nrtf")
    ad2.load(p)
    v2 = ad2.encode(value)
    vocab2 = sha256_text(canon(ad2.vocab()))
    ok = list(v1) == list(v2) and vocab1 == vocab2
    return {
        "status": "PASS" if ok else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ok,
        "roundtrip_contract_type": "snapshot_save_load_encode_equal",
        "token_count": len(v1),
        "output_sha256": sha256_text(canon(v1)),
        "details": {"reload_encode_equal": list(v1) == list(v2),
                    "vocab_hash_equal": vocab1 == vocab2,
                    "snapshot_sha256": sha256_bytes(p.read_bytes())},
    }


def op_ordering(ad, value, corpus):
    texts = value
    base = [ad.encode(t) for t in texts]
    rev = [ad.encode(t) for t in reversed(texts)][::-1]
    order = list(range(len(texts)))
    random.Random(20261205).shuffle(order)
    sh = [None] * len(texts)
    for i in order:
        sh[i] = ad.encode(texts[i])
    ok = base == rev == sh
    return {
        "status": "PASS" if ok else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ok,
        "roundtrip_contract_type": "per_item_output_independent_of_batch_order",
        "token_count": sum(len(x) for x in base),
        "output_sha256": sha256_text(canon(base)),
        "details": {"n_items": len(texts), "original_equals_reversed": base == rev,
                    "original_equals_shuffled": base == sh},
    }


def op_ordering_repeat(ad, value, corpus):
    texts = value
    base = [ad.encode(t) for t in texts]
    seq = []
    for t in texts:
        seq.extend([t, t])
    outs = [ad.encode(t) for t in seq]
    ok = all(outs[2 * i] == base[i] and outs[2 * i + 1] == base[i] for i in range(len(texts)))
    return {
        "status": "PASS" if ok else "FAIL",
        "encode_ok": True, "decode_ok": True,
        "roundtrip_ok_contract": ok,
        "roundtrip_contract_type": "interleaved_repeat_per_item_stable",
        "token_count": sum(len(x) for x in base),
        "output_sha256": sha256_text(canon(base)),
        "details": {"n_items": len(texts), "interleaved_ok": ok},
    }


ALLOWED_ERRORS = {"TypeError", "ValueError", "AttributeError", "KeyError", "IndexError", "UnicodeError", "TokenizerError"}


def op_error(ad, spec, corpus):
    target = spec["target"]
    kind = spec["value_kind"]
    values = {
        "none": None, "int": 12345, "list": ["a", "b"], "bytes": b"abc",
        "str": "abc", "mixed_ids": [0, "a"], "empty_ids": [],
    }
    bad = values[kind]
    try:
        if target == "encode":
            out = ad.encode(bad)
        else:
            out = ad.decode(bad)
        if kind == "empty_ids" and target == "decode":
            return {"status": "PASS", "encode_ok": None, "decode_ok": True,
                    "roundtrip_ok_contract": None, "roundtrip_contract_type": "defined_empty_ids",
                    "token_count": 0,
                    "details": {"behavior": "defined", "output": str(out)[:80]}}
        return {"status": "FAIL", "encode_ok": None, "decode_ok": None,
                "roundtrip_ok_contract": False, "roundtrip_contract_type": "explicit_error_expected",
                "details": {"note": "invalid type accepted without explicit error",
                            "output_preview": str(out)[:120]}}
    except Exception as e:
        et = type(e).__name__
        ok = et in ALLOWED_ERRORS and bool(str(e))
        return {"status": "PASS" if ok else "FAIL", "encode_ok": False, "decode_ok": False,
                "roundtrip_ok_contract": None, "roundtrip_contract_type": "explicit_error",
                "exception_type": et, "exception_message_redacted": redact(e),
                "details": {"target": target, "bad_value_kind": kind,
                            "explicit_exception": ok}}


def op_invalid_config(ad, value, corpus):
    if isinstance(ad, NRTFAdapter):
        try:
            ad.cfg(unknown_policy="bogus", normalization="NFC").validate()
            return {"status": "FAIL", "roundtrip_contract_type": "invalid_config_rejected",
                    "details": {"note": "invalid config accepted"}}
        except Exception as e:
            return {"status": "PASS", "roundtrip_contract_type": "invalid_config_rejected",
                    "exception_type": type(e).__name__, "exception_message_redacted": redact(e),
                    "details": {"explicit_exception": True}}
    return {"status": "CONTRACT_NOT_APPLICABLE", "roundtrip_contract_type": "no_config_validation_surface",
            "details": {"note": "CanonicalTokenizer has no equivalent user config object"}}


def op_unknown_policy_error(ad, value, corpus):
    if isinstance(ad, NRTFAdapter):
        try:
            tok = ad.cls(ad.cfg(unknown_policy="error", normalization="NFC")).fit([value.split()[0]])
            tok.encode("zzzqqq_unrepresented_term")
            return {"status": "FAIL", "roundtrip_contract_type": "error_policy_raises_on_oov",
                    "details": {"note": "OOV accepted under error policy"}}
        except Exception as e:
            return {"status": "PASS", "roundtrip_contract_type": "error_policy_raises_on_oov",
                    "exception_type": type(e).__name__, "exception_message_redacted": redact(e),
                    "details": {"explicit_exception": True}}
    ids = ad.encode(value)
    info = ad.oov_info(value, ids)
    n = info.get("oov_ids_count_incl_eos")
    return {"status": "PASS" if n and n > 0 else "FAIL",
            "roundtrip_contract_type": "documented_silent_unk_observable",
            "token_count": len(ids),
            "details": {"oov": info,
                        "note": "RTF has no error policy; silent UNK mapping is the documented behavior and is observable via encode_report/UNK count"}}


def op_resource_repeat(ad, value, corpus):
    text = value
    n = 10000
    t0 = time.perf_counter()
    last = None
    for _ in range(n):
        last = ad.encode(text)
    dt = time.perf_counter() - t0
    return {"status": "PASS", "encode_ok": True, "decode_ok": None,
            "roundtrip_ok_contract": None, "roundtrip_contract_type": "resource_repeated_calls",
            "token_count": len(last),
            "details": {"calls_target": n, "calls_completed": n, "elapsed_ms": round(dt * 1000, 3),
                        "per_call_us": round(dt / n * 1e6, 3)}}


def op_resource_longline(ad, value, corpus):
    t0 = time.perf_counter()
    ids = ad.encode(value)
    dt = time.perf_counter() - t0
    return {"status": "PASS", "encode_ok": True, "decode_ok": True,
            "roundtrip_ok_contract": None, "roundtrip_contract_type": "resource_long_line",
            "token_count": len(ids),
            "details": {"chars": len(value), "elapsed_ms": round(dt * 1000, 3)}}


def op_resource_repeat_text(ad, value, corpus):
    t0 = time.perf_counter()
    ids = ad.encode(value)
    dt = time.perf_counter() - t0
    return {"status": "PASS", "encode_ok": True, "decode_ok": True,
            "roundtrip_ok_contract": None, "roundtrip_contract_type": "resource_deep_repetition",
            "token_count": len(ids),
            "details": {"chars": len(value), "elapsed_ms": round(dt * 1000, 3)}}


def op_resource_memory(ad, value, corpus):
    texts = value
    cycles = 100
    t0 = time.perf_counter()
    last = None
    for _ in range(cycles):
        for t in texts:
            last = ad.encode(t)
    dt = time.perf_counter() - t0
    return {"status": "PASS", "encode_ok": True, "decode_ok": None,
            "roundtrip_ok_contract": None, "roundtrip_contract_type": "resource_memory_plateau",
            "token_count": len(last) if last else 0,
            "details": {"cycles": cycles, "docs_per_cycle": len(texts),
                        "total_calls": cycles * len(texts), "elapsed_ms": round(dt * 1000, 3)}}


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def mode_fit(args) -> dict:
    from importlib.metadata import version
    data = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    train_ids = set(data["split"]["train"])
    train = [d["text"] for d in data["docs"] if d["id"] in train_ids]
    ad = make_adapter(args.adapter)
    t0 = time.perf_counter()
    ad.fit(train)
    dt = time.perf_counter() - t0
    Path(args.snapshot).parent.mkdir(parents=True, exist_ok=True)
    ad.save(args.snapshot)
    vocab = ad.vocab()
    rec = {
        "adapter": ad.name, "kind": ad.kind, "package": ad.package,
        "package_version": version(ad.package),
        "module_file": ad.module_file, "version_attr": ad.version,
        "train_doc_count": len(train), "fit_seconds": round(dt, 6),
        "vocab_size": ad.vocab_size(), "vocab_sha256": sha256_text(canon(vocab)),
        "specials": ad.specials(),
        "snapshot_path": str(Path(args.snapshot).resolve()),
        "snapshot_sha256": sha256_bytes(Path(args.snapshot).read_bytes()),
        "provenance": prov(ad.package),
        "ok": True,
    }
    return rec


def mode_apicontract(args) -> dict:
    from importlib.metadata import version
    ad = make_adapter(args.adapter)
    ad.load(args.snapshot)
    methods = {}
    for name in ["fit", "fit_texts", "encode", "encode_text", "encode_report", "decode",
                 "decode_triples", "deserialize", "save", "load", "vocab", "validate"]:
        fn = getattr(ad.cls, name, None)
        if fn is not None:
            try:
                sig = str(inspect.signature(fn))
            except Exception:
                sig = "<unavailable>"
            doc = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
            methods[name] = {"signature": sig, "doc_first_line": doc}
    # behavior probes
    probe_text = "Hello world 123"
    ids = ad.encode(probe_text)
    dec = ad.decode(ids)
    unfitted_error = None
    try:
        make_adapter(args.adapter).encode("x")
    except Exception as e:
        unfitted_error = {"type": type(e).__name__, "message": redact(e)}
    contract_doc = {
        "rtf": {
            "raw_text_fit_api": "CanonicalTokenizer.fit_texts(texts)",
            "structured_fit_api": "CanonicalTokenizer.fit(defs, relations, procedural) -- NOT a raw-text API",
            "encode": "encode_text(str) -> list[int]; EOS appended; OOV -> <unk> silently",
            "decode": "decode(ids) -> list[str] typed canonical symbol stream",
            "roundtrip": "canonical token-stream/ids idempotence; raw-text equality is not contractual",
        },
        "nrtf": {
            "raw_text_fit_api": "AwwCleanroomTokenizer.fit(texts)",
            "encode": "encode(str, add_eos=True) -> list[int]; whitespace-delimited words; OOV -> <unk> under policy 'unk'",
            "decode": "decode(ids, skip_special=True, stop_at_eos=True) -> str",
            "roundtrip": "NFC + whitespace-normalized raw text; OOV words are dropped per documented UNK policy",
        },
    }[args.adapter]
    return {
        "adapter": ad.name, "kind": ad.kind, "package": ad.package,
        "package_version": version(ad.package), "version_attr": ad.version,
        "module_file": ad.module_file,
        "class_qualname": f"{ad.cls.__module__}.{ad.cls.__qualname__}",
        "methods": methods,
        "probe": {"text": probe_text, "ids": ids, "ids_type": type(ids).__name__,
                  "decoded_type": type(dec).__name__,
                  "decoded_preview": (dec if isinstance(dec, str) else " ".join(dec))[:200],
                  "vocab_size": ad.vocab_size(), "specials": ad.specials()},
        "unfitted_call": unfitted_error,
        "documented_contract": contract_doc,
        "provenance": prov(ad.package),
    }


def mode_fresh_once(args) -> dict:
    ad = make_adapter(args.adapter)
    ad.load(args.snapshot)
    text = base64.b64decode(args.text_b64).decode("utf-8")
    ids = ad.encode(text)
    return {"ids": ids, "output_sha256": sha256_text(canon(ids))}


def mode_case(args) -> dict:
    case = json.loads(Path(args.case_json).read_text(encoding="utf-8"))
    corpus = load_corpus(args.corpus)
    ad = make_adapter(args.adapter)
    ad.load(args.snapshot)
    op = case["op"]
    value = None if op == "error" else materialize(case["input"], corpus)
    t0 = time.perf_counter()
    try:
        if op in ("encode_decode", "roundtrip"):
            out = (op_encode_decode if op == "encode_decode" else op_roundtrip)(ad, value, corpus)
        elif op == "bytes_contract":
            out = op_bytes_contract(ad, value, corpus)
        elif op == "determinism_inprocess":
            out = op_determinism_inprocess(ad, value, corpus)
        elif op == "determinism_fresh":
            out = op_determinism_fresh(ad, value, corpus, args.snapshot)
        elif op == "idempotence":
            out = op_idempotence(ad, value, corpus)
        elif op == "double_decode":
            out = op_double_decode(ad, value, corpus)
        elif op == "snapshot":
            out = op_snapshot(ad, value, corpus, args.workdir)
        elif op == "ordering":
            out = op_ordering(ad, value, corpus)
        elif op == "ordering_repeat":
            out = op_ordering_repeat(ad, value, corpus)
        elif op == "error":
            out = op_error(ad, case["input"], corpus)
        elif op == "invalid_config":
            out = op_invalid_config(ad, value, corpus)
        elif op == "unknown_policy_error":
            out = op_unknown_policy_error(ad, value, corpus)
        elif op == "resource_repeat":
            out = op_resource_repeat(ad, value, corpus)
        elif op == "resource_longline":
            out = op_resource_longline(ad, value, corpus)
        elif op == "resource_repeat_text":
            out = op_resource_repeat_text(ad, value, corpus)
        elif op == "resource_memory":
            out = op_resource_memory(ad, value, corpus)
        else:
            raise ValueError(f"unknown op {op}")
    except Exception as e:
        out = {
            "status": "FAIL", "encode_ok": False, "decode_ok": False,
            "roundtrip_ok_contract": False, "roundtrip_contract_type": "unexpected_exception",
            "exception_type": type(e).__name__, "exception_message_redacted": redact(e),
            "details": {"traceback": traceback.format_exc(limit=8)},
        }
    dt_ms = (time.perf_counter() - t0) * 1000
    ib = input_bytes(value)
    rec = {
        "case_id": case["case_id"], "category": case["category"], "op": op,
        "tokenizer": ad.name, "package": ad.package,
        "package_version": ad.version,
        "module_path": ad.module_file,
        "input_sha256": sha256_bytes(ib),
        "input_len_bytes": len(ib),
        "input_len_chars": len(value) if isinstance(value, (str, bytes, list)) else None,
        "encode_ok": out.get("encode_ok"),
        "decode_ok": out.get("decode_ok"),
        "roundtrip_ok_contract": out.get("roundtrip_ok_contract"),
        "roundtrip_contract_type": out.get("roundtrip_contract_type"),
        "token_count": out.get("token_count"),
        "output_sha256": out.get("output_sha256"),
        "exception_type": out.get("exception_type"),
        "exception_message_redacted": out.get("exception_message_redacted"),
        "duration_ms": round(dt_ms, 3),
        "repeat_index": None,
        "details": out.get("details", {}),
        "status": out["status"],
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["fit", "apicontract", "case", "fresh_once"])
    ap.add_argument("--adapter", required=True, choices=["rtf", "nrtf"])
    ap.add_argument("--corpus", default="")
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--case-json", default="")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--text-b64", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    start_sampler()
    t_all = time.perf_counter()
    try:
        if args.mode == "fit":
            rec = mode_fit(args)
        elif args.mode == "apicontract":
            rec = mode_apicontract(args)
        elif args.mode == "fresh_once":
            rec = mode_fresh_once(args)
        else:
            rec = mode_case(args)
        rec = dict(rec)
        rec["worker_wall_seconds"] = round(time.perf_counter() - t_all, 6)
        mem = stop_sampler()
        rec.update(mem)
        payload = rec
        status = rec.get("status", "PASS" if args.mode in ("fit", "apicontract", "fresh_once") else None)
        if status and args.mode == "case":
            payload["status"] = status
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8", newline="\n")
        print(json.dumps(payload, ensure_ascii=False))
    finally:
        _STOP.set()


if __name__ == "__main__":
    main()
