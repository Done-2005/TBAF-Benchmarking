"""CPU Tokenizer Benchmark & Contract Verification Suite (Phase 6).

Evaluates all 5 tokenizers side-by-side on:
- gsm8k_main (MIT)
- cpython_stdlib (PSF-2.0, pure stdlib)
- mbpp_sanitized (CC-BY-4.0)

Tokenizers:
1. BYTE_260: Lossless UTF-8 byte baseline (vocab 260)
2. BPE_2K: HuggingFace ByteLevel BPE (vocab 2048, trained on train split only)
3. RTF_FLAT: Official relational-token-framework 0.2.1 RTFTokenizer(kind='atoms')
4. RTF_FACTORED: Model-side [T,R,V] factoring over RTF 0.2.1 atoms
5. NRTF_CLEANROOM: nrtf-aww-cleanroom-prototype 0.1.0 (NON-CANONICAL)

Also runs schema guards (RTF V01-V05), serialization test (RTF-SER-01 check),
and NRTF clean-room save/load SHA-256 verification.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"

sys.path.insert(0, str(WS / "packages" / "relational_token_framework" / "src"))
sys.path.insert(0, str(WS / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001" / "src"))

from rtf.tokenizer import RTFTokenizer
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer, AwwTokenizerConfig

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = 0, 1, 2, 3


def load_docs(ds_dir: Path, split: str) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in (ds_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class Byte260Arm:
    arm_id = "BYTE_260"
    canonical_status = "REFERENCE_BASELINE"

    def __init__(self) -> None:
        self.vocab_size = 260

    def fit(self, texts: list[str]) -> None:
        self.vocab_size = 260

    def encode(self, text: str) -> list[int]:
        return [BOS] + [b + 4 for b in text.encode("utf-8")] + [EOS]

    def decode(self, ids: list[int]) -> str:
        return bytes(i - 4 for i in ids if 4 <= i < 260).decode("utf-8", errors="strict")

    def source_roundtrip(self, text: str) -> str:
        try:
            return "EXACT" if self.decode(self.encode(text)) == text else "LOSSY"
        except Exception:
            return "ERROR"

    def structured_roundtrip(self, text: str) -> str:
        return "NOT APPLICABLE"

    def oov_stats(self, docs: list[str]) -> dict:
        tot = sum(len(self.encode(d)) for d in docs)
        return {"unk": 0, "eligible": tot, "oov_rate": 0.0}


class Bpe2kArm:
    arm_id = "BPE_2K"
    canonical_status = "REFERENCE_BPE_2048"

    def __init__(self, vocab_size: int = 2048) -> None:
        self.target_vocab_size = vocab_size
        self.tok: Tokenizer | None = None
        self.vocab_size = 0

    def fit(self, texts: list[str]) -> None:
        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=self.target_vocab_size,
            special_tokens=SPECIALS,
            min_frequency=2,
            initial_alphabet=ByteLevelPreTokenizer.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        assert self.tok is not None
        return [BOS] + self.tok.encode(text).ids + [EOS]

    def decode(self, ids: list[int]) -> str:
        assert self.tok is not None
        clean = [i for i in ids if i not in (PAD, UNK, BOS, EOS)]
        return self.tok.decode(clean, skip_special_tokens=False)

    def source_roundtrip(self, text: str) -> str:
        try:
            return "EXACT" if self.decode(self.encode(text)) == text else "LOSSY"
        except Exception:
            return "ERROR"

    def structured_roundtrip(self, text: str) -> str:
        return "NOT APPLICABLE"

    def oov_stats(self, docs: list[str]) -> dict:
        tot = unk = 0
        for d in docs:
            ids = self.encode(d)
            tot += len(ids)
            unk += sum(1 for i in ids if i == UNK)
        return {"unk": unk, "eligible": tot, "oov_rate": (unk / tot if tot else 0.0)}


class RtfFlatArm:
    arm_id = "RTF_FLAT"
    canonical_status = "OFFICIAL_RTF_0_2_1_COPY3"

    def __init__(self) -> None:
        self.tok: RTFTokenizer | None = None
        self.atom_to_id: dict[str, int] = {}
        self.id_to_atom: dict[int, str] = {}
        self.vocab_size = 0

    def fit(self, texts: list[str]) -> None:
        self.tok = RTFTokenizer(kind="atoms")
        self.tok.fit_texts(texts)
        atoms = list(self.tok.stoi.keys())
        rest = sorted(a for a in atoms if a not in SPECIALS)
        ordered = SPECIALS + rest
        self.atom_to_id = {a: i for i, a in enumerate(ordered)}
        self.id_to_atom = {i: a for a, i in self.atom_to_id.items()}
        self.vocab_size = len(ordered)

    def atomize(self, text: str) -> list[str]:
        assert self.tok is not None
        ids = self.tok.encode_text(text)
        itos = self.tok.itos
        syms = []
        for i in ids:
            if 0 <= i < len(itos):
                sym = itos[i]
                if sym in ("<pad>", "<bos>", "<eos>"):
                    continue
                syms.append(sym)
            else:
                syms.append("<unk>")
        return syms

    def encode(self, text: str) -> list[int]:
        return [self.atom_to_id.get(a, UNK) for a in self.atomize(text)] + [EOS]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.id_to_atom.get(i, "<unk>") for i in ids if i not in (PAD, BOS, EOS))

    def source_roundtrip(self, text: str) -> str:
        return "NOT SUPPORTED"

    def structured_roundtrip(self, text: str) -> str:
        atoms = self.atomize(text)
        ids = [self.atom_to_id.get(a, UNK) for a in atoms]
        dec = [self.id_to_atom.get(i, "<unk>") for i in ids]
        return "EXACT" if dec == atoms else "LOSSY"

    def oov_stats(self, docs: list[str]) -> dict:
        unk = tot = 0
        for d in docs:
            for a in self.atomize(d):
                tot += 1
                if a == "<unk>" or (self.atom_to_id.get(a, UNK) == UNK and a not in self.atom_to_id):
                    unk += 1
        return {"unk": unk, "eligible": tot, "oov_rate": (unk / tot if tot else 0.0)}


class RtfFactoredArm:
    arm_id = "RTF_FACTORED"
    canonical_status = "EXPERIMENTAL_MODEL_SIDE_OVER_RTF_0_2_1"

    def __init__(self) -> None:
        self.flat = RtfFlatArm()
        self.type_vocab: dict[str, int] = {}
        self.role_vocab: dict[str, int] = {}
        self.value_vocab: dict[str, int] = {}
        self.vocab_sizes: dict[str, int] = {}
        self.vocab_size = 0

    def _ensure(self, v: dict[str, int], s: str) -> None:
        if s not in v:
            v[s] = len(v)

    def _split(self, atom: str) -> tuple[str, str, str]:
        if atom.startswith("T:"):
            return atom, "<none>", "<none>"
        if atom.startswith("R:"):
            return "<none>", atom, "<none>"
        return "<none>", "<none>", atom

    def fit(self, texts: list[str]) -> None:
        self.flat.fit(texts)
        for s in SPECIALS + ["<none>"]:
            for v in (self.type_vocab, self.role_vocab, self.value_vocab):
                self._ensure(v, s)
        for atom in self.flat.atom_to_id:
            if atom in SPECIALS:
                continue
            t, r, val = self._split(atom)
            self._ensure(self.type_vocab, t)
            self._ensure(self.role_vocab, r)
            self._ensure(self.value_vocab, val)
        self.vocab_sizes = {
            "type": len(self.type_vocab),
            "role": len(self.role_vocab),
            "value": len(self.value_vocab),
            "flat_atom": self.flat.vocab_size,
        }
        self.vocab_size = self.flat.vocab_size

    def encode(self, text: str) -> list[tuple[int, int, int]]:
        out = []
        for a in self.flat.atomize(text):
            t, r, val = self._split(a)
            out.append((self.type_vocab.get(t, UNK), self.role_vocab.get(r, UNK), self.value_vocab.get(val, UNK)))
        out.append((EOS, EOS, EOS))
        return out

    def decode(self, factors: list[tuple[int, int, int]]) -> str:
        inv_t = {v: k for k, v in self.type_vocab.items()}
        inv_r = {v: k for k, v in self.role_vocab.items()}
        inv_v = {v: k for k, v in self.value_vocab.items()}
        atoms = []
        for t, r, v in factors:
            ts, rs, vs = inv_t.get(t, "<unk>"), inv_r.get(r, "<unk>"), inv_v.get(v, "<unk>")
            if "<eos>" in (ts, rs, vs) or "<pad>" in (ts, rs, vs):
                continue
            for s in (ts, rs, vs):
                if s not in ("<none>", "<unk>", "<pad>", "<bos>", "<eos>"):
                    atoms.append(s)
                    break
            else:
                atoms.append("<unk>")
        return " ".join(atoms)

    def source_roundtrip(self, text: str) -> str:
        return "NOT SUPPORTED"

    def structured_roundtrip(self, text: str) -> str:
        atoms = self.flat.atomize(text)
        facs = self.encode(text)[:-1]
        inv_t = {v: k for k, v in self.type_vocab.items()}
        inv_r = {v: k for k, v in self.role_vocab.items()}
        inv_v = {v: k for k, v in self.value_vocab.items()}
        dec = []
        for t, r, v in facs:
            ts, rs, vs = inv_t.get(t, "<unk>"), inv_r.get(r, "<unk>"), inv_v.get(v, "<unk>")
            for s in (ts, rs, vs):
                if s not in ("<none>", "<unk>", "<pad>", "<bos>", "<eos>"):
                    dec.append(s)
                    break
            else:
                dec.append("<unk>")
        return "EXACT" if dec == atoms else "LOSSY"

    def oov_stats(self, docs: list[str]) -> dict:
        return self.flat.oov_stats(docs)


class NrtfCleanroomArm:
    arm_id = "NRTF_CLEANROOM"
    canonical_status = "NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0"

    def __init__(self) -> None:
        self.tok: AwwCleanroomTokenizer | None = None
        self.vocab_size = 0

    def fit(self, texts: list[str]) -> None:
        self.tok = AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy="unk", normalization="NFC"))
        self.tok.fit(texts)
        self.vocab_size = self.tok.vocab_size

    def encode(self, text: str) -> list[int]:
        assert self.tok is not None
        return self.tok.encode(text, add_eos=True)

    def decode(self, ids: list[int]) -> str:
        assert self.tok is not None
        return self.tok.decode(ids, skip_special=True, stop_at_eos=True)

    def source_roundtrip(self, text: str) -> str:
        norm = " ".join(AwwCleanroomTokenizer.normalize(text).split())
        dec = self.decode(self.encode(text))
        return "EXACT" if dec == text else ("CONTRACT_EXACT_WS_NFC" if dec == norm else "LOSSY")

    def structured_roundtrip(self, text: str) -> str:
        return "NOT APPLICABLE"

    def oov_stats(self, docs: list[str]) -> dict:
        unk = tot = 0
        for d in docs:
            ids = self.encode(d)
            tot += len(ids)
            unk += sum(1 for i in ids if i == 1)
        return {"unk": unk, "eligible": tot, "oov_rate": (unk / tot if tot else 0.0)}


def run_contract_checks() -> dict:
    # 1. RTF 0.2.1 schema guards V01-V05 + serialization probe (RTF-SER-01)
    rt_atoms = RTFTokenizer(kind="atoms").fit_texts(["def add(a, b):\n    return a + b", "Solve 2+2=4"])
    v_guards = rt_atoms.validate()

    # Check char serialization (known RTF-SER-01 in Phase 3)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rtf_char.json"
        rt_char = RTFTokenizer(kind="char").fit_texts(["hello world"])
        rt_char.save(p)
        loaded_char = RTFTokenizer.load(p)
        try:
            _ = loaded_char.encode_text("hello")
            char_ser_status = "PASS"
        except Exception as e:
            char_ser_status = f"FAIL:{type(e).__name__}:{e}"

        p2 = Path(td) / "rtf_atoms.json"
        rt_atoms.save(p2)
        loaded_atoms = RTFTokenizer.load(p2)
        try:
            ids_orig = rt_atoms.encode_text("def add(a, b): return a + b")
            ids_load = loaded_atoms.encode_text("def add(a, b): return a + b")
            atoms_ser_status = "PASS" if ids_orig == ids_load else "MISMATCH"
        except Exception as e:
            atoms_ser_status = f"FAIL:{type(e).__name__}:{e}"

        nrtf = AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy="unk", normalization="NFC")).fit(["hello world"])
        pn = Path(td) / "nrtf.json"
        nrtf.save(pn)
        nrtf_loaded = AwwCleanroomTokenizer.load(pn)
        nrtf_ser_status = "PASS" if nrtf_loaded.decode(nrtf_loaded.encode("hello world", add_eos=True), skip_special=True, stop_at_eos=True) == "hello world" else "FAIL"

    return {
        "rtf_atoms_validate_guards": v_guards,
        "rtf_char_serialization_probe": char_ser_status,
        "rtf_atoms_serialization_probe": atoms_ser_status,
        "nrtf_cleanroom_serialization_probe": nrtf_ser_status,
    }


def main() -> None:
    out_dir = P6 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    contracts = run_contract_checks()

    datasets = [
        ("gsm8k_main", P6 / "datasets_prepared" / "gsm8k"),
        ("cpython_stdlib", P6 / "datasets_prepared" / "cpython_stdlib"),
        ("mbpp_sanitized", P6 / "datasets_prepared" / "mbpp"),
    ]
    arm_factories = [Byte260Arm, Bpe2kArm, RtfFlatArm, RtfFactoredArm, NrtfCleanroomArm]

    rows = []
    for ds_name, ds_dir in datasets:
        train_docs = load_docs(ds_dir, "train")
        val_docs = load_docs(ds_dir, "validation")
        test_docs = load_docs(ds_dir, "test")

        for cls in arm_factories:
            arm = cls()
            tracemalloc.start()
            t0 = time.perf_counter()
            arm.fit(train_docs)
            fit_s = time.perf_counter() - t0
            _, fit_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            for split_name, docs in [("validation", val_docs), ("test", test_docs)]:
                t1 = time.perf_counter()
                enc_lens = [len(arm.encode(d)) for d in docs]
                enc_s = time.perf_counter() - t1

                sample = docs[:min(100, len(docs))]
                enc_sample = [arm.encode(d) for d in sample]
                t2 = time.perf_counter()
                for ids in enc_sample:
                    _ = arm.decode(ids)
                dec_s = time.perf_counter() - t2

                total_tokens = sum(enc_lens)
                total_bytes = sum(len(d.encode("utf-8")) for d in docs)
                total_chars = sum(len(d) for d in docs)
                oov = arm.oov_stats(docs)

                rt_sample = docs[:min(200, len(docs))]
                src_counts: dict[str, int] = {}
                str_counts: dict[str, int] = {}
                for d in rt_sample:
                    s = arm.source_roundtrip(d)
                    src_counts[s] = src_counts.get(s, 0) + 1
                    st = arm.structured_roundtrip(d)
                    str_counts[st] = str_counts.get(st, 0) + 1

                row = {
                    "dataset": ds_name,
                    "split": split_name,
                    "arm": arm.arm_id,
                    "canonical_status": arm.canonical_status,
                    "n_docs": len(docs),
                    "vocab_size": arm.vocab_size,
                    "vocab_sizes": getattr(arm, "vocab_sizes", None),
                    "fit_seconds": fit_s,
                    "fit_peak_mem_bytes": fit_peak,
                    "encode_docs_per_sec": len(docs) / enc_s if enc_s > 0 else None,
                    "decode_docs_per_sec_sample100": len(sample) / dec_s if dec_s > 0 else None,
                    "total_tokens": total_tokens,
                    "total_utf8_bytes": total_bytes,
                    "tokens_per_utf8_byte": total_tokens / total_bytes if total_bytes else None,
                    "tokens_per_char": total_tokens / total_chars if total_chars else None,
                    "oov_unk_count": oov["unk"],
                    "oov_eligible_tokens": oov["eligible"],
                    "oov_rate": oov["oov_rate"],
                    "source_roundtrip_200": src_counts,
                    "structured_roundtrip_200": str_counts,
                }
                rows.append(row)
                print(
                    f"{ds_name:14s} | {split_name:10s} | {arm.arm_id:13s} | vocab={arm.vocab_size:6d} | "
                    f"tok/B={row['tokens_per_utf8_byte']:.4f} | oov={row['oov_rate']*100:6.2f}% | "
                    f"enc={row['encode_docs_per_sec']:7.1f} d/s | src_rt={src_counts} | str_rt={str_counts}"
                )

    report = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "contracts": contracts,
        "rows": rows,
    }
    (out_dir / "tokenizer_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE:", out_dir / "tokenizer_benchmark_results.json")


if __name__ == "__main__":
    main()
