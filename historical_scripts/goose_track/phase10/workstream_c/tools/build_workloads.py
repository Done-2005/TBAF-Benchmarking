"""Build the frozen Workstream C benchmark corpus and workload set.

Only the approved Stage D corpus is used as a source text (read-only). No
external download or dataset substitution occurs. Workloads that cannot be
sourced from the approved corpus are fixed, locally authored samples and are
labelled as such. Derived long/medium workloads are deterministic
concatenations of approved corpus documents and are labelled derived.

Run once before any benchmark execution. Writes:
  CORPUS_MANIFEST.json
  CORPUS_MANIFEST.sha256
  workloads/<workload_id>.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
ROOT = WS.parents[2]
APPROVED = ROOT / "evidence" / "phase9" / "stage_d" / "datasets" / "corpus.json"
BUILDER = Path(__file__).resolve()
WLDIR = WS / "workloads"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n",
                 encoding="utf-8", newline="\n")


def write_workload(wid: str, texts: list[str], klass: str, purpose: str,
                   provenance: dict) -> dict:
    p = WLDIR / f"{wid}.json"
    dump(p, {
        "workload_id": wid,
        "class": klass,
        "purpose": purpose,
        "provenance": provenance,
        "n_docs": len(texts),
        "texts": texts,
    })
    chars = sum(len(t) for t in texts)
    ub = sum(len(t.encode("utf-8")) for t in texts)
    content_sha = sha256_bytes("\x1e".join(texts).encode("utf-8"))
    return {
        "workload_id": wid,
        "class": klass,
        "purpose": purpose,
        "provenance": provenance,
        "path": f"workloads/{wid}.json",
        "file_sha256": sha256_file(p),
        "content_sha256": content_sha,
        "n_docs": len(texts),
        "chars": chars,
        "utf8_bytes": ub,
        "min_doc_chars": min((len(t) for t in texts), default=0),
        "max_doc_chars": max((len(t) for t in texts), default=0),
    }


def main() -> None:
    raw = APPROVED.read_bytes()
    corpus = json.loads(raw.decode("utf-8"))
    corpus_sha = sha256_bytes(raw)
    docs = corpus["docs"]
    by_id = {d["id"]: d["text"] for d in docs}
    split = corpus["split"]
    train = [by_id[i] for i in split["train"]]
    all_docs = [d["text"] for d in docs]

    # ordered corpus sequence for deterministic derivation
    ordered_ids = [d["id"] for d in docs]
    ordered_texts = [by_id[i] for i in ordered_ids]

    prov_corpus = {
        "source_class": "approved_stage_d_corpus",
        "path": str(APPROVED),
        "sha256": corpus_sha,
        "name": corpus.get("name"),
        "corpus_note": corpus.get("note"),
        "license_or_origin": "locally generated deterministic synthetic research corpus (see corpus note); no external source",
    }
    prov_derived = dict(prov_corpus, source_class="derived_from_approved_stage_d_corpus")
    prov_fixed = {
        "source_class": "fixed_authored_synthetic",
        "origin": "authored in tools/build_workloads.py for this benchmark; no external download",
        "builder_sha256": sha256_file(BUILDER),
    }

    entries = []

    # ---- approved corpus workloads ----
    entries.append(write_workload(
        "nl_train_251", train, "approved_corpus",
        "Primary encode/decode throughput on the tokenizer fit corpus (251 docs).",
        dict(prov_corpus, subset="train")))
    entries.append(write_workload(
        "nl_all_360", all_docs, "approved_corpus",
        "Encode/decode throughput over the full approved corpus (360 docs, includes OOV docs).",
        dict(prov_corpus, subset="all")))

    short = [t for t in all_docs if len(t) <= 30]
    medium = [t for t in all_docs if 31 <= len(t) <= 45]
    long_ = [t for t in all_docs if len(t) >= 46]
    entries.append(write_workload(
        "len_short", short, "approved_corpus",
        "Corpus-relative short documents (<=30 chars) from the approved corpus.",
        dict(prov_corpus, subset="length_tier_short")))
    entries.append(write_workload(
        "len_medium", medium, "approved_corpus",
        "Corpus-relative medium documents (31-45 chars) from the approved corpus.",
        dict(prov_corpus, subset="length_tier_medium")))
    entries.append(write_workload(
        "len_long", long_, "approved_corpus",
        "Corpus-relative long documents (>=46 chars) from the approved corpus.",
        dict(prov_corpus, subset="length_tier_long")))

    # ---- derived longform / medium (deterministic concatenation) ----
    def concat_to(target: int, start: int) -> str:
        parts = []
        n = 0
        k = 0
        while n < target:
            t = ordered_texts[(start + k) % len(ordered_texts)]
            parts.append(t)
            n += len(t) + 1
            k += 1
        return " ".join(parts)

    longform = [concat_to(10240, i * 37) for i in range(100)]
    entries.append(write_workload(
        "longform_100x10k", longform, "derived_from_approved_corpus",
        "100 derived long documents, each built by deterministic concatenation of approved "
        "corpus documents to >=10,240 chars (protocol NL-longform shape).",
        dict(prov_derived, recipe="concat ordered corpus docs from offset i*37 until >=10240 chars, join with single space")))

    medium_mb = [concat_to(102400, i * 53) for i in range(100)]
    entries.append(write_workload(
        "derived_medium_10mb", medium_mb, "derived_from_approved_corpus",
        "100 derived ~100 KB documents (~10 MB total) built by deterministic concatenation "
        "of approved corpus documents. Synthetic-derived scaling workload, NOT natural language.",
        dict(prov_derived, recipe="concat ordered corpus docs from offset i*53 until >=102400 chars, join with single space")))

    # ---- fixed authored synthetic: multilingual ----
    multilingual = [
        "caf\u00e9 na\u00efve r\u00e9sum\u00e9 S\u00e3o Paulo \u0152uvre fa\u00e7ade",
        "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440 \u044d\u0442\u043e \u0442\u0435\u0441\u0442 \u0442\u043e\u043a\u0435\u043d\u0438\u0437\u0430\u0446\u0438\u0438",
        "\u039a\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1 \u03ba\u03cc\u03c3\u03bc\u03b5 \u03b1\u03c5\u03c4\u03ae \u03b5\u03af\u03bd\u03b1\u03b9 \u03bc\u03b9\u03b1 \u03b4\u03bf\u03ba\u03b9\u03bc\u03ae",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 \u0647\u0630\u0627 \u0627\u062e\u062a\u0628\u0627\u0631",
        "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd \u05d6\u05d4 \u05de\u05d1\u05d7\u05df",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e \u092f\u0939 \u090f\u0915 \u092a\u0930\u0940\u0915\u094d\u0937\u0923 \u0939\u0948",
        "\u4f60\u597d\u4e16\u754c \u8fd9\u662f\u4e00\u4e2a\u6d4b\u8bd5",
        "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c \u3053\u308c\u306f\u30c6\u30b9\u30c8\u3067\u3059",
        "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4 \uc774\uac83\uc740 \ud14c\uc2a4\ud2b8\uc785\ub2c8\ub2e4",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01 \u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e01\u0e32\u0e23\u0e17\u0e14\u0e2a\u0e2d\u0e1a",
        "\u0645\u0631\u062d\u0628\u0627 \u4f60\u597d \u041f\u0440\u0438\u0432\u0435\u0442 \u03b3\u03b5\u03b9\u03b1 \u05e9\u05dc\u05d5\u05dd \u0928\u092e\u0938\u094d\u0924\u0947 \U0001F680\U0001F30D",
        "\U0001F469\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466 \U0001F30D \U0001F680 \U0001F9EA \u00e9\u0301 e\u0301",
    ]
    entries.append(write_workload(
        "multilingual_11docs", multilingual, "fixed_authored_synthetic",
        "Fixed multilingual sample covering 11 scripts plus mixed-script and ZWJ/combining text.",
        dict(prov_fixed, scripts=["Latin-diacritics", "Cyrillic", "Greek", "Arabic", "Hebrew",
                                  "Devanagari", "Han", "Japanese", "Hangul", "Thai", "mixed", "emoji"])))

    # ---- fixed authored synthetic: code/mixed, repeated to ~1 MB ----
    code_block = (
        "def tokenize_batch(documents, tokenizer, add_eos=True):\n"
        "    # Encode each document and return the ids in input order.\n"
        "    outputs = []\n"
        "    for doc in documents:\n"
        "        ids = tokenizer.encode(doc, add_eos=add_eos)\n"
        "        outputs.append(ids)\n"
        "    return outputs\n\n"
        "class BenchmarkHarness:\n"
        "    \"\"\"Measure encode/decode latency on a fixed workload.\"\"\"\n"
        "    def __init__(self, corpus, repetitions=30):\n"
        "        self.corpus = corpus\n"
        "        self.repetitions = repetitions\n"
        "    def run(self):\n"
        "        # Warmup is discarded; measured reps are retained verbatim.\n"
        "        for _ in range(5):\n"
        "            self._one_rep()\n"
        "        return [self._one_rep() for _ in range(self.repetitions)]\n\n"
        "SELECT id, text FROM corpus WHERE split = 'train' ORDER BY id;\n"
        "// Mixed natural-language note: the quick brown fox jumps over the lazy dog.\n"
        "# Numeric and punctuation stress: 0123456789 []{}()<>+-*/=.,;:!?\"'\n"
    )
    target = 1_000_000
    reps = target // len(code_block) + 1
    code_big = (code_block * reps)[:target]
    code_docs = [code_big[i * 100_000:(i + 1) * 100_000] for i in range(10)]
    entries.append(write_workload(
        "code_mixed_1mb", code_docs, "fixed_authored_synthetic",
        "~1 MB fixed authored code+NL mix (10 x 100 KB docs). Structural stress, not natural language.",
        dict(prov_fixed, recipe="repeat fixed authored code/NL block to 1,000,000 chars, split into 10 docs")))

    # ---- fixed authored synthetic: adversarial boundary ----
    adversarial = [
        "",
        " " * 20,
        "!" * 4096,
        "".join(chr(i) for i in range(1, 32)),
        "e\u0301" * 1000,
        "\U0001F469\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466" * 100,
        "\u202eabc\u202c" * 1000,
        ("the quick brown fox jumps over the lazy dog. " * 1457)[:65536],
        "a" * 262144,
    ]
    entries.append(write_workload(
        "adversarial_boundary", adversarial, "fixed_authored_synthetic",
        "Fixed adversarial/boundary set: empty, whitespace, punctuation run, control chars, "
        "combining marks, ZWJ, bidi override, 64 KB phrase, 256 KB single-char run.",
        dict(prov_fixed)))

    # ---- fixed authored synthetic scaling tiers ----
    base = "the robot finds a cup because the dog sees a map. "
    for n in (64, 256, 1024, 4096, 16384, 65536, 262144, 1048576):
        text = (base * (n // len(base) + 2))[:n]
        entries.append(write_workload(
            f"scaling_{n}", [text], "fixed_authored_synthetic",
            f"Scaling tier: exactly {n} chars from a fixed repeated sentence. "
            "Synthetic scaling, NOT natural-language performance.",
            dict(prov_fixed, recipe=f"repeat fixed base sentence truncated to exactly {n} chars")))

    # ---- manifest ----
    manifest = {
        "schema": "phase10.workstream_c.corpus_manifest.v1",
        "generated": "2026-12-05",
        "approved_corpus": {
            "path": str(APPROVED),
            "sha256": corpus_sha,
            "name": corpus.get("name"),
            "note": corpus.get("note"),
            "document_count": len(docs),
            "total_chars": sum(len(t) for t in all_docs),
            "total_utf8_bytes": sum(len(t.encode("utf-8")) for t in all_docs),
            "splits": {k: len(v) for k, v in split.items()},
            "license_or_origin": "locally generated deterministic synthetic research corpus; no external source",
        },
        "availability": {
            "natural_language_NL_small": "NOT_AVAILABLE: approved corpus is synthetic, not natural language",
            "natural_language_NL_medium_10_100MB": "NOT_AVAILABLE: approved corpus total is ~13 KB; no external download permitted",
            "natural_language_NL_longform": "DERIVED_FROM_APPROVED_CORPUS only (concatenation), not natural-language source documents",
            "independent_multilingual_sources": "NOT_AVAILABLE: fixed authored sample used instead; no external source",
            "code_mixed": "FIXED_AUTHORED_SYNTHETIC, repeated to ~1 MB",
            "adversarial_boundary": "FIXED_AUTHORED_SYNTHETIC",
            "scaling": "FIXED_AUTHORED_SYNTHETIC repeated sentence; no natural-language extrapolation",
        },
        "fairness": {
            "identical_inputs": True,
            "one_workload_file_shared_by_both_tokenizers": True,
            "frozen_before_first_run": True,
        },
        "builder": {"path": str(BUILDER), "sha256": sha256_file(BUILDER)},
        "workloads": entries,
    }
    dump(WS / "CORPUS_MANIFEST.json", manifest)
    lines = []
    lines.append(f"{sha256_file(WS / 'CORPUS_MANIFEST.json')}  CORPUS_MANIFEST.json")
    for e in entries:
        lines.append(f"{e['file_sha256']}  {e['path']}")
    (WS / "CORPUS_MANIFEST.sha256").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8", newline="\n")
    print(json.dumps({
        "ok": True,
        "approved_corpus_sha256": corpus_sha,
        "workloads": len(entries),
        "total_workload_bytes": sum(e["utf8_bytes"] for e in entries),
        "tiers": {
            "train_docs": len(train), "all_docs": len(all_docs),
            "short": len(short), "medium": len(medium), "long": len(long_),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
