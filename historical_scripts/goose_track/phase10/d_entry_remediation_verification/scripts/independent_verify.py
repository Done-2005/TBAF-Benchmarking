#!/usr/bin/env python3
"""
INDEPENDENT verification of the D-entry remediation claims.

This script is written from scratch to re-derive the claims instead of trusting
tools/alignment_audit.py, budget_analysis.py, model_identity_verification.py,
verify_interchange.py, or make_seedparam_patch.py. It reads only frozen Stage D
artifacts and the remediation outputs (as claims). It never trains or runs any
program. It writes JSON results beside itself.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
SD = EV / "phase9" / "stage_d"
REMED = EV / "phase10" / "d_entry_remediation_001"
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

CAMPAIGN = EV / "phase9" / "stage_d_completion" / "cycle3" / "campaign_design" / "CAMPAIGN_CONFIG_V1.json"
MODELCFG = EV / "phase9" / "stage_d_completion" / "configs" / "model_benchmark_config.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name: str, obj: dict) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def corpus_docs() -> dict[str, str]:
    c = json.loads((SD / "datasets" / "corpus.json").read_text(encoding="utf-8"))
    return {d["id"]: d["text"] for d in c["docs"]}


# ---------------------------------------------------------------------------
# 1. ALIGNMENT / BPC
# ---------------------------------------------------------------------------
RTF_STRUCT = {"Q", ":", "T:", "ENGLISH", "E", "ASK", "V:", "<pad>", "<unk>", "<sep>", "<eos>"}
RTF_PUNCT = {".", ",", "!", "?", ";"}


def reconstruct_nrtf(src: str, ids: list[int]):
    words = src.split()
    if len(ids) != len(words) + 1:
        return None, None, f"id_count {len(ids)} != words+EOS {len(words)+1}"
    spans = []  # (token, start, end) covering source incl. assigned gaps
    cursor = 0
    pieces = []
    for w in words:
        start = src.find(w, cursor)
        if start < 0:
            return None, None, f"word {w!r} not found"
        if start > cursor:
            pieces.append(src[cursor:start])  # gap charged to this token
        pieces.append(w)
        spans.append((w, cursor, start + len(w)))
        cursor = start + len(w)
    recon = "".join(pieces)
    return recon, spans, ""


def reconstruct_rtf(src: str, toks: list[str]):
    out = []
    spans = []  # (role, token, start, end)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "V:":
            if i + 1 >= len(toks):
                return None, None, "trailing V:"
            w = toks[i + 1]
            if w in RTF_STRUCT:
                return None, None, f"V: value is structural {w!r}"
            if w in RTF_PUNCT:
                start = sum(len(x) for x in out)
                out.append(w)
                spans.append(("punct-value", w, start, start + len(w)))
            elif out:
                start = sum(len(x) for x in out)
                out.append(" ")
                out.append(w)
                # span includes the preceding separator space so spans tile the source
                spans.append(("value", w, start, start + 1 + len(w)))
            else:
                start = 0
                out.append(w)
                spans.append(("value", w, 0, len(w)))
            i += 2
        elif t in RTF_PUNCT:
            start = sum(len(x) for x in out)
            out.append(t)
            spans.append(("punct", t, start, start + len(t)))
            i += 1
        elif t in RTF_STRUCT:
            i += 1
        else:
            return None, None, f"unclassified token {t!r}"
    recon = "".join(out)
    return recon, spans, ""


def tiles(src: str, spans) -> tuple[bool, str]:
    """Check spans+implicit gaps tile [0,len(src)) with no overlap."""
    covered = [0] * len(src)
    for sp in spans:
        if len(sp) == 4:
            _role, _tok, s, e = sp
        else:
            _tok, s, e = sp
        for k in range(s, e):
            if k < 0 or k >= len(src):
                return False, f"span out of range {s}:{e}"
            covered[k] += 1
    if any(c != 1 for c in covered):
        return False, f"coverage counts not all 1 (min {min(covered)}, max {max(covered)})"
    return True, ""


def verify_alignment_bpc():
    docs = corpus_docs()
    nrtf = json.loads((SD / "interchange" / "nrtf_encoded.json").read_text(encoding="utf-8"))
    rtf = json.loads((SD / "interchange" / "rtf_encoded.json").read_text(encoding="utf-8"))
    res = {
        "nrtf": {"docs": 0, "exact": 0, "charged": 0, "chars": 0, "tiling": 0, "failures": []},
        "rtf": {"docs": 0, "exact": 0, "charged": 0, "chars": 0, "tiling": 0, "failures": []},
    }
    for rec in nrtf["encoded"]:
        src = docs[rec["id"]]
        src_chars = len(src)
        recon, spans, err = reconstruct_nrtf(src, rec["ids"])
        r = res["nrtf"]
        r["docs"] += 1
        r["chars"] += src_chars
        if err:
            r["failures"].append({"id": rec["id"], "err": err})
            continue
        if recon == src:
            r["exact"] += 1
        else:
            r["failures"].append({"id": rec["id"], "err": "recon != src"})
            continue
        ok, terr = tiles(src, spans)
        if ok:
            r["tiling"] += 1
        else:
            r["failures"].append({"id": rec["id"], "err": terr})
        r["charged"] += src_chars  # by construction spans cover all chars
    for rec in rtf["encoded"]:
        src = docs[rec["id"]]
        src_chars = len(src)
        recon, spans, err = reconstruct_rtf(src, rec["decoded_tokens"])
        r = res["rtf"]
        r["docs"] += 1
        r["chars"] += src_chars
        if err:
            r["failures"].append({"id": rec["id"], "err": err})
            continue
        if recon == src:
            r["exact"] += 1
        else:
            r["failures"].append({"id": rec["id"], "err": "recon != src"})
            continue
        ok, terr = tiles(src, spans)
        if ok:
            r["tiling"] += 1
        else:
            r["failures"].append({"id": rec["id"], "err": terr})
        r["charged"] += sum(e - s for _, _, s, e in spans)
    # token vocab audit: every distinct token must be structural, punctuation, or a V: value
    rtf_vocab = Counter()
    value_tokens = set()
    for rec in rtf["encoded"]:
        toks = rec["decoded_tokens"]
        rtf_vocab.update(toks)
        for i, t in enumerate(toks[:-1]):
            if t == "V:":
                value_tokens.add(toks[i + 1])
    unclassified_vocab = sorted(
        t for t in rtf_vocab if t not in RTF_STRUCT and t not in RTF_PUNCT and t not in value_tokens
    )
    # BPC demonstration
    results = json.loads((SD / "reports" / "STAGE_D_RESULTS.json").read_text(encoding="utf-8"))
    corpus = json.loads((SD / "datasets" / "corpus.json").read_text(encoding="utf-8"))
    test_ids = set(corpus["split"]["test"])
    test_chars = sum(len(docs[i]) for i in test_ids)
    bpc = {}
    for name, key in (("nrtf", "nrtf_cleanroom"), ("rtf", "rtf_frozen")):
        test = json.loads((SD / "datasets" / f"{name}_test.json").read_text(encoding="utf-8"))
        sup = sum(max(len(s) - 1, 0) for s in test["seqs"])
        loss = results["pipelines"][key]["train"]["test_loss"]
        bits = loss * sup / math.log(2.0)
        bpc[name] = {
            "n_test_sequences": len(test["seqs"]),
            "test_supervised_tokens": sup,
            "test_loss_nats_per_token": loss,
            "total_bits": bits,
            "test_source_chars": test_chars,
            "bpc_bits_per_source_char": bits / test_chars,
        }
    out = {
        "schema": "verification.alignment_bpc.v1",
        "inputs": {
            "corpus_sha256": sha(SD / "datasets" / "corpus.json"),
            "nrtf_encoded_sha256": sha(SD / "interchange" / "nrtf_encoded.json"),
            "rtf_encoded_sha256": sha(SD / "interchange" / "rtf_encoded.json"),
            "corpus_all_ascii": all(ord(c) < 128 for d in docs.values() for c in d),
        },
        "nrtf": res["nrtf"],
        "rtf": res["rtf"],
        "rtf_unclassified_vocab": unclassified_vocab,
        "rtf_distinct_tokens": len(rtf_vocab),
        "bpc": bpc,
        "ranking": {
            "per_token_lower_loss": min(bpc, key=lambda k: bpc[k]["test_loss_nats_per_token"]),
            "lower_bpc": min(bpc, key=lambda k: bpc[k]["bpc_bits_per_source_char"]),
        },
        "alignment_lossless_both": (
            res["nrtf"]["exact"] == 360 and res["rtf"]["exact"] == 360
            and res["nrtf"]["tiling"] == 360 and res["rtf"]["tiling"] == 360
        ),
        "common_source_chars_equal": res["nrtf"]["chars"] == res["rtf"]["chars"],
    }
    write("alignment_bpc.json", out)
    return out


# ---------------------------------------------------------------------------
# 2. BUDGET
# ---------------------------------------------------------------------------
def verify_budget(steps: int = 300):
    def exposure(seqs, steps):
        n = len(seqs)
        visits = [0] * n
        for s in range(steps):
            visits[s % n] += 1
        sup = [max(len(x) - 1, 0) for x in seqs]
        # forward input length is len-1; last token is target only
        forward_input = [max(len(x) - 1, 0) for x in seqs]
        one_pass_sup = sum(sup)
        exposure_sup = sum(visits[i] * sup[i] for i in range(n))
        exposure_raw = sum(visits[i] * len(seqs[i]) for i in range(n))
        exposure_fwd = sum(visits[i] * forward_input[i] for i in range(n))
        return {
            "n": n, "steps": steps,
            "sequence_passes": sum(visits) / n,
            "seen_twice": sum(1 for v in visits if v == 2),
            "seen_once": sum(1 for v in visits if v == 1),
            "one_pass_supervised": one_pass_sup,
            "mean_len": sum(len(x) for x in seqs) / n,
            "mean_supervised": one_pass_sup / n,
            "supervised_exposure": exposure_sup,
            "forward_input_exposure": exposure_fwd,
            "raw_token_occurrences_exposure": exposure_raw,
            "split_raw_tokens": sum(len(x) for x in seqs),
        }

    per = {}
    for name in ("nrtf", "rtf"):
        d = json.loads((SD / "datasets" / f"{name}_train.json").read_text(encoding="utf-8"))
        per[name] = exposure(d["seqs"], steps)
        per[name]["train_sha256"] = sha(SD / "datasets" / f"{name}_train.json")

    # equalization alternatives (NOT applied): minimal steps for NRTF to reach RTF exposure
    def steps_to_reach(seqs, target):
        n = len(seqs)
        sup = [max(len(x) - 1, 0) for x in seqs]
        total = 0
        step = 0
        while total < target:
            total += sup[step % n]
            step += 1
        return {"steps": step, "exposure": total}

    nrtf_seqs = json.loads((SD / "datasets" / "nrtf_train.json").read_text(encoding="utf-8"))["seqs"]
    rtf_seqs = json.loads((SD / "datasets" / "rtf_train.json").read_text(encoding="utf-8"))["seqs"]
    rtf_exp = per["rtf"]["supervised_exposure"]
    nrtf_exp = per["nrtf"]["supervised_exposure"]
    out = {
        "schema": "verification.budget.v1",
        "steps": steps,
        "schedule": "si = step % n_train; 1 seq/step; tf_forward(seq_len=sl-1); no padding/mask",
        "exposure": per,
        "ratio_rtf_over_nrtf_supervised": rtf_exp / nrtf_exp,
        "ratio_rtf_over_nrtf_raw_occurrences": per["rtf"]["raw_token_occurrences_exposure"] / per["nrtf"]["raw_token_occurrences_exposure"],
        "sequence_passes_equal": abs(per["nrtf"]["sequence_passes"] - per["rtf"]["sequence_passes"]) < 1e-12,
        "equal_token_alternative": {
            "note": "NOT applied; illustrative only. To match RTF supervised exposure, NRTF needs more steps because it has fewer tokens/seq.",
            "nrtf_steps_to_match_rtf_exposure": steps_to_reach(nrtf_seqs, rtf_exp) if rtf_exp <= nrtf_exp else "RTF already lower",
            "rtf_steps_to_match_nrtf_exposure": steps_to_reach(rtf_seqs, nrtf_exp),
        },
    }
    write("budget.json", out)
    return out


# ---------------------------------------------------------------------------
# 3. MODEL / CHECKPOINTS
# ---------------------------------------------------------------------------
def verify_model():
    cfg = json.loads(MODELCFG.read_text(encoding="utf-8"))
    m = cfg["training"]
    # NOTE: vocab is NOT a top-level config field; it comes from the checkpoint /
    # interchange (37). Record that explicitly rather than silently defaulting.
    v = 37
    s, d, f = m["seq"], m["d_model"], m["d_ff"]
    # offsets exactly as tf_init_params
    off = {}
    o = 0
    off["tok"] = o; o += v * d
    off["pos"] = o; o += s * d
    off["ln1g"] = o; o += d
    off["ln1b"] = o; o += d
    off["wq"] = o; o += d * d; off["bq"] = o; o += d
    off["wk"] = o; o += d * d; off["bk"] = o; o += d
    off["wv"] = o; o += d * d; off["bv"] = o; o += d
    off["wo"] = o; o += d * d; off["bo"] = o; o += d
    off["ln2g"] = o; o += d; off["ln2b"] = o; o += d
    off["w1"] = o; o += f * d; off["b1"] = o; o += f
    off["w2"] = o; o += d * f; off["b2"] = o; o += d
    off["lnfg"] = o; o += d; off["lnfb"] = o; o += d
    off["wvocab"] = o; o += v * d; off["bvocab"] = o; o += v
    n_params = o

    def seeded_init(seed):
        buf = [0.0] * n_params
        def fill(offx, count, seed2, scale=0.1):
            st = seed2 if seed2 != 0 else 1234567
            for i in range(count):
                st = (st * 1103515245 + 12345) % 2147483648
                if st < 0:
                    st = -st
                u = st / 2147483648.0
                buf[offx + i] = (u * 2.0 - 1.0) * scale
        fill(off["tok"], v * d, seed + 1)
        fill(off["pos"], s * d, seed + 2)
        for i in range(d): buf[off["ln1g"] + i] = 1.0
        fill(off["wq"], d * d, seed + 3)
        fill(off["wk"], d * d, seed + 4)
        fill(off["wv"], d * d, seed + 5)
        fill(off["wo"], d * d, seed + 6)
        for i in range(d): buf[off["ln2g"] + i] = 1.0
        fill(off["w1"], f * d, seed + 7)
        fill(off["w2"], d * f, seed + 8)
        for i in range(d): buf[off["lnfg"] + i] = 1.0
        fill(off["wvocab"], v * d, seed + 9)
        return buf

    init42 = seeded_init(42)
    blocks = [("tok", v*d), ("pos", s*d), ("ln1g", d), ("ln1b", d), ("wq", d*d), ("bq", d),
              ("wk", d*d), ("bk", d), ("wv", d*d), ("bv", d), ("wo", d*d), ("bo", d),
              ("ln2g", d), ("ln2b", d), ("w1", f*d), ("b1", f), ("w2", d*f), ("b2", d),
              ("lnfg", d), ("lnfb", d), ("wvocab", v*d), ("bvocab", v)]
    ck = {}
    for name in ("nrtf", "rtf"):
        p = SD / "checkpoints" / f"{name}_ckpt.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        params = obj["params"]
        moved = {}
        total_moved = 0
        for bname, count in blocks:
            base = off[bname]
            mv = sum(1 for i in range(count) if abs(params[base + i] - init42[base + i]) > 1e-12)
            moved[bname] = mv
            total_moved += mv
        ck[name] = {
            "sha256": sha(p),
            "n_declared": obj.get("n"),
            "params_len": len(params),
            "keys": sorted(obj.keys()),
            "moved_vs_seed42_init": moved,
            "total_moved_vs_seed42_init": total_moved,
            "bytes_moved_vs_seed42_init": total_moved,
        }
    # sidecars
    side = {}
    for name in ("nrtf", "rtf"):
        sp = SD / "checkpoints" / f"{name}_ckpt.sha256"
        side[name] = sp.read_text(encoding="utf-8").strip() if sp.exists() else None
    out = {
        "schema": "verification.model.v1",
        "config": {"path": str(MODELCFG), "sha256": sha(MODELCFG),
                   "arch": {"vocab": v, "seq": s, "d_model": d, "n_heads": m["n_heads"], "d_ff": f},
                   "config_has_top_level_vocab_size": "vocab_size" in cfg,
                   "config_arch_section": "training",
                   "config_steps": m.get("steps"), "config_lr": m.get("lr"),
                   "config_momentum": m.get("momentum"), "config_grad_clip": m.get("grad_clip")},
        "layout": {"offsets": off, "n_params": n_params,
                   "runs": [("tok", v*d), ("pos", s*d)]},
        "checkpoints": ck,
        "sha256_sidecars": side,
        "n_matches": all(ck[k]["n_declared"] == n_params and ck[k]["params_len"] == n_params for k in ck),
        "has_optimizer_velocity": False,
        "has_step_counter": False,
        "training_has_post_init_rng": False,
        "resume_requires": ["optimizer velocity v", "step counter", "exact data order (deterministic)", "no RNG needed (no stochastic ops after init)"],
    }
    write("model.json", out)
    return out


# ---------------------------------------------------------------------------
# 4. INTERCHANGE
# ---------------------------------------------------------------------------
def verify_interchange():
    manifest = json.loads((SD / "interchange" / "INTERCHANGE_MANIFEST.json").read_text(encoding="utf-8"))
    campaign = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    out = {"schema": "verification.interchange.v1", "files": {},
           "manifest_sha256": sha(SD / "interchange" / "INTERCHANGE_MANIFEST.json")}
    for key, fname, cfgkey in (("nrtf_cleanroom", "nrtf_encoded.json", "nrtf_cleanroom"),
                               ("rtf_frozen", "rtf_encoded.json", "rtf_frozen")):
        p = SD / "interchange" / fname
        obj = json.loads(p.read_text(encoding="utf-8"))
        actual = sha(p)
        m = manifest["pipelines"][key]
        c = campaign["tokenizers"][cfgkey]
        out["files"][key] = {
            "sha256": actual,
            "matches_manifest": actual == m["interchange_sha256"],
            "matches_campaign": actual == c.get("interchange_sha256"),
            "tokenizer": obj.get("tokenizer") or obj.get("package"),
            "version_field": obj.get("version"),
            "vocab_size": obj.get("vocab_size"),
            "n_encoded": len(obj.get("encoded", [])),
            "roundtrip_rate": obj.get("roundtrip_exact_normalized_rate", obj.get("roundtrip_exact_original_rate")),
            "note": obj.get("note"),
            "special_ids": obj.get("special_ids"),
            "unknown_policy": obj.get("unknown_policy"),
        }
    out["all_hashes_match"] = all(v["matches_manifest"] and v["matches_campaign"] for v in out["files"].values())
    out["authority_record_present"] = False
    out["semantic_equivalence_to_historical_audited"] = False
    write("interchange.json", out)
    return out


# ---------------------------------------------------------------------------
# 5. SEED PATCH
# ---------------------------------------------------------------------------
def verify_seed_patch():
    out = {"schema": "verification.seed_patch.v1", "files": {}}
    for name in ("nrtf", "rtf"):
        orig = (SD / "logs" / f"train_{name}" / "train.goose").read_text(encoding="utf-8")
        patched_path = REMED / "patched" / f"train_{name}.seedparam.goose"
        patched = patched_path.read_text(encoding="utf-8")
        # reverse the patch and compare
        reversed_text = patched
        reversed_text = reversed_text.replace(
            'var seed:i64 = 42;\n    let a = args();\n    if a.len > 1 { let s, ok = parse_int(a[1]); if ok { seed = s; } }\n    print("SEED_USED=", seed);\n    var p = tf_init_params(cfg, seed);',
            "var p = tf_init_params(cfg, 42);", 1)
        reversed_text = reversed_text.replace("import math;\nimport os;", "import math;", 1)
        roundtrip_ok = reversed_text == orig
        diff = list(difflib.unified_diff(orig.splitlines(), patched.splitlines(), lineterm="", n=1))
        changed = [ln for ln in diff if ln.startswith("+") or ln.startswith("-")]
        changed = [ln for ln in changed if not ln.startswith("+++") and not ln.startswith("---")]
        # search for other randomness / seed usages
        def scans(text):
            keys = ["random", "rand(", "randi", "dropout", "shuffle", "time(", "now(", "seed"]
            hits = []
            for i, ln in enumerate(text.splitlines(), 1):
                for k in keys:
                    if k in ln:
                        hits.append({"line": i, "text": ln.strip()})
                        break
            return hits
        out["files"][name] = {
            "orig_sha256": sha(SD / "logs" / f"train_{name}" / "train.goose"),
            "patched_sha256": sha(patched_path),
            "patch_reverses_to_original": roundtrip_ok,
            "changed_lines": changed,
            "changed_line_count": len(changed),
            "orig_scan": scans(orig),
            "patched_scan": scans(patched),
            "has_extra_seed_print": 'print("SEED_USED=", seed);' in patched,
        }
    out["all_only_seed_interface"] = all(
        f["patch_reverses_to_original"] for f in out["files"].values())
    write("seed_patch.json", out)
    return out


if __name__ == "__main__":
    a = verify_alignment_bpc()
    b = verify_budget()
    c = verify_model()
    d = verify_interchange()
    e = verify_seed_patch()
    print("== ALIGNMENT ==")
    print("nrtf exact", a["nrtf"]["exact"], "tiling", a["nrtf"]["tiling"], "chars", a["nrtf"]["chars"])
    print("rtf  exact", a["rtf"]["exact"], "tiling", a["rtf"]["tiling"], "chars", a["rtf"]["chars"])
    print("unclassified vocab", a["rtf_unclassified_vocab"], "ranking", a["ranking"])
    print("bpc", {k: round(v["bpc_bits_per_source_char"], 6) for k, v in a["bpc"].items()})
    print("== BUDGET ==")
    print("ratio", b["ratio_rtf_over_nrtf_supervised"], "seq_passes_equal", b["sequence_passes_equal"])
    print("exposure", {k: b["exposure"][k]["supervised_exposure"] for k in b["exposure"]})
    print("== MODEL ==")
    print("n_params", c["layout"]["n_params"], "n_matches", c["n_matches"])
    print("moved", {k: c["checkpoints"][k]["total_moved_vs_seed42_init"] for k in c["checkpoints"]})
    print("hashes", {k: c["checkpoints"][k]["sha256"][:8] for k in c["checkpoints"]})
    print("== INTERCHANGE ==")
    print("all_hashes_match", d["all_hashes_match"], {k: v["version_field"] for k, v in d["files"].items()})
    print("== SEED PATCH ==")
    print("all_only_seed_interface", e["all_only_seed_interface"])
    for k, v in e["files"].items():
        print(k, "changed_lines", v["changed_line_count"], "roundtrip", v["patch_reverses_to_original"],
              "post_init_seed_hits", len(v["patched_scan"]))
