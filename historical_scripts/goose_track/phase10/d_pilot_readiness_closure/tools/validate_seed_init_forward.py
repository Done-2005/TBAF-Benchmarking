#!/usr/bin/env python3
"""Independent scalar reimplementation of the Goose Stage D forward pass.

Purpose: validate the statically predicted seed-42 initialization (and the
parameter layout) against the *recorded* `init_train_loss` / `init_train_acc`
lines of the preserved Stage D stdout, without executing Goose.

The arithmetic follows `train.goose` operation-for-operation (pure Python
floats, source loop order). libm exp/log/sqrt are used; a tiny difference from
the Goose runtime is possible, so the comparison records the absolute delta
instead of assuming bit equality.

Read-only. Writes results/seed_init_forward_check.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict_seed_init import REGIONS, init_vector  # noqa: E402

EV = Path(r"C:\Users\Done m s\RTF-V5\NRTF_GOOSE_MODEL_RESEARCH_001\evidence")
STAGE_D = EV / "phase9" / "stage_d"
OUT = HERE.parent / "results" / "seed_init_forward_check.json"

V, SEQ, D, NH, DFF = 37, 48, 16, 2, 32
EPS = 1e-5

OFF = {name: off for name, off, _n, _s, _k in REGIONS}


def ln(x, gamma_off, beta_off, p):
    t = len(x)
    out = [[0.0] * D for _ in range(t)]
    for r in range(t):
        row = x[r]
        m = 0.0
        for j in range(D):
            m = m + row[j]
        m = m / D
        v = 0.0
        for j in range(D):
            dd = row[j] - m
            v = v + dd * dd
        v = v / D
        inv = 1.0 / math.sqrt(v + EPS)
        for j in range(D):
            xh = (row[j] - m) * inv
            out[r][j] = xh * p[gamma_off + j] + p[beta_off + j]
    return out


def linear(x, w_off, b_off, p, out_d, in_d):
    y = []
    for row in x:
        o_row = []
        for o in range(out_d):
            s = p[b_off + o]
            for k in range(in_d):
                s = s + row[k] * p[w_off + o * in_d + k]
            o_row.append(s)
        y.append(o_row)
    return y


def forward(tokens, p):
    t = len(tokens)
    x = [[p[OFF["tok"] + tok * D + j] + p[OFF["pos"] + i * D + j] for j in range(D)]
         for i, tok in enumerate(tokens)]
    xln1 = ln(x, OFF["ln1g"], OFF["ln1b"], p)

    q = linear(xln1, OFF["wq"], OFF["bq"], p, D, D)
    k = linear(xln1, OFF["wk"], OFF["bk"], p, D, D)
    v = linear(xln1, OFF["wv"], OFF["bv"], p, D, D)
    dk = D // NH
    scale = 1.0 / math.sqrt(dk)
    ctx = [[0.0] * D for _ in range(t)]
    for hh in range(NH):
        offh = hh * dk
        for i in range(t):
            scores = []
            mval = -1e9
            for j in range(i + 1):
                s = 0.0
                for dd in range(dk):
                    s = s + q[i][offh + dd] * k[j][offh + dd]
                s = s * scale
                scores.append(s)
                if s > mval:
                    mval = s
            sumexp = 0.0
            att = []
            for j in range(i + 1):
                s = 0.0
                for dd in range(dk):
                    s = s + q[i][offh + dd] * k[j][offh + dd]
                s = s * scale
                e = math.exp(s - mval)
                att.append(e)
                sumexp = sumexp + e
            for j in range(i + 1):
                att[j] = att[j] / sumexp
            for j in range(i + 1):
                for dd in range(dk):
                    ctx[i][offh + dd] = ctx[i][offh + dd] + att[j] * v[j][offh + dd]
    attn_out = linear(ctx, OFF["wo"], OFF["bo"], p, D, D)
    r1 = [[x[i][j] + attn_out[i][j] for j in range(D)] for i in range(t)]

    xln2 = ln(r1, OFF["ln2g"], OFF["ln2b"], p)
    ff1 = linear(xln2, OFF["w1"], OFF["b1"], p, DFF, D)
    ff1a = [[v if v >= 0.0 else 0.0 for v in row] for row in ff1]
    ff2 = linear(ff1a, OFF["w2"], OFF["b2"], p, D, DFF)
    r2 = [[r1[i][j] + ff2[i][j] for j in range(D)] for i in range(t)]

    xlnf = ln(r2, OFF["lnfg"], OFF["lnfb"], p)
    return linear(xlnf, OFF["wvocab"], OFF["bvocab"], p, V, D)


def eval_split(seqs, p):
    total_loss = 0.0
    total_tok = 0
    correct = 0
    for seq in seqs:
        sl = len(seq)
        if sl < 2:
            continue
        logits = forward(seq[:-1], p)
        for i in range(sl - 1):
            row = logits[i]
            tgt = seq[i + 1]
            mval = -1e9
            for lv in row:
                if lv > mval:
                    mval = lv
            se = 0.0
            for lv in row:
                se = se + math.exp(lv - mval)
            total_loss = total_loss + (mval + math.log(se) - row[tgt])
            bi = 0
            bv = -1e9
            for j, lv in enumerate(row):
                if lv > bv:
                    bv = lv
                    bi = j
            if bi == tgt:
                correct = correct + 1
            total_tok = total_tok + 1
    return total_loss / total_tok, correct / total_tok, total_tok


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recorded_init(name: str) -> dict:
    path = STAGE_D / "logs" / f"train_{name}" / "stdout.txt"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    parts = dict(kv.split("=", 1) for kv in first.split(" "))
    return {"line": first, "loss": float(parts["init_train_loss"]), "acc": float(parts["init_train_acc"])}


def main() -> int:
    p = init_vector(42)
    report = {
        "schema": "phase10.d_pilot_readiness_closure.seed_init_forward_check.v1",
        "source_model": str(STAGE_D / "logs" / "train_nrtf" / "train.goose"),
        "source_model_sha256": sha(STAGE_D / "logs" / "train_nrtf" / "train.goose"),
        "init_vector_fingerprint_sha256": hashlib.sha256(
            ",".join(format(x, ".17g") for x in p).encode("ascii")).hexdigest(),
        "mode": "READ_ONLY scalar reimplementation; no Goose execution",
        "pipelines": {},
    }
    for name in ("nrtf", "rtf"):
        ds = STAGE_D / "datasets" / f"{name}_train.json"
        seqs = json.loads(ds.read_text(encoding="utf-8"))["seqs"]
        loss, acc, nt = eval_split(seqs, p)
        rec = recorded_init(name)
        report["pipelines"][name] = {
            "dataset": str(ds), "dataset_sha256": sha(ds),
            "computed": {"init_loss": loss, "init_acc": acc, "scored_tokens": nt},
            "recorded": rec,
            "delta_loss": loss - rec["loss"],
            "delta_acc": acc - rec["acc"],
            "abs_delta_loss": abs(loss - rec["loss"]),
            "exact_float_match": loss == rec["loss"] and acc == rec["acc"],
        }
    worst = max(v["abs_delta_loss"] for v in report["pipelines"].values())
    report["worst_abs_delta_loss"] = worst
    report["verdict"] = (
        "INIT_VECTOR_VALIDATED" if worst < 1e-9 else
        "INIT_VECTOR_CONSISTENT_TO_1E_6" if worst < 1e-6 else
        "INIT_VECTOR_NOT_CONFIRMED"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, r in report["pipelines"].items():
        print(f"{name}: computed loss={r['computed']['init_loss']!r} acc={r['computed']['init_acc']!r} "
              f"recorded loss={r['recorded']['loss']!r} acc={r['recorded']['acc']!r} "
              f"abs_delta={r['abs_delta_loss']:.3e} tokens={r['computed']['scored_tokens']}")
    print("worst_abs_delta_loss", worst)
    print("verdict", report["verdict"])
    return 0 if report["verdict"] != "INIT_VECTOR_NOT_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
