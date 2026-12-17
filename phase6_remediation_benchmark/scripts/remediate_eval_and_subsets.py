"""Remediate Phase 6 Evaluation & Dataset Subset Artifacts (Critical Issues 1, 3A-C, 4, 6).

Read-only with respect to TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/.
1. Constructs a deterministic, SHA-256-shuffled representative 250-doc train evaluation
   subset per dataset (resolving Issue 4 alphabetical CPython slice bias).
2. Evaluates all 50 preserved Phase 6 checkpoints with strict token-category decomposition:
   - overall_acc (all non-pad tokens)
   - structural_acc (T:* and R:* tags)
   - content_incl_unk_acc (VALUE_KNOWN + UNK)
   - value_known_acc (true non-structural, non-UNK, non-special content tokens)
   - per-category counts, shares, NLL (nats/tok), and macro-averaged category accuracy.
3. Records complete parameter decomposition (shared transformer, pos_emb, token emb,
   untied heads, total trainable) and corpus epoch exposure for all 50 original runs.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

WS = Path(r"<workspace>")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"

sys.path.insert(0, str(P6 / "scripts"))
from benchmark_tokenizers import (  # noqa: E402
    BOS,
    EOS,
    PAD,
    UNK,
    Bpe2kArm,
    Byte260Arm,
    NrtfCleanroomArm,
    RtfFactoredArm,
    RtfFlatArm,
    load_docs,
)
from run_phase6 import FactoredDS, FactoredGPTSmall, GPTSmall, SeqDS, chunk_ids, pad_collate, pad_factored  # noqa: E402

SAMPLE_SEED_TAG = "phase6_remed_train_subset_v1_20261217"

CATS = ["STRUCTURAL_T", "STRUCTURAL_R", "VALUE_KNOWN", "UNK_TOKEN", "SPECIAL_EOS"]


def build_rep_train_subset(dataset_name: str, arm_obj, ctx: int, k_docs: int = 250) -> tuple[dict, list[dict]]:
    ds_key = "gsm8k" if dataset_name == "gsm8k_main" else "cpython_stdlib"
    raw_lines = [
        json.loads(l)
        for l in (P6 / "datasets_prepared" / ds_key / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Deterministic SHA-256 hash sort over document identity + content hash to break alphabetical ordering
    keyed = []
    for idx, row in enumerate(raw_lines):
        doc_id = str(row.get("id", row.get("task_id", idx)))
        h = hashlib.sha256(f"{SAMPLE_SEED_TAG}::{dataset_name}::{idx}::{doc_id}".encode("utf-8")).hexdigest()
        keyed.append((h, idx, doc_id, row))
    keyed.sort(key=lambda x: x[0])
    chosen = keyed[: min(k_docs, len(keyed))]

    meta_rows = [
        {
            "orig_index": idx,
            "doc_id": doc_id,
            "path": row.get("path"),
            "utf8_bytes": len(row["text"].encode("utf-8")),
            "selection_hash": h,
        }
        for h, idx, doc_id, row in chosen
    ]
    seqs = []
    raw_tok = 0
    for _, _, _, row in chosen:
        enc = arm_obj.encode(row["text"])
        raw_tok += len(enc)
        seqs.extend(chunk_ids(enc, ctx))

    return {
        "n_docs": len(chosen),
        "utf8_bytes": sum(m["utf8_bytes"] for m in meta_rows),
        "raw_tokens": raw_tok,
        "seqs": seqs,
        "n_chunks": len(seqs),
    }, meta_rows


def build_category_lut(arm_id: str, arm_obj) -> dict[int, str]:
    """Map every token ID (flat) or value/type/role classification deterministically."""
    if arm_id in ("BYTE_260", "BPE_2K", "NRTF_CLEANROOM"):
        lut = {PAD: "PAD", UNK: "UNK_TOKEN", BOS: "SPECIAL_EOS", EOS: "SPECIAL_EOS"}
        for tid in range(4, arm_obj.vocab_size):
            lut[tid] = "VALUE_KNOWN"
        return lut
    if arm_id == "RTF_FLAT":
        lut = {}
        for tid, sym in arm_obj.id_to_atom.items():
            if tid == PAD or sym == "<pad>":
                lut[tid] = "PAD"
            elif tid == UNK or sym == "<unk>":
                lut[tid] = "UNK_TOKEN"
            elif tid in (BOS, EOS) or sym in ("<bos>", "<eos>"):
                lut[tid] = "SPECIAL_EOS"
            elif sym.startswith("T:"):
                lut[tid] = "STRUCTURAL_T"
            elif sym.startswith("R:"):
                lut[tid] = "STRUCTURAL_R"
            else:
                lut[tid] = "VALUE_KNOWN"
        return lut
    raise ValueError(arm_id)


@torch.no_grad()
def evaluate_flat_categorized(model: nn.Module, loader: DataLoader, lut: dict[int, str], device: torch.device) -> dict:
    model.eval()
    max_id = max(lut.keys()) + 1
    cat_to_idx = {c: i for i, c in enumerate(CATS)}
    lut_tensor = torch.full((max_id,), -1, dtype=torch.long, device=device)
    for tid, cat in lut.items():
        if cat in cat_to_idx:
            lut_tensor[tid] = cat_to_idx[cat]

    cat_tot = [0] * len(CATS)
    cat_hit = [0] * len(CATS)
    cat_nll = [0.0] * len(CATS)

    for xb in loader:
        xb = xb.to(device)
        inp, tgt = xb[:, :-1], xb[:, 1:]
        logits = model(inp)
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_tgt = tgt.reshape(-1)
        mask = flat_tgt != PAD
        if mask.sum().item() == 0:
            continue
        v_logits = flat_logits[mask]
        v_tgt = flat_tgt[mask]
        losses = nn.functional.cross_entropy(v_logits, v_tgt, reduction="none")
        preds = v_logits.argmax(dim=-1)
        hits = preds == v_tgt
        tgt_cats = lut_tensor[v_tgt]
        for ci in range(len(CATS)):
            cm = tgt_cats == ci
            cnt = int(cm.sum().item())
            if cnt > 0:
                cat_tot[ci] += cnt
                cat_hit[ci] += int(hits[cm].sum().item())
                cat_nll[ci] += float(losses[cm].sum().item())

    return summarize_categories(cat_tot, cat_hit, cat_nll)


@torch.no_grad()
def evaluate_factored_categorized(
    model: nn.Module,
    loader: DataLoader,
    arm_obj: RtfFactoredArm,
    device: torch.device,
) -> dict:
    model.eval()
    inv_t = {v: k for k, v in arm_obj.type_vocab.items()}
    inv_r = {v: k for k, v in arm_obj.role_vocab.items()}
    inv_v = {v: k for k, v in arm_obj.value_vocab.items()}

    def mk_flags(vocab: dict[str, int], prefix: str | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(vocab)
        is_special = torch.zeros(n, dtype=torch.bool, device=device)
        is_unk = torch.zeros(n, dtype=torch.bool, device=device)
        is_active = torch.zeros(n, dtype=torch.bool, device=device)
        for s, i in vocab.items():
            if s in ("<eos>", "<bos>"):
                is_special[i] = True
            elif s == "<unk>":
                is_unk[i] = True
            elif s not in ("<pad>", "<none>"):
                if prefix is None or s.startswith(prefix):
                    is_active[i] = True
        return is_special, is_unk, is_active

    t_sp, t_unk, t_act = mk_flags(arm_obj.type_vocab, "T:")
    r_sp, r_unk, r_act = mk_flags(arm_obj.role_vocab, "R:")
    v_sp, v_unk, v_act = mk_flags(arm_obj.value_vocab, None)
    # Remove any accidental overlap on <none>
    cat_tot = [0] * len(CATS)
    cat_hit = [0] * len(CATS)
    cat_nll = [0.0] * len(CATS)

    for T, R, V in loader:
        T, R, V = T.to(device), R.to(device), V.to(device)
        inpT, inpR, inpV = T[:, :-1], R[:, :-1], V[:, :-1]
        tgtT, tgtR, tgtV = T[:, 1:], R[:, 1:], V[:, 1:]
        lt, lr, lv = model(inpT, inpR, inpV)

        fT = tgtT.reshape(-1)
        fR = tgtR.reshape(-1)
        fV = tgtV.reshape(-1)
        mask = fV != PAD
        if mask.sum().item() == 0:
            continue

        flt = lt.reshape(-1, lt.size(-1))[mask]
        flr = lr.reshape(-1, lr.size(-1))[mask]
        flv = lv.reshape(-1, lv.size(-1))[mask]
        vT, vR, vV = fT[mask], fR[mask], fV[mask]

        loss_t = nn.functional.cross_entropy(flt, vT, reduction="none")
        loss_r = nn.functional.cross_entropy(flr, vR, reduction="none")
        loss_v = nn.functional.cross_entropy(flv, vV, reduction="none")
        tot_loss_vec = loss_t + loss_r + loss_v

        hit = (flt.argmax(dim=-1) == vT) & (flr.argmax(dim=-1) == vR) & (flv.argmax(dim=-1) == vV)

        m_eos = t_sp[vT] & r_sp[vR] & v_sp[vV]
        m_t = (~m_eos) & t_act[vT]
        m_r = (~m_eos) & (~m_t) & r_act[vR]
        m_val = (~m_eos) & (~m_t) & (~m_r) & v_act[vV]
        m_unk = (~m_eos) & (~m_t) & (~m_r) & (~m_val)

        masks = [m_t, m_r, m_val, m_unk, m_eos]
        for ci, cm in enumerate(masks):
            cnt = int(cm.sum().item())
            if cnt > 0:
                cat_tot[ci] += cnt
                cat_hit[ci] += int(hit[cm].sum().item())
                cat_nll[ci] += float(tot_loss_vec[cm].sum().item())

    return summarize_categories(cat_tot, cat_hit, cat_nll)


def summarize_categories(cat_tot: list[int], cat_hit: list[int], cat_nll: list[float]) -> dict:
    total_tok = sum(cat_tot)
    total_hit = sum(cat_hit)
    total_nll = sum(cat_nll)

    per_cat = {}
    for ci, name in enumerate(CATS):
        cnt = cat_tot[ci]
        per_cat[name] = {
            "count": cnt,
            "share": (cnt / total_tok) if total_tok else 0.0,
            "acc": (cat_hit[ci] / cnt) if cnt else None,
            "nll_nats_per_tok": (cat_nll[ci] / cnt) if cnt else None,
        }

    struct_cnt = cat_tot[0] + cat_tot[1]
    struct_hit = cat_hit[0] + cat_hit[1]
    struct_nll = cat_nll[0] + cat_nll[1]

    val_cnt = cat_tot[2]
    val_hit = cat_hit[2]
    val_nll = cat_nll[2]

    content_unk_cnt = cat_tot[2] + cat_tot[3]
    content_unk_hit = cat_hit[2] + cat_hit[3]
    content_unk_nll = cat_nll[2] + cat_nll[3]

    present_accs = [per_cat[c]["acc"] for c in CATS if per_cat[c]["acc"] is not None]
    content_present_accs = [per_cat[c]["acc"] for c in ("VALUE_KNOWN", "UNK_TOKEN") if per_cat[c]["acc"] is not None]

    return {
        "scored_tokens": total_tok,
        "overall_nll_nats": total_nll,
        "overall_nll_bits": total_nll / math.log(2),
        "overall_avg_loss_nats": (total_nll / total_tok) if total_tok else None,
        "overall_bpt": (total_nll / math.log(2) / total_tok) if total_tok else None,
        "overall_top1_acc": (total_hit / total_tok) if total_tok else None,
        "structural_top1_acc": (struct_hit / struct_cnt) if struct_cnt else None,
        "structural_avg_loss_nats": (struct_nll / struct_cnt) if struct_cnt else None,
        "structural_share": (struct_cnt / total_tok) if total_tok else 0.0,
        "content_incl_unk_acc": (content_unk_hit / content_unk_cnt) if content_unk_cnt else None,
        "content_incl_unk_avg_loss_nats": (content_unk_nll / content_unk_cnt) if content_unk_cnt else None,
        "value_known_acc": (val_hit / val_cnt) if val_cnt else None,
        "value_known_avg_loss_nats": (val_nll / val_cnt) if val_cnt else None,
        "value_known_share": (val_cnt / total_tok) if total_tok else 0.0,
        "macro_content_acc": (sum(content_present_accs) / len(content_present_accs)) if content_present_accs else None,
        "macro_all_category_acc": (sum(present_accs) / len(present_accs)) if present_accs else None,
        "per_category": per_cat,
    }


def main() -> None:
    (REM / "results").mkdir(parents=True, exist_ok=True)
    (REM / "manifests").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matrix = json.loads((P6 / "configs/phase6_run_matrix.json").read_text(encoding="utf-8"))

    # Build tokenizers & caches once per (dataset, arm)
    arms_cache = {}
    rep_subsets = {}
    rep_manifests = {}
    for ds_name in ["gsm8k_main", "cpython_stdlib"]:
        ds_key = "gsm8k" if ds_name == "gsm8k_main" else "cpython_stdlib"
        tr_docs = load_docs(P6 / "datasets_prepared" / ds_key, "train")
        for arm_id, cls in [
            ("BYTE_260", Byte260Arm),
            ("BPE_2K", Bpe2kArm),
            ("RTF_FLAT", RtfFlatArm),
            ("RTF_FACTORED", RtfFactoredArm),
            ("NRTF_CLEANROOM", NrtfCleanroomArm),
        ]:
            a = cls()
            a.fit(tr_docs)
            with (P6 / "cache" / f"{ds_name}__{arm_id}" / "encoded_splits.pkl").open("rb") as f:
                orig_cache = pickle.load(f)
            rep_sub, rep_meta = build_rep_train_subset(ds_name, a, 256, 250)
            rep_manifests[ds_name] = rep_meta
            rep_subsets[(ds_name, arm_id)] = rep_sub
            arms_cache[(ds_name, arm_id)] = (a, orig_cache)

    (REM / "manifests/representative_train_subset_ids.json").write_text(
        json.dumps(
            {
                "generated": datetime.datetime.now().isoformat(timespec="seconds"),
                "sampling_seed_tag": SAMPLE_SEED_TAG,
                "k_docs": 250,
                "datasets": rep_manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    remed_runs = []
    for item in matrix["runs"]:
        rid = item["run_id"]
        ds_name = item["dataset"]
        arm_id = item["arm"]
        rdir = P6 / "runs" / rid
        rj = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        ckpt = torch.load(rdir / "checkpoint_best.pt", map_location="cpu", weights_only=True)
        a_obj, orig_cache = arms_cache[(ds_name, arm_id)]
        rep_sub = rep_subsets[(ds_name, arm_id)]

        cfg = rj["model_cfg"]
        bs = max(8, rj["train"]["batch_size"])  # eval batch size safe for no_grad inference

        if arm_id == "RTF_FACTORED":
            vs = orig_cache["vocab_sizes"]
            model = FactoredGPTSmall(
                vs["type"], vs["role"], vs["value"],
                d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                ffn=cfg["ffn"], ctx=cfg["ctx"], dropout=cfg["dropout"],
            )
            model.load_state_dict(ckpt["model_state"])
            model.to(device)
            dl_tr = DataLoader(FactoredDS(rep_sub["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_factored)
            dl_va = DataLoader(FactoredDS(orig_cache["validation"]["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_factored)
            dl_te = DataLoader(FactoredDS(orig_cache["test"]["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_factored)
            tr_ev = evaluate_factored_categorized(model, dl_tr, a_obj, device)
            va_ev = evaluate_factored_categorized(model, dl_va, a_obj, device)
            te_ev = evaluate_factored_categorized(model, dl_te, a_obj, device)
        else:
            model = GPTSmall(
                orig_cache["vocab_size"],
                d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                ffn=cfg["ffn"], ctx=cfg["ctx"], dropout=cfg["dropout"],
            )
            model.load_state_dict(ckpt["model_state"])
            model.to(device)
            lut = build_category_lut(arm_id, a_obj)
            dl_tr = DataLoader(SeqDS(rep_sub["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_collate)
            dl_va = DataLoader(SeqDS(orig_cache["validation"]["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_collate)
            dl_te = DataLoader(SeqDS(orig_cache["test"]["seqs"]), batch_size=bs, shuffle=False, collate_fn=pad_collate)
            tr_ev = evaluate_flat_categorized(model, dl_tr, lut, device)
            va_ev = evaluate_flat_categorized(model, dl_va, lut, device)
            te_ev = evaluate_flat_categorized(model, dl_te, lut, device)

        # Verify parity with original test_nll
        nll_diff = abs(te_ev["overall_avg_loss_nats"] - rj["eval"]["test"]["avg_loss_nats_per_token"])

        tr_raw_tok = orig_cache["train"]["raw_tokens"]
        epochs = rj["train"]["tokens_seen"] / tr_raw_tok
        p = rj["params"]
        shared_incl_pos = p["backbone_transformer_params"] + 65536

        bpb_val = (te_ev["overall_nll_bits"] / orig_cache["test"]["utf8_bytes"]) if arm_id in ("BYTE_260", "BPE_2K") else None
        rec = {
            "run_id": rid,
            "dataset": ds_name,
            "arm": arm_id,
            "canonical_status": rj["canonical_status"],
            "seed": rj["seed"],
            "checkpoint_bytes": rj["checkpoint"]["bytes"],
            "peak_alloc_bytes": rj["memory"]["peak_alloc_bytes"],
            "train_seconds": rj["train"]["train_seconds"],
            "tokens_seen": rj["train"]["tokens_seen"],
            "train_corpus_raw_tokens": tr_raw_tok,
            "train_corpus_epochs": epochs,
            "params": {
                "backbone_transformer_params": p["backbone_transformer_params"],
                "pos_emb_params": 65536,
                "shared_core_incl_pos_emb": shared_incl_pos,
                "vocab_emb_and_untied_head_params": p["total_params"] - shared_incl_pos,
                "untied_extra_head_params": p["untied_extra_head_params"],
                "total_trainable_params": p["total_params"],
            },
            "original_test_overall_acc": rj["eval"]["test"]["top1_acc"],
            "original_overfit_gap_alpha_slice": rj["eval"]["overfit_gap_test_minus_train_nats"],
            "remediated_overfit_gap_rep_nats": te_ev["overall_avg_loss_nats"] - tr_ev["overall_avg_loss_nats"],
            "test_nll_repro_diff": nll_diff,
            "test_bpb": bpb_val,
            "test_bpb_status": "MEASURED" if bpb_val is not None else "NOT COMPARABLE",
            "rep_train_subset": tr_ev,
            "validation": va_ev,
            "test": te_ev,
        }
        remed_runs.append(rec)
        print(
            f"[RE-EVAL] {rid} | nll_diff={nll_diff:.2e} | overall_acc={te_ev['overall_top1_acc']:.4f} | "
            f"value_known_acc={te_ev['value_known_acc']:.4f} | struct_acc={te_ev['structural_top1_acc']} | "
            f"rep_gap={rec['remediated_overfit_gap_rep_nats']:+.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    (REM / "results/remediated_50run_eval.json").write_text(
        json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "runs": remed_runs}, indent=2),
        encoding="utf-8",
    )

    csv_fields = [
        "run_id", "dataset", "arm", "seed", "total_trainable_params", "shared_core_incl_pos_emb",
        "vocab_emb_and_untied_head_params", "tokens_seen", "train_corpus_epochs",
        "test_overall_loss_nats", "test_bpt", "test_bpb", "test_bpb_status",
        "original_overfit_gap_alpha_slice", "remediated_overfit_gap_rep_nats",
        "test_overall_acc", "test_structural_acc", "test_structural_share",
        "test_content_incl_unk_acc", "test_value_known_acc", "test_value_known_nll",
        "test_macro_content_acc", "test_macro_all_cat_acc",
    ]
    with (REM / "results/remediated_50run_eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in remed_runs:
            t = r["test"]
            w.writerow({
                "run_id": r["run_id"],
                "dataset": r["dataset"],
                "arm": r["arm"],
                "seed": r["seed"],
                "total_trainable_params": r["params"]["total_trainable_params"],
                "shared_core_incl_pos_emb": r["params"]["shared_core_incl_pos_emb"],
                "vocab_emb_and_untied_head_params": r["params"]["vocab_emb_and_untied_head_params"],
                "tokens_seen": r["tokens_seen"],
                "train_corpus_epochs": round(r["train_corpus_epochs"], 4),
                "test_overall_loss_nats": t["overall_avg_loss_nats"],
                "test_bpt": t["overall_bpt"],
                "test_bpb": r["test_bpb"],
                "test_bpb_status": r["test_bpb_status"],
                "original_overfit_gap_alpha_slice": r["original_overfit_gap_alpha_slice"],
                "remediated_overfit_gap_rep_nats": r["remediated_overfit_gap_rep_nats"],
                "test_overall_acc": t["overall_top1_acc"],
                "test_structural_acc": t["structural_top1_acc"],
                "test_structural_share": t["structural_share"],
                "test_content_incl_unk_acc": t["content_incl_unk_acc"],
                "test_value_known_acc": t["value_known_acc"],
                "test_value_known_nll": t["value_known_avg_loss_nats"],
                "test_macro_content_acc": t["macro_content_acc"],
                "test_macro_all_cat_acc": t["macro_all_category_acc"],
            })
    print("REMEDIATED_50RUN_EVAL_OK")


if __name__ == "__main__":
    main()
