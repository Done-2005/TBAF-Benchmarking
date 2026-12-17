"""Controlled Follow-Up GPU Experiments for Phase 6 Scientific Remediation.

Implements 24 locked runs across 3 tracks:
- E1 (6 runs): RTF_FACTORED_V2 (Chain-Rule Partition + Masked Active-Head Factorization)
- E2 (12 runs): 2.0-Epoch Matched Corpus Exposure across BYTE_260, BPE_2K, RTF_FLAT, NRTF_CLEANROOM (gsm8k_main)
- E3 (6 runs): Total-Parameter-Matched BPE_2K_CAP_7M (~7.11M vs RTF_FLAT 7.09M on gsm8k_main at 600 and 484 steps)
"""
from __future__ import annotations

import datetime
import gc
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

WS = Path(r"<workspace>")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"

sys.path.insert(0, str(P6 / "scripts"))
sys.path.insert(0, str(REM / "scripts"))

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
from run_phase6 import (  # noqa: E402
    CausalBlock,
    FactoredDS,
    GPTSmall,
    SeqDS,
    count_params,
    init_model,
    pad_collate,
    pad_factored,
    set_seed,
    sha256_file,
    tie_assertions,
)
from remediate_eval_and_subsets import (  # noqa: E402
    CATS,
    build_category_lut,
    build_rep_train_subset,
    evaluate_flat_categorized,
    summarize_categories,
)


class FactoredGPTSmallV2(nn.Module):
    """Chain-rule partition classifier + masked active-factor heads (zero <none> CE waste).

    For each position s_t belonging exclusively to partition k_t in {0=T, 1=R, 2=V_or_UNK, 3=EOS}:
        -log P(s_t) = -log P(k_t | h_t) - log P(s_t | k_t, h_t)
    where inactive/padding tokens in each sub-head are masked to -inf prior to softmax.
    """

    def __init__(
        self,
        type_vocab: int,
        role_vocab: int,
        value_vocab: int,
        t_valid_mask: torch.Tensor,
        r_valid_mask: torch.Tensor,
        v_valid_mask: torch.Tensor,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        ffn: int = 1024,
        ctx: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ctx = ctx
        self.type_emb = nn.Embedding(type_vocab, d_model)
        self.role_emb = nn.Embedding(role_vocab, d_model)
        self.value_emb = nn.Embedding(value_vocab, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, ffn, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.kind_head = nn.Linear(d_model, 4, bias=True)
        self.type_head = nn.Linear(d_model, type_vocab, bias=False)
        self.role_head = nn.Linear(d_model, role_vocab, bias=False)
        self.value_head = nn.Linear(d_model, value_vocab, bias=False)
        self.value_head.weight = self.value_emb.weight
        self.register_buffer("causal_mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1))
        self.register_buffer("t_valid_mask", t_valid_mask)
        self.register_buffer("r_valid_mask", r_valid_mask)
        self.register_buffer("v_valid_mask", v_valid_mask)

    def forward_hidden(self, type_ids: torch.Tensor, role_ids: torch.Tensor, value_ids: torch.Tensor) -> torch.Tensor:
        _, t = type_ids.shape
        pos = torch.arange(t, device=type_ids.device).unsqueeze(0)
        x = self.drop(self.type_emb(type_ids) + self.role_emb(role_ids) + self.value_emb(value_ids) + self.pos_emb(pos))
        mask = self.causal_mask[:t, :t]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x)

    def masked_subhead_logits(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lk = self.kind_head(h)
        lt = self.type_head(h).masked_fill(~self.t_valid_mask, -1e9)
        lr = self.role_head(h).masked_fill(~self.r_valid_mask, -1e9)
        lv = self.value_head(h).masked_fill(~self.v_valid_mask, -1e9)
        return lk, lt, lr, lv


def build_factored_v2_masks(arm_obj: RtfFactoredArm) -> dict[str, torch.Tensor]:
    def mk_active(vocab: dict[str, int], prefix: str | None, allow_unk_eos: bool = False) -> torch.Tensor:
        m = torch.zeros(len(vocab), dtype=torch.bool)
        for s, i in vocab.items():
            if prefix is not None and s.startswith(prefix):
                m[i] = True
            elif allow_unk_eos and s in ("<unk>", "<eos>") or (prefix is None and allow_unk_eos and s not in ("<pad>", "<none>", "<bos>")):
                if s not in ("<pad>", "<none>", "<bos>"):
                    m[i] = True
        return m

    t_valid = mk_active(arm_obj.type_vocab, "T:", allow_unk_eos=False)
    r_valid = mk_active(arm_obj.role_vocab, "R:", allow_unk_eos=False)
    # Partition 2 holds value atoms + <unk> only (<eos> is handled deterministically by k=3 in kind_head)
    v_valid = torch.zeros(len(arm_obj.value_vocab), dtype=torch.bool)
    for s, i in arm_obj.value_vocab.items():
        if s not in ("<pad>", "<none>", "<bos>", "<eos>"):
            v_valid[i] = True
    t_sp = torch.zeros(len(arm_obj.type_vocab), dtype=torch.bool)
    for s in ("<eos>", "<bos>"):
        if s in arm_obj.type_vocab:
            t_sp[arm_obj.type_vocab[s]] = True
    v_unk = torch.zeros(len(arm_obj.value_vocab), dtype=torch.bool)
    if "<unk>" in arm_obj.value_vocab:
        v_unk[arm_obj.value_vocab["<unk>"]] = True
    return {
        "t_valid": t_valid,
        "r_valid": r_valid,
        "v_valid": v_valid,
        "t_sp": t_sp,
        "v_unk": v_unk,
    }


def chain_rule_batch_nll(
    model: FactoredGPTSmallV2,
    T: torch.Tensor,
    R: torch.Tensor,
    V: torch.Tensor,
    masks: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (valid_mask, per_pos_nll, hits_bool, category_idx) over non-PAD positions."""
    inpT, inpR, inpV = T[:, :-1], R[:, :-1], V[:, :-1]
    tgtT, tgtR, tgtV = T[:, 1:], R[:, 1:], V[:, 1:]
    h = model.forward_hidden(inpT, inpR, inpV)
    lk, lt, lr, lv = model.masked_subhead_logits(h)

    fT, fR, fV = tgtT.reshape(-1), tgtR.reshape(-1), tgtV.reshape(-1)
    nonpad = fV != PAD
    if nonpad.sum().item() == 0:
        z = torch.zeros((0,), device=T.device)
        return nonpad, z, z.bool(), z.long()

    f_lk = lk.reshape(-1, 4)[nonpad]
    f_lt = lt.reshape(-1, lt.size(-1))[nonpad]
    f_lr = lr.reshape(-1, lr.size(-1))[nonpad]
    f_lv = lv.reshape(-1, lv.size(-1))[nonpad]
    vT, vR, vV = fT[nonpad], fR[nonpad], fV[nonpad]

    is_eos = masks["t_sp"][vT]
    is_t = (~is_eos) & masks["t_valid"][vT]
    is_r = (~is_eos) & (~is_t) & masks["r_valid"][vR]
    is_v_or_unk = (~is_eos) & (~is_t) & (~is_r)
    is_unk = is_v_or_unk & masks["v_unk"][vV]
    is_val = is_v_or_unk & (~is_unk)

    # Partition index for kind_head: 0=T, 1=R, 2=V_or_UNK, 3=EOS
    kind_tgt = torch.full_like(vT, 2)
    kind_tgt[is_t] = 0
    kind_tgt[is_r] = 1
    kind_tgt[is_eos] = 3

    ce_kind = nn.functional.cross_entropy(f_lk, kind_tgt, reduction="none")
    pred_kind = f_lk.argmax(dim=-1)

    ce_sub = torch.zeros_like(ce_kind)
    hit_sub = torch.zeros_like(is_eos)
    if is_t.any():
        ce_sub[is_t] = nn.functional.cross_entropy(f_lt[is_t], vT[is_t], reduction="none")
        hit_sub[is_t] = f_lt[is_t].argmax(dim=-1) == vT[is_t]
    if is_r.any():
        ce_sub[is_r] = nn.functional.cross_entropy(f_lr[is_r], vR[is_r], reduction="none")
        hit_sub[is_r] = f_lr[is_r].argmax(dim=-1) == vR[is_r]
    # Note: both VALUE_KNOWN, UNK, and EOS live in value_head under disjoint partition (2 uses V/UNK, 3 knows EOS cleanly;
    # for partition 3, sub_loss is log P(EOS | k=3) = 0 cleanly if masked to EOS, or keep EOS in value_head with V mask)
    if is_v_or_unk.any():
        ce_sub[is_v_or_unk] = nn.functional.cross_entropy(f_lv[is_v_or_unk], vV[is_v_or_unk], reduction="none")
        hit_sub[is_v_or_unk] = f_lv[is_v_or_unk].argmax(dim=-1) == vV[is_v_or_unk]
    if is_eos.any():
        # Partition k=3 uniquely determines <eos>, so subhead probability P(<eos> | k=3) = 1 (0 nats extra)
        hit_sub[is_eos] = True

    total_pos_nll = ce_kind + ce_sub
    hits = (pred_kind == kind_tgt) & hit_sub

    # Audit category indices matching CATS = [STRUCTURAL_T, STRUCTURAL_R, VALUE_KNOWN, UNK_TOKEN, SPECIAL_EOS]
    cat_idx = torch.full_like(vT, 2)
    cat_idx[is_t] = 0
    cat_idx[is_r] = 1
    cat_idx[is_unk] = 3
    cat_idx[is_eos] = 4

    return nonpad, total_pos_nll, hits, cat_idx


@torch.no_grad()
def eval_factored_v2(model: FactoredGPTSmallV2, loader: DataLoader, masks: dict[str, torch.Tensor], device: torch.device) -> dict:
    model.eval()
    cat_tot = [0] * len(CATS)
    cat_hit = [0] * len(CATS)
    cat_nll = [0.0] * len(CATS)
    for T, R, V in loader:
        T, R, V = T.to(device), R.to(device), V.to(device)
        nonpad, pos_nll, hits, cat_idx = chain_rule_batch_nll(model, T, R, V, masks)
        if pos_nll.numel() == 0:
            continue
        for ci in range(len(CATS)):
            cm = cat_idx == ci
            cnt = int(cm.sum().item())
            if cnt > 0:
                cat_tot[ci] += cnt
                cat_hit[ci] += int(hits[cm].sum().item())
                cat_nll[ci] += float(pos_nll[cm].sum().item())
    return summarize_categories(cat_tot, cat_hit, cat_nll)


def execute_run(
    run_id: str,
    track: str,
    arm_id: str,
    dataset_name: str,
    seed: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    model_cfg: dict,
    arm_obj,
    orig_cache: dict,
    rep_train_sub: dict,
) -> dict:
    run_dir = REM / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "result.json"
    if res_path.exists():
        try:
            old = json.loads(res_path.read_text(encoding="utf-8"))
            if old.get("status") == "COMPLETED":
                return old
        except Exception:
            pass

    det_err = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_v2 = arm_id == "RTF_FACTORED_V2"

    g = torch.Generator().manual_seed(seed)
    if is_v2:
        tr_dl = DataLoader(FactoredDS(orig_cache["train"]["seqs"]), batch_size=batch_size, shuffle=True, generator=g, collate_fn=pad_factored)
        tr_sub_dl = DataLoader(FactoredDS(rep_train_sub["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_factored)
        val_dl = DataLoader(FactoredDS(orig_cache["validation"]["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_factored)
        test_dl = DataLoader(FactoredDS(orig_cache["test"]["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_factored)
        vs = orig_cache["vocab_sizes"]
        raw_masks = build_factored_v2_masks(arm_obj)
        model = FactoredGPTSmallV2(
            vs["type"], vs["role"], vs["value"],
            raw_masks["t_valid"], raw_masks["r_valid"], raw_masks["v_valid"],
            d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"], n_heads=model_cfg["n_heads"],
            ffn=model_cfg["ffn"], ctx=model_cfg["ctx"], dropout=model_cfg["dropout"],
        ).to(device)
        gpu_masks = {k: v.to(device) for k, v in raw_masks.items()}
    else:
        tr_dl = DataLoader(SeqDS(orig_cache["train"]["seqs"]), batch_size=batch_size, shuffle=True, generator=g, collate_fn=pad_collate)
        tr_sub_dl = DataLoader(SeqDS(rep_train_sub["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_collate)
        val_dl = DataLoader(SeqDS(orig_cache["validation"]["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_collate)
        test_dl = DataLoader(SeqDS(orig_cache["test"]["seqs"]), batch_size=max(8, batch_size), shuffle=False, collate_fn=pad_collate)
        model = GPTSmall(
            orig_cache["vocab_size"],
            d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"], n_heads=model_cfg["n_heads"],
            ffn=model_cfg["ffn"], ctx=model_cfg["ctx"], dropout=model_cfg["dropout"],
        ).to(device)
        lut = build_category_lut("BPE_2K" if arm_id == "BPE_2K_CAP_7M" else arm_id, arm_obj)

    init_model(model, model_cfg["n_layers"])
    pre_tie = tie_assertions(model)
    p = count_params(model)
    extra_heads = sum(par.numel() for n, par in model.named_parameters() if n.startswith("kind_head"))
    if extra_heads:
        p["untied_extra_head_params"] += extra_heads
        p["backbone_transformer_params"] -= extra_heads
    pos_p = model_cfg["ctx"] * model_cfg["d_model"]
    shared_core = p["backbone_transformer_params"] + pos_p
    p["pos_emb_params"] = pos_p
    p["shared_core_incl_pos_emb"] = shared_core
    p["vocab_emb_and_untied_head_params"] = p["total_params"] - shared_core
    p["total_trainable_params"] = p["total_params"]

    step0_eval = eval_factored_v2(model, val_dl, gpu_masks, device) if is_v2 else evaluate_flat_categorized(model, val_dl, lut, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8)

    def lr_for(st: int) -> float:
        warm = max(10, int(0.1 * max_steps))
        if st < warm:
            return 3e-4 * (st + 1) / warm
        prog = (st - warm) / max(1, max_steps - warm)
        return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * prog))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    step = 0
    micro = 0
    accum = 0.0
    tokens_seen = 0
    best_val = None
    best_step = 0
    best_state = None
    losses = []
    it = iter(tr_dl)
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()

    while step < max_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr_dl)
            batch = next(it)
        lr = lr_for(step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        if is_v2:
            T, R, V = [x.to(device) for x in batch]
            _, pos_nll, _, _ = chain_rule_batch_nll(model, T, R, V, gpu_masks)
            loss = pos_nll.mean() / grad_accum
            n_tok = int(pos_nll.numel())
        else:
            xb = batch.to(device)
            inp, tgt = xb[:, :-1], xb[:, 1:]
            logits = model(inp)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD) / grad_accum
            n_tok = int((tgt != PAD).sum().item())

        loss.backward()
        accum += float(loss.item()) * grad_accum
        micro += 1
        tokens_seen += n_tok

        if micro >= grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            micro = 0
            rec = {"step": step, "loss": accum / grad_accum, "lr": lr, "tokens_seen": tokens_seen}
            accum = 0.0
            if step % 100 == 0 or step == max_steps:
                vr = eval_factored_v2(model, val_dl, gpu_masks, device) if is_v2 else evaluate_flat_categorized(model, val_dl, lut, device)
                vl = vr["overall_avg_loss_nats"]
                rec["val_loss"] = vl
                rec["val_value_known_acc"] = vr["value_known_acc"]
                if best_val is None or vl < best_val:
                    best_val = vl
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()
            losses.append(rec)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None

    if best_state is not None:
        model.load_state_dict(best_state)
    post_tie = tie_assertions(model)

    tr_sub_ev = eval_factored_v2(model, tr_sub_dl, gpu_masks, device) if is_v2 else evaluate_flat_categorized(model, tr_sub_dl, lut, device)
    va_ev = eval_factored_v2(model, val_dl, gpu_masks, device) if is_v2 else evaluate_flat_categorized(model, val_dl, lut, device)
    te_ev = eval_factored_v2(model, test_dl, gpu_masks, device) if is_v2 else evaluate_flat_categorized(model, test_dl, lut, device)

    bpb_arm = arm_id in ("BYTE_260", "BPE_2K", "BPE_2K_CAP_7M")
    test_bpb = (te_ev["overall_nll_bits"] / orig_cache["test"]["utf8_bytes"]) if bpb_arm else None

    ckpt_path = run_dir / "checkpoint_best.pt"
    torch.save({"model_state": {k: v.cpu() for k, v in model.state_dict().items()}, "model_cfg": model_cfg, "arm": arm_id, "dataset": dataset_name, "seed": seed, "best_step": best_step, "params": p}, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    result = {
        "run_id": run_id,
        "track": track,
        "arm": arm_id,
        "canonical_status": "NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0" if arm_id == "NRTF_CLEANROOM" else (
            "REMEDIATION_EXPERIMENTAL_V2" if arm_id in ("RTF_FACTORED_V2", "BPE_2K_CAP_7M") else orig_cache["canonical_status"]
        ),
        "dataset": dataset_name,
        "seed": seed,
        "status": "COMPLETED",
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "deterministic_algorithms_error": det_err,
        "model_cfg": model_cfg,
        "params": p,
        "vocab_size": orig_cache["vocab_size"],
        "vocab_sizes": orig_cache["vocab_sizes"],
        "step0_val_loss_nats": step0_eval["overall_avg_loss_nats"],
        "train": {
            "max_steps": max_steps,
            "best_step": best_step,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "train_seconds": train_s,
            "tokens_seen": tokens_seen,
            "train_corpus_raw_tokens": orig_cache["train"]["raw_tokens"],
            "train_corpus_epochs": tokens_seen / orig_cache["train"]["raw_tokens"],
        },
        "peak_alloc_bytes": peak_alloc,
        "pre_tie": pre_tie,
        "post_tie": post_tie,
        "test_bpb": test_bpb,
        "test_bpb_status": "MEASURED" if test_bpb is not None else "NOT COMPARABLE",
        "overfit_gap_rep_nats": te_ev["overall_avg_loss_nats"] - tr_sub_ev["overall_avg_loss_nats"],
        "rep_train_subset": tr_sub_ev,
        "validation": va_ev,
        "test": te_ev,
        "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "bytes": ckpt_path.stat().st_size},
    }
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "losses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in losses), encoding="utf-8")
    del model, opt, tr_dl, tr_sub_dl, val_dl, test_dl, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    plan = json.loads((REM / "configs/remediation_plan_locked.json").read_text(encoding="utf-8"))
    # Lock SHA-256
    lock_sha = sha256_file(REM / "configs/remediation_plan_locked.json")
    (REM / "configs/remediation_plan_locked.sha256").write_text(f"{lock_sha}  remediation_plan_locked.json\n", encoding="utf-8")

    # Prepare arm objects, caches, and representative subsets once
    cache_objs = {}
    rep_subs = {}
    for ds_name in ["gsm8k_main", "cpython_stdlib"]:
        ds_key = "gsm8k" if ds_name == "gsm8k_main" else "cpython_stdlib"
        tr_docs = load_docs(P6 / "datasets_prepared" / ds_key, "train")
        for arm_id, cache_key, cls in [
            ("BYTE_260", "BYTE_260", Byte260Arm),
            ("BPE_2K", "BPE_2K", Bpe2kArm),
            ("BPE_2K_CAP_7M", "BPE_2K", Bpe2kArm),
            ("RTF_FLAT", "RTF_FLAT", RtfFlatArm),
            ("RTF_FACTORED_V2", "RTF_FACTORED", RtfFactoredArm),
            ("NRTF_CLEANROOM", "NRTF_CLEANROOM", NrtfCleanroomArm),
        ]:
            if ds_name == "cpython_stdlib" and arm_id != "RTF_FACTORED_V2":
                continue
            a = cls()
            a.fit(tr_docs)
            with (P6 / "cache" / f"{ds_name}__{cache_key}" / "encoded_splits.pkl").open("rb") as f:
                c = pickle.load(f)
            rep_sub, _ = build_rep_train_subset(ds_name, a, 256, 250)
            cache_objs[(ds_name, arm_id)] = (a, c)
            rep_subs[(ds_name, arm_id)] = rep_sub

    base_cfg = {"d_model": 256, "n_layers": 4, "n_heads": 4, "ffn": 1024, "ctx": 256, "dropout": 0.1}
    jobs = []

    # E1: RTF_FACTORED_V2
    for d in plan["tracks"]["E1_RTF_FACTORED_V2_CHAIN_RULE"]["datasets"]:
        for s in plan["tracks"]["E1_RTF_FACTORED_V2_CHAIN_RULE"]["seeds"]:
            jobs.append((f"R_E1_{d['id']}__RTF_FACTORED_V2__s{s}", "E1", "RTF_FACTORED_V2", d["id"], s, d["max_steps"], d["batch_size"], d["grad_accum"], base_cfg))

    # E2: 2.0-epoch matched exposure (gsm8k_main)
    t2 = plan["tracks"]["E2_MATCHED_CORPUS_EXPOSURE_2EPOCHS"]
    for a in t2["arms"]:
        for s in t2["seeds"]:
            jobs.append((f"R_E2_{t2['dataset']}__{a['arm_id']}__ep2__s{s}", "E2", a["arm_id"], t2["dataset"], s, a["max_steps"], t2["batch_size"], t2["grad_accum"], base_cfg))

    # E3: Total-parameter-matched BPE_2K_CAP_7M (~7.11M vs RTF_FLAT 7.09M on gsm8k_main)
    t3 = plan["tracks"]["E3_PARAM_MATCHED_SUBWORD_REF"]
    for st in t3["step_budgets"]:
        for s in t3["seeds"]:
            jobs.append((f"R_E3_{t3['dataset']}__{t3['arm_id']}__steps{st}__s{s}", "E3", t3["arm_id"], t3["dataset"], s, st, t3["batch_size"], t3["grad_accum"], t3["model_cfg"]))

    results_log = REM / "results/remediation_gpu_runs.jsonl"
    all_res = []
    for i, (rid, trk, arm_id, ds_name, seed, msteps, bs, ga, cfg) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {rid} ({msteps} steps)", flush=True)
        a_obj, c_obj = cache_objs[(ds_name, arm_id)]
        r = execute_run(rid, trk, arm_id, ds_name, seed, msteps, bs, ga, cfg, a_obj, c_obj, rep_subs[(ds_name, arm_id)])
        all_res.append(r)
        summary = {
            "run_id": r["run_id"], "track": r["track"], "arm": r["arm"], "dataset": r["dataset"], "seed": r["seed"],
            "steps": msteps, "epochs": round(r["train"]["train_corpus_epochs"], 3),
            "total_params": r["params"].get("total_trainable_params", r["params"].get("total_params")),
            "test_bpt": round(r["test"]["overall_bpt"], 4),
            "test_bpb": round(r["test_bpb"], 4) if r["test_bpb"] else None,
            "value_known_acc": round(r["test"]["value_known_acc"], 4),
            "overall_acc": round(r["test"]["overall_top1_acc"], 4),
            "rep_gap": round(r["overfit_gap_rep_nats"], 4),
            "train_s": round(r["train"]["train_seconds"], 1),
        }
        with results_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"  DONE {summary}", flush=True)

    (REM / "results/remediation_gpu_runs_full.json").write_text(
        json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "runs": all_res}, indent=2),
        encoding="utf-8",
    )
    print("ALL_24_REMEDIATION_GPU_RUNS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
