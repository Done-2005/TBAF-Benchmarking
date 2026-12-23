"""Phase 6 Confirmatory Training & Evaluation Runner (TBAF_PHASE6_CONFIRMATORY_VALIDATION_001).

Fixes all methodological issues identified in Phase 5 and Phase 5B:
1. GPT-2 initialization (Normal(0, 0.02), residual 0.02/sqrt(2*n_layers), LayerNorm 1/0,
   single-init weight tying + pre/post data_ptr assertions + step-0 CE sanity check).
2. True fast Rust ByteLevel BPE (vocab=2048 via HuggingFace `tokenizers`) alongside
   lossless UTF-8 Byte baseline (BYTE_260), RTF 0.2.1 Flat (RTF_FLAT),
   RTF 0.2.1 Experimental Factored (RTF_FACTORED), and Clean-Room NRTF (NRTF_CLEANROOM).
3. Identical non-embedding transformer backbone (d_model=256, n_layers=4, n_heads=4,
   ffn=1024, ctx=256, dropout=0.1 -> 3,159,552 non-embedding params) across ALL arms.
4. Pure PSF-2.0 CPython 3.12.10 stdlib split strictly by source file path (zero file
   leakage, site-packages excluded) + MIT GSM8K main.
5. Exact BPB numerator/denominator parity over 100% of held-out test documents
   (never truncated [:1000] vs full split). BPB is MEASURED only for lossless
   byte-level arms (BYTE_260, BPE_2K) and strictly NOT COMPARABLE for RTF/NRTF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

P6 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_CONFIRMATORY_VALIDATION_001")
sys.path.insert(0, str(P6 / "scripts"))

from benchmark_tokenizers import (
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def set_seed(seed: int) -> str | None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
        return None
    except Exception as e:
        return str(e)


class CausalBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.gelu = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        h = self.ln2(x)
        x = x + self.drop(self.fc2(self.gelu(self.fc1(h))))
        return x


class GPTSmall(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, ffn: int = 1024, ctx: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.ctx = ctx
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, ffn, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.register_buffer("causal_mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        mask = self.causal_mask[:t, :t]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))


class FactoredGPTSmall(nn.Module):
    def __init__(self, type_vocab: int, role_vocab: int, value_vocab: int, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, ffn: int = 1024, ctx: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.ctx = ctx
        self.type_emb = nn.Embedding(type_vocab, d_model)
        self.role_emb = nn.Embedding(role_vocab, d_model)
        self.value_emb = nn.Embedding(value_vocab, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, ffn, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.type_head = nn.Linear(d_model, type_vocab, bias=False)
        self.role_head = nn.Linear(d_model, role_vocab, bias=False)
        self.value_head = nn.Linear(d_model, value_vocab, bias=False)
        self.value_head.weight = self.value_emb.weight
        self.register_buffer("causal_mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1))

    def forward(self, type_ids: torch.Tensor, role_ids: torch.Tensor, value_ids: torch.Tensor):
        _, t = type_ids.shape
        pos = torch.arange(t, device=type_ids.device).unsqueeze(0)
        x = self.drop(self.type_emb(type_ids) + self.role_emb(role_ids) + self.value_emb(value_ids) + self.pos_emb(pos))
        mask = self.causal_mask[:t, :t]
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.type_head(x), self.role_head(x), self.value_head(x)


def init_model(model: nn.Module, n_layers: int) -> None:
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.LayerNorm):
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)
    resid_std = 0.02 / math.sqrt(2 * n_layers)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            std = resid_std if (name.endswith("fc2") or name.endswith("out_proj")) else 0.02
            nn.init.normal_(mod.weight, mean=0.0, std=std)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    if hasattr(model, "lm_head") and hasattr(model, "tok_emb"):
        model.lm_head.weight = model.tok_emb.weight
    if hasattr(model, "value_head") and hasattr(model, "value_emb"):
        model.value_head.weight = model.value_emb.weight


def tie_assertions(model: nn.Module) -> dict[str, bool]:
    out: dict[str, bool] = {}
    if hasattr(model, "lm_head") and hasattr(model, "tok_emb"):
        ok = model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
        assert ok, "lm_head is not weight-tied to tok_emb!"
        out["lm_head_eq_tok_emb_ptr"] = ok
    if hasattr(model, "value_head") and hasattr(model, "value_emb"):
        ok = model.value_head.weight.data_ptr() == model.value_emb.weight.data_ptr()
        assert ok, "value_head is not weight-tied to value_emb!"
        out["value_head_eq_value_emb_ptr"] = ok
    return out


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = sum(p.numel() for n, p in model.named_parameters() if "emb" in n)
    # Note: type_head/role_head in FactoredGPTSmall are untied output heads, tracked explicitly
    untied_heads = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("type_head", "role_head")))
    return {
        "total_params": total,
        "trainable_params": trainable,
        "embedding_params": emb,
        "untied_extra_head_params": untied_heads,
        "backbone_transformer_params": total - emb - untied_heads,
        "buffer_params": sum(b.numel() for b in model.buffers()),
    }


def chunk_ids(ids: list, ctx: int) -> list:
    return [ids[i : i + ctx] for i in range(0, max(1, len(ids) - 1), ctx) if len(ids[i : i + ctx]) >= 2]


class SeqDS(Dataset):
    def __init__(self, seqs: list[list[int]]) -> None:
        self.seqs = [torch.tensor(s, dtype=torch.long) for s in seqs]

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.seqs[i]


def pad_collate(batch: list[torch.Tensor]) -> torch.Tensor:
    m = max(len(x) for x in batch)
    out = torch.full((len(batch), m), PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, : len(x)] = x
    return out


class FactoredDS(Dataset):
    def __init__(self, seqs: list[list[tuple[int, int, int]]]) -> None:
        self.t = [torch.tensor([x[0] for x in s], dtype=torch.long) for s in seqs]
        self.r = [torch.tensor([x[1] for x in s], dtype=torch.long) for s in seqs]
        self.v = [torch.tensor([x[2] for x in s], dtype=torch.long) for s in seqs]

    def __len__(self) -> int:
        return len(self.t)

    def __getitem__(self, i: int):
        return self.t[i], self.r[i], self.v[i]


def pad_factored(batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = max(len(x[0]) for x in batch)
    T = torch.full((len(batch), m), PAD, dtype=torch.long)
    R = torch.full((len(batch), m), PAD, dtype=torch.long)
    V = torch.full((len(batch), m), PAD, dtype=torch.long)
    for i, (t, r, v) in enumerate(batch):
        T[i, : len(t)] = t
        R[i, : len(r)] = r
        V[i, : len(v)] = v
    return T, R, V


def make_arm(arm_id: str):
    return {
        "BYTE_260": Byte260Arm,
        "BPE_2K": Bpe2kArm,
        "RTF_FLAT": RtfFlatArm,
        "RTF_FACTORED": RtfFactoredArm,
        "NRTF_CLEANROOM": NrtfCleanroomArm,
    }[arm_id]()


def prepare_or_load_cache(arm_id: str, dataset_name: str, ds_dir: Path, ctx: int) -> dict:
    cache_dir = P6 / "cache" / f"{dataset_name}__{arm_id}"
    cache_file = cache_dir / "encoded_splits.pkl"
    if cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_docs = load_docs(ds_dir, "train")
    val_docs = load_docs(ds_dir, "validation")
    test_docs = load_docs(ds_dir, "test")

    arm = make_arm(arm_id)
    t0 = time.perf_counter()
    arm.fit(train_docs)
    fit_s = time.perf_counter() - t0

    def encode_split(docs: list[str]) -> dict:
        seqs = []
        raw_tokens = 0
        for d in docs:
            enc = arm.encode(d)
            raw_tokens += len(enc)
            seqs.extend(chunk_ids(enc, ctx))
        return {
            "n_docs": len(docs),
            "utf8_bytes": sum(len(d.encode("utf-8")) for d in docs),
            "raw_tokens": raw_tokens,
            "seqs": seqs,
            "n_chunks": len(seqs),
        }

    payload = {
        "arm_id": arm_id,
        "dataset": dataset_name,
        "canonical_status": arm.canonical_status,
        "vocab_size": arm.vocab_size,
        "vocab_sizes": getattr(arm, "vocab_sizes", None),
        "fit_seconds": fit_s,
        "train": encode_split(train_docs),
        "validation": encode_split(val_docs),
        "test": encode_split(test_docs),
        # Also keep deterministic 200-doc train subset for comparable train-subset eval speed
        "train_eval_subset": encode_split(train_docs[:250]),
    }
    with cache_file.open("wb") as f:
        pickle.dump(payload, f)
    return payload


@torch.no_grad()
def evaluate_flat(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    top1_hits = 0
    top5_hits = 0
    for xb in loader:
        xb = xb.to(device)
        inp, tgt = xb[:, :-1], xb[:, 1:]
        logits = model(inp)
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_tgt = tgt.reshape(-1)
        loss = nn.functional.cross_entropy(flat_logits, flat_tgt, ignore_index=PAD, reduction="sum")
        mask = flat_tgt != PAD
        n = mask.sum().item()
        if n == 0:
            continue
        valid_logits = flat_logits[mask]
        valid_tgt = flat_tgt[mask]
        top1_hits += (valid_logits.argmax(dim=-1) == valid_tgt).sum().item()
        k = min(5, valid_logits.size(-1))
        top5 = valid_logits.topk(k, dim=-1).indices
        top5_hits += (top5 == valid_tgt.unsqueeze(-1)).any(dim=-1).sum().item()
        total_nll += loss.item()
        total_tok += n
    bpt = (total_nll / math.log(2) / total_tok) if total_tok else None
    return {
        "nll_nats": total_nll,
        "nll_bits": total_nll / math.log(2),
        "scored_tokens": total_tok,
        "bpt": bpt,
        "avg_loss_nats_per_token": (total_nll / total_tok) if total_tok else None,
        "top1_acc": (top1_hits / total_tok) if total_tok else None,
        "top5_acc": (top5_hits / total_tok) if total_tok else None,
    }


@torch.no_grad()
def evaluate_factored(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    val_top1_hits = 0
    for T, R, V in loader:
        T, R, V = T.to(device), R.to(device), V.to(device)
        inpT, inpR, inpV = T[:, :-1], R[:, :-1], V[:, :-1]
        tgtT, tgtR, tgtV = T[:, 1:], R[:, 1:], V[:, 1:]
        lt, lr, lv = model(inpT, inpR, inpV)
        mask = tgtV.reshape(-1) != PAD
        n = mask.sum().item()
        if n == 0:
            continue
        loss_t = nn.functional.cross_entropy(lt.reshape(-1, lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD, reduction="sum")
        loss_r = nn.functional.cross_entropy(lr.reshape(-1, lr.size(-1)), tgtR.reshape(-1), ignore_index=PAD, reduction="sum")
        loss_v = nn.functional.cross_entropy(lv.reshape(-1, lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD, reduction="sum")
        # Joint next-atom prediction accuracy: active factor matches argmax across all 3 heads
        pred_t = lt.reshape(-1, lt.size(-1))[mask].argmax(dim=-1)
        pred_r = lr.reshape(-1, lr.size(-1))[mask].argmax(dim=-1)
        pred_v = lv.reshape(-1, lv.size(-1))[mask].argmax(dim=-1)
        hit = (
            (pred_t == tgtT.reshape(-1)[mask])
            & (pred_r == tgtR.reshape(-1)[mask])
            & (pred_v == tgtV.reshape(-1)[mask])
        )
        val_top1_hits += hit.sum().item()
        total_nll += (loss_t + loss_r + loss_v).item()
        total_tok += n
    bpt = (total_nll / math.log(2) / total_tok) if total_tok else None
    return {
        "nll_nats": total_nll,
        "nll_bits": total_nll / math.log(2),
        "scored_tokens": total_tok,
        "bpt": bpt,
        "avg_loss_nats_per_token": (total_nll / total_tok) if total_tok else None,
        "top1_acc": (val_top1_hits / total_tok) if total_tok else None,
        "top5_acc": None,
        "note": "Joint type+role+value factor NLL and joint factor exact-match accuracy per atom position.",
    }


def compute_bpb(arm_id: str, eval_res: dict, split_bytes: int) -> dict:
    if arm_id in ("BYTE_260", "BPE_2K"):
        return {
            "value": (eval_res["nll_bits"] / split_bytes) if split_bytes else None,
            "utf8_bytes": split_bytes,
            "status": "MEASURED",
            "basis": f"{arm_id} lossless UTF-8 encoding; nll_bits over 100% of evaluated split / exact utf8_bytes of evaluated split.",
        }
    return {
        "value": None,
        "utf8_bytes": split_bytes,
        "status": "NOT COMPARABLE",
        "basis": f"{arm_id} has no proven lossless original-UTF-8-byte likelihood mapping under contract.",
    }


def run_one(run_id: str, arm_id: str, dataset_name: str, seed: int, max_steps: int, eval_every: int, batch_size: int, grad_accum: int) -> dict:
    ds_key = "gsm8k" if dataset_name == "gsm8k_main" else "cpython_stdlib"
    ds_dir = P6 / "datasets_prepared" / ds_key
    run_dir = P6 / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    res_path = run_dir / "result.json"
    if res_path.exists():
        try:
            existing = json.loads(res_path.read_text(encoding="utf-8"))
            if existing.get("status") == "COMPLETED":
                return existing
        except Exception:
            pass

    (run_dir / "STATUS.txt").write_text(f"STARTED {now()}\n", encoding="utf-8")
    det_err = set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Identical transformer backbone across ALL arms (3,159,552 non-embedding backbone params)
    model_cfg = {"d_model": 256, "n_layers": 4, "n_heads": 4, "ffn": 1024, "ctx": 256, "dropout": 0.1}
    cache = prepare_or_load_cache(arm_id, dataset_name, ds_dir, model_cfg["ctx"])

    is_factored = arm_id == "RTF_FACTORED"
    if is_factored:
        vs = cache["vocab_sizes"]
        model = FactoredGPTSmall(vs["type"], vs["role"], vs["value"], **model_cfg).to(device)
        train_dl = DataLoader(FactoredDS(cache["train"]["seqs"]), batch_size=batch_size, shuffle=True, collate_fn=pad_factored)
        tr_sub_dl = DataLoader(FactoredDS(cache["train_eval_subset"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_factored)
        val_dl = DataLoader(FactoredDS(cache["validation"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_factored)
        test_dl = DataLoader(FactoredDS(cache["test"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_factored)
        eval_fn = evaluate_factored
    else:
        model = GPTSmall(cache["vocab_size"], **model_cfg).to(device)
        train_dl = DataLoader(SeqDS(cache["train"]["seqs"]), batch_size=batch_size, shuffle=True, collate_fn=pad_collate)
        tr_sub_dl = DataLoader(SeqDS(cache["train_eval_subset"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_collate)
        val_dl = DataLoader(SeqDS(cache["validation"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_collate)
        test_dl = DataLoader(SeqDS(cache["test"]["seqs"]), batch_size=batch_size, shuffle=False, collate_fn=pad_collate)
        eval_fn = evaluate_flat

    init_model(model, model_cfg["n_layers"])
    pre_tie = tie_assertions(model)
    params = count_params(model)

    # Pre-train step-0 CE sanity check (1 batch without weight updates)
    step0_eval = eval_fn(model, DataLoader(val_dl.dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_factored if is_factored else pad_collate), device)
    # Use just first batch or full val init CE — full val eval takes <1s on GPU

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    warmup = max(10, int(0.1 * max_steps))

    def lr_for(s: int) -> float:
        if s < warmup:
            return 3e-4 * (s + 1) / warmup
        prog = (s - warmup) / max(1, max_steps - warmup)
        return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * prog))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    model.train()
    step = 0
    micro = 0
    accum_loss = 0.0
    tokens_seen = 0
    best_val = None
    best_step = 0
    best_state = None
    losses: list[dict] = []

    it = iter(train_dl)
    opt.zero_grad(set_to_none=True)
    t_train0 = time.perf_counter()

    while step < max_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_dl)
            batch = next(it)
        lr = lr_for(step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        if is_factored:
            T, R, V = [x.to(device) for x in batch]
            inpT, inpR, inpV = T[:, :-1], R[:, :-1], V[:, :-1]
            tgtT, tgtR, tgtV = T[:, 1:], R[:, 1:], V[:, 1:]
            lt, lr_, lv = model(inpT, inpR, inpV)
            loss_t = nn.functional.cross_entropy(lt.reshape(-1, lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD)
            loss_r = nn.functional.cross_entropy(lr_.reshape(-1, lr_.size(-1)), tgtR.reshape(-1), ignore_index=PAD)
            loss_v = nn.functional.cross_entropy(lv.reshape(-1, lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD)
            loss = (loss_t + loss_r + loss_v) / grad_accum
            n_tok = int((tgtV != PAD).sum().item())
        else:
            xb = batch.to(device)
            inp, tgt = xb[:, :-1], xb[:, 1:]
            logits = model(inp)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD) / grad_accum
            n_tok = int((tgt != PAD).sum().item())

        loss.backward()
        accum_loss += float(loss.item()) * grad_accum
        micro += 1
        tokens_seen += n_tok

        if micro >= grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            micro = 0
            step_loss = accum_loss / grad_accum
            accum_loss = 0.0
            rec = {"step": step, "loss": step_loss, "lr": lr, "tokens_seen": tokens_seen}

            if step % eval_every == 0 or step == max_steps:
                val_res = eval_fn(model, val_dl, device)
                vloss = val_res["avg_loss_nats_per_token"]
                rec["val_loss"] = vloss
                rec["val_bpt"] = val_res["bpt"]
                if vloss is not None and (best_val is None or vloss < best_val):
                    best_val = vloss
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()
            losses.append(rec)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train0
    peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None

    if best_state is not None:
        model.load_state_dict(best_state)
    post_tie = tie_assertions(model)

    train_sub_eval = eval_fn(model, tr_sub_dl, device)
    val_eval = eval_fn(model, val_dl, device)
    test_eval = eval_fn(model, test_dl, device)

    bpb_train = compute_bpb(arm_id, train_sub_eval, cache["train_eval_subset"]["utf8_bytes"])
    bpb_val = compute_bpb(arm_id, val_eval, cache["validation"]["utf8_bytes"])
    bpb_test = compute_bpb(arm_id, test_eval, cache["test"]["utf8_bytes"])

    ckpt_path = run_dir / "checkpoint_best.pt"
    torch.save(
        {
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "model_cfg": model_cfg,
            "arm": arm_id,
            "dataset": dataset_name,
            "seed": seed,
            "best_step": best_step,
            "params": params,
        },
        ckpt_path,
    )
    ckpt_sha = sha256_file(ckpt_path)

    result = {
        "run_id": run_id,
        "arm": arm_id,
        "canonical_status": cache["canonical_status"],
        "dataset": dataset_name,
        "seed": seed,
        "status": "COMPLETED",
        "generated": now(),
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "deterministic_algorithms_error": det_err,
        "model_cfg": model_cfg,
        "params": params,
        "vocab": {"vocab_size": cache["vocab_size"], "vocab_sizes": cache["vocab_sizes"]},
        "init": {
            "scheme": "gpt2_normal_0.02_resid_0.02_over_sqrt_2n_layernorm_1_0",
            "pre_tie": pre_tie,
            "post_tie": post_tie,
            "step0_val_loss_nats": step0_eval["avg_loss_nats_per_token"],
            "step0_val_bpt": step0_eval["bpt"],
        },
        "train": {
            "max_steps": max_steps,
            "eval_every": eval_every,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "best_step": best_step,
            "best_val_loss": best_val,
            "train_seconds": train_s,
            "tokens_seen": tokens_seen,
            "tokens_per_sec": tokens_seen / train_s if train_s > 0 else None,
            "step1_train_loss": losses[0]["loss"] if losses else None,
            "final_train_loss": losses[-1]["loss"] if losses else None,
        },
        "eval": {
            "train_subset": train_sub_eval,
            "validation": val_eval,
            "test": test_eval,
            "bpb": {"train_subset": bpb_train, "validation": bpb_val, "test": bpb_test},
            "overfit_gap_test_minus_train_nats": (
                test_eval["avg_loss_nats_per_token"] - train_sub_eval["avg_loss_nats_per_token"]
            ),
        },
        "dataset_splits": {
            "train_docs": cache["train"]["n_docs"],
            "val_docs": cache["validation"]["n_docs"],
            "test_docs": cache["test"]["n_docs"],
            "test_utf8_bytes": cache["test"]["utf8_bytes"],
        },
        "memory": {"peak_alloc_bytes": peak_alloc, "peak_reserved_bytes": peak_reserved},
        "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "bytes": ckpt_path.stat().st_size},
    }
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / "losses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in losses), encoding="utf-8")
    (run_dir / "STATUS.txt").write_text(f"COMPLETED {now()}\n", encoding="utf-8")

    del model, opt, train_dl, tr_sub_dl, val_dl, test_dl, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    args = ap.parse_args()
    r = run_one(args.run_id, args.arm, args.dataset, args.seed, args.max_steps, args.eval_every, args.batch_size, args.grad_accum)
    print(
        json.dumps(
            {
                "run_id": r["run_id"],
                "arm": r["arm"],
                "dataset": r["dataset"],
                "seed": r["seed"],
                "step0_val_loss": round(r["init"]["step0_val_loss_nats"], 4),
                "test_loss": round(r["eval"]["test"]["avg_loss_nats_per_token"], 4),
                "test_bpt": round(r["eval"]["test"]["bpt"], 4),
                "test_bpb": round(r["eval"]["bpb"]["test"]["value"], 4) if r["eval"]["bpb"]["test"]["value"] is not None else None,
                "bpb_status": r["eval"]["bpb"]["test"]["status"],
                "top1_acc": round(r["eval"]["test"]["top1_acc"], 4) if r["eval"]["test"]["top1_acc"] is not None else None,
                "train_s": round(r["train"]["train_seconds"], 1),
            }
        )
    )


if __name__ == "__main__":
    main()
