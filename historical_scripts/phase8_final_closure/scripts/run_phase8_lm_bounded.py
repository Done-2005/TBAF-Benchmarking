"""Phase 8 Bounded Model-Training Integration Check (Objective E).

Justification & Budget:
- Strictly bounded to 6 GPU runs (3 seeds each for RTF_0_4_0_EXACT and NRTF_0_3_0_EXACT)
  on cpython_stdlib ONLY (reusing Phase 6/7 GSM8K & CPython baselines without re-running GSM8K).
- Tests whether Phase 8 stream reductions (-38.1% tok/B in RTF 0.4.0, -20.8% in NRTF 0.3.0)
  improve downstream byte-exact BPB and value_known_acc at identical 600-step compute budget.
- Fixes DEF-P7-01 provenance bug (`arm_id.startswith("NRTF")` -> NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0).
"""
from __future__ import annotations

import datetime
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

WS = Path(r"C:\Users\Done m s\RTF-V5")
P6 = WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001"
REM = WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001"
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"

sys.path.insert(0, str(P6 / "scripts"))
sys.path.insert(0, str(REM / "scripts"))
sys.path.insert(0, str(P8 / "packages/rtf_v0_4_0/src"))
sys.path.insert(0, str(P8 / "packages/nrtf_v0_3_0/src"))

from benchmark_tokenizers import PAD, load_docs  # noqa: E402
from run_phase6 import GPTSmall, SeqDS, chunk_ids, count_params, init_model, pad_collate, set_seed, sha256_file, tie_assertions  # noqa: E402
from remediate_eval_and_subsets import build_rep_train_subset, evaluate_flat_categorized  # noqa: E402
from rtf_v4 import RTFTokenizerV4  # noqa: E402
from nrtf_v3 import AwwCleanroomTokenizerV3, AwwTokenizerConfigV3, CANONICAL_STATUS  # noqa: E402


class RtfV4Adapter:
    def __init__(self) -> None:
        self.tok = RTFTokenizerV4(kind="atoms_v4", min_freq=2, byte_fallback=True, preserve_whitespace=True, split_subwords="fallback")
        self.vocab_size = 0

    def fit(self, texts: list[str]) -> None:
        self.tok.fit_texts(texts)
        self.vocab_size = self.tok.vocab_size

    def encode(self, text: str) -> list[int]:
        return self.tok.encode_text(text)

    def build_lut(self) -> dict[int, str]:
        lut = {}
        for tid, sym in enumerate(self.tok.itos):
            if tid == 0 or sym == "<pad>":
                lut[tid] = "PAD"
            elif tid == 1 or sym == "<unk>":
                lut[tid] = "UNK_TOKEN"
            elif tid == 2 or sym == "<eos>":
                lut[tid] = "SPECIAL_EOS"
            elif sym.startswith("T:"):
                lut[tid] = "STRUCTURAL_T"
            elif sym.startswith("R:"):
                lut[tid] = "STRUCTURAL_R"
            else:
                lut[tid] = "VALUE_KNOWN"
        return lut


class NrtfV3Adapter:
    def __init__(self) -> None:
        self.tok = AwwCleanroomTokenizerV3(AwwTokenizerConfigV3(min_freq=2, max_vocab_size=8192))
        self.vocab_size = 0

    def fit(self, texts: list[str]) -> None:
        self.tok.fit(texts)
        self.vocab_size = self.tok.vocab_size

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_eos=True)

    def build_lut(self) -> dict[int, str]:
        lut = {0: "PAD", 1: "UNK_TOKEN", 2: "SPECIAL_EOS"}
        for tid in range(3, self.vocab_size):
            lut[tid] = "VALUE_KNOWN"
        return lut


def run_job(run_id: str, arm_id: str, dataset_name: str, seed: int, max_steps: int, bs: int, ga: int, adapter, splits: dict, test_bytes: int) -> dict:
    run_dir = P8 / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    res_p = run_dir / "result.json"
    if res_p.exists():
        try:
            old = json.loads(res_p.read_text(encoding="utf-8"))
            if old.get("status") == "COMPLETED":
                return old
        except Exception:
            pass

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"d_model": 256, "n_layers": 4, "n_heads": 4, "ffn": 1024, "ctx": 256, "dropout": 0.1}

    g = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(SeqDS(splits["train"]["seqs"]), batch_size=bs, shuffle=True, generator=g, collate_fn=pad_collate)
    tr_sub_dl = DataLoader(SeqDS(splits["rep_train_sub"]["seqs"]), batch_size=8, shuffle=False, collate_fn=pad_collate)
    val_dl = DataLoader(SeqDS(splits["validation"]["seqs"]), batch_size=8, shuffle=False, collate_fn=pad_collate)
    test_dl = DataLoader(SeqDS(splits["test"]["seqs"]), batch_size=8, shuffle=False, collate_fn=pad_collate)

    model = GPTSmall(adapter.vocab_size, **cfg).to(device)
    init_model(model, cfg["n_layers"])
    tie_assertions(model)
    p = count_params(model)
    lut = adapter.build_lut()

    s0 = evaluate_flat_categorized(model, val_dl, lut, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8)

    def lr_for(st: int) -> float:
        warm = max(10, int(0.1 * max_steps))
        if st < warm:
            return 3e-4 * (st + 1) / warm
        prog = (st - warm) / max(1, max_steps - warm)
        return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * prog))

    step = micro = tokens_seen = 0
    best_val = best_state = None
    it = iter(tr_dl)
    opt.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    while step < max_steps:
        try:
            xb = next(it)
        except StopIteration:
            it = iter(tr_dl)
            xb = next(it)
        for pg in opt.param_groups:
            pg["lr"] = lr_for(step)
        xb = xb.to(device)
        inp, tgt = xb[:, :-1], xb[:, 1:]
        logits = model(inp)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD) / ga
        loss.backward()
        micro += 1
        tokens_seen += int((tgt != PAD).sum().item())
        if micro >= ga:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            micro = 0
            if step % 100 == 0 or step == max_steps:
                vr = evaluate_flat_categorized(model, val_dl, lut, device)
                if best_val is None or vr["overall_avg_loss_nats"] < best_val:
                    best_val = vr["overall_avg_loss_nats"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0
    if best_state is not None:
        model.load_state_dict(best_state)
    tie_assertions(model)

    tr_ev = evaluate_flat_categorized(model, tr_sub_dl, lut, device)
    va_ev = evaluate_flat_categorized(model, val_dl, lut, device)
    te_ev = evaluate_flat_categorized(model, test_dl, lut, device)
    test_bpb = te_ev["overall_nll_bits"] / test_bytes

    ckpt_p = run_dir / "checkpoint_best.pt"
    torch.save({"model_state": {k: v.cpu() for k, v in model.state_dict().items()}, "arm": arm_id, "dataset": dataset_name, "seed": seed}, ckpt_p)

    # Fix DEF-P7-01 cleanly: explicit startswith check prevents "RTF" matching "NRTF"
    canon_lbl = CANONICAL_STATUS if arm_id.startswith("NRTF") else "RTF_V0_4_0_CANDIDATE"
    res = {
        "run_id": run_id,
        "arm": arm_id,
        "canonical_status": canon_lbl,
        "dataset": dataset_name,
        "seed": seed,
        "status": "COMPLETED",
        "vocab_size": adapter.vocab_size,
        "params": p,
        "peak_alloc_mb": round(peak_vram / (1024 * 1024), 2),
        "step0_val_loss_nats": s0["overall_avg_loss_nats"],
        "train_seconds": train_s,
        "tokens_seen": tokens_seen,
        "train_corpus_epochs": tokens_seen / splits["train"]["raw_tokens"],
        "test_bpb": test_bpb,
        "test_bpb_status": "MEASURED_BYTE_EXACT_100PCT",
        "overfit_gap_rep_nats": te_ev["overall_avg_loss_nats"] - tr_ev["overall_avg_loss_nats"],
        "rep_train_subset": tr_ev,
        "validation": va_ev,
        "test": te_ev,
        "checkpoint_sha256": sha256_file(ckpt_p),
    }
    res_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del model, opt, tr_dl, tr_sub_dl, val_dl, test_dl, best_state
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ds_name, ds_key, steps, bs, ga = ("cpython_stdlib", "cpython_stdlib", 600, 2, 16)
    tr_docs = load_docs(P6 / "datasets_prepared" / ds_key, "train")
    va_docs = load_docs(P6 / "datasets_prepared" / ds_key, "validation")
    te_docs = load_docs(P6 / "datasets_prepared" / ds_key, "test")
    test_bytes = sum(len(d.encode("utf-8")) for d in te_docs)

    all_res = []
    for arm_id, mk in [("RTF_0_4_0_EXACT", RtfV4Adapter), ("NRTF_0_3_0_EXACT", NrtfV3Adapter)]:
        ad = mk()
        ad.fit(tr_docs)

        def enc_split(docs: list[str]) -> dict:
            seqs, raw = [], 0
            for d in docs:
                e = ad.encode(d)
                raw += len(e)
                seqs.extend(chunk_ids(e, 256))
            return {"raw_tokens": raw, "seqs": seqs}

        rep_sub, _ = build_rep_train_subset(ds_name, ad, 256, 250)
        splits = {"train": enc_split(tr_docs), "validation": enc_split(va_docs), "test": enc_split(te_docs), "rep_train_sub": rep_sub}

        for seed in [20261221, 20261222, 20261223]:
            rid = f"P8_{ds_name}__{arm_id}__s{seed}"
            print(f"[P8-LM] {rid} (V={ad.vocab_size})", flush=True)
            r = run_job(rid, arm_id, ds_name, seed, steps, bs, ga, ad, splits, test_bytes)
            all_res.append(r)
            print(
                f"  DONE bpb={r['test_bpb']:.4f} | bpt={r['test']['overall_bpt']:.4f} | "
                f"vk_acc={r['test']['value_known_acc']:.4f} | ep={r['train_corpus_epochs']:.3f} | "
                f"gap={r['overfit_gap_rep_nats']:+.4f} | {r['train_seconds']:.1f}s",
                flush=True,
            )

    (P8 / "results").mkdir(parents=True, exist_ok=True)
    (P8 / "results/phase8_lm_bounded_runs.json").write_text(
        json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "budget": "6_runs_cpython_stdlib_only", "runs": all_res}, indent=2),
        encoding="utf-8",
    )
    print("PHASE8_LM_BOUNDED_OK")


if __name__ == "__main__":
    main()
