# TBAF Phase 6 Scientific Remediation — Reproducibility Report

**Campaign:** `TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001`  
**Audit Baseline Preserved:** `TBAF_PHASE6_CONFIRMATORY_VALIDATION_001` (read-only historical record; zero files altered)

---

## 1. Environment & Hardware Record

- **CPU:** `13th Gen Intel(R) Core(TM) i5-13420H` (`8` physical cores / `12` logical)
- **System Memory:** `15.71 GB` RAM
- **Operating System:** `Windows-11-10.0.26300-SP0`
- **Python Runtime:** `Python 3.12.10`
- **GPU:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- **Determinism Configuration:** `CUBLAS_WORKSPACE_CONFIG=:4096:8`, fixed per-run seeds `{20261221, 20261222, 20261223}` (paired with original `{20261221..20261225}` where 5-seed re-evaluation applies), and deterministic SHA-256 subset tag `phase6_remed_train_subset_v1_20261217`.

---

## 2. Deterministic Dataset Subset & Checkpoints Verification

- **Original `50/50` Phase 6 Checkpoints Re-Evaluated (`scripts/remediate_eval_and_subsets.py`):**
  - Re-computed test loss over exact Phase 6 token caches; maximum observed difference vs. original recorded `test_nll`: **`<= 4.5e-8` nats/tok** (`exit 0`, `REMEDIATED_50RUN_EVAL_OK`).
  - Selected `k=250` training evaluation documents per corpus (`gsm8k_main`, `cpython_stdlib`) sorted by `SHA256(sampling_seed_tag + ":" + doc_id)` (`manifests/representative_train_subset_ids.json`), zero train/val/test overlap.
- **New `24/24` GPU Remediation Runs (`configs/remediation_plan_locked.json`, `scripts/run_remediation_experiments.py`):**
  - `Track E1` (`6` runs): `R_E1_gsm8k_main__RTF_FACTORED_V2__s20261221..23`, `R_E1_cpython_stdlib__RTF_FACTORED_V2__s20261221..23`.
  - `Track E2` (`12` runs): `R_E2_gsm8k_main__{BYTE_260,BPE_2K,RTF_FLAT,NRTF_CLEANROOM}__ep2__s20261221..23`.
  - `Track E3` (`6` runs): `R_E3_gsm8k_main__BPE_2K_CAP_7M__steps{600,484}__s20261221..23`.
  - Every run writes `result.json`, `losses.jsonl`, and `checkpoint_best.pt` with recorded `checkpoint.sha256` digests verified cleanly.

---

## 3. Idle-Host CPU Benchmark Reproduction

Run `scripts/benchmark_cpu_remediated.py` on an idle workstation (`gpu_state` at `0%` / `17 MiB`, background CPU `14.89%` start / `12.36%` end):
- Sweeps `batch_size_docs` $\in \{1, 5, 10, 25, 50, 100, 250, 500\}$, `warmups`, and `repeats=10` timed iterations per `(dataset, arm, N)`.
- Reports separate `encode_median_ms`, `encode_mean_ms`, `encode_sd_ms`, `encode_iqr_ms`, `encode_mb_s` and `decode_median_ms`, `decode_mean_ms`, `decode_sd_ms`, `decode_iqr_ms`, `decode_mb_s` into `results/remediated_cpu_scaling.json` and `results/remediated_cpu_scaling.csv`.

---

## 4. Ordered Reproduction Pipeline

```powershell
# 1. Re-evaluate all 50 Phase 6 checkpoints + generate SHA-256 representative subset IDs
py -3 TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/scripts/remediate_eval_and_subsets.py

# 2. Idle-host CPU encode & decode scaling benchmark
py -3 TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/scripts/benchmark_cpu_remediated.py

# 3. Execute locked 24-run GPU remediation queue (Tracks E1, E2, E3)
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
py -3 -u TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/scripts/run_remediation_experiments.py

# 4. Run corrected descriptive + paired analytical statistics (Cohen's dz, Holm correction)
py -3 TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/scripts/analyze_remediation_stats.py

# 5. Generate 6 SVG + 300 DPI PNG + Source CSV publication figures
py -3 TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/scripts/make_remediation_figures.py
```

All non-binary deliverables, scripts, source CSVs, JSON summaries, and markdown reports are checksummed in `PHASE6_REMEDIATION_MANIFEST.sha256` and verified against independent re-hashing. (Model checkpoints `*.pt` are hashed in `remediation_gpu_runs_full.json` and excluded from public GitHub upload per archival size policy.)
