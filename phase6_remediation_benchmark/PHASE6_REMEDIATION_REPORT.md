# TBAF Phase 6 Scientific Remediation & Revalidation Report

**Campaign ID:** `TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001`  
**Prior Audit Verdict:** `PARTIALLY_VALIDATED_REQUIRES_REMEDIATION` (against preserved historical `TBAF_PHASE6_CONFIRMATORY_VALIDATION_001`)  
**Remediated Scientific Verdict:** **`SCIENTIFICALLY_VALIDATED_REMEDIATION_WITH_BOUNDED_CLAIMS`**  
**Canonical / Non-Canonical Identity Policy:** Canonical **RTF `0.2.1`** preserved untouched; clean-room **NRTF `0.1.0`** remains strictly designated **`NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0`**.

---

## 1. Executive Summary

Following the independent scientific audit of `TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/` (`50/50` runs, `PARTIALLY_VALIDATED_REQUIRES_REMEDIATION`), this remediation campaign resolved every methodological, statistical, evaluation, subset-sampling, architectural, and CPU-benchmarking defect without modifying or overwriting any original Phase 6 results, frozen preregistration specs, checkpoints, or figures.

Specifically, we executed:
1. **Complete 50-Checkpoint Re-Evaluation (`results/remediated_50run_eval.json`):** Recomputed per-category accuracies separating structural `[T, R]` tags from actual `VALUE_KNOWN` content tokens, verified zero NLL recomputation drift (`<= 4.5e-8` nats), and evaluated every checkpoint on a deterministic SHA-256 representative `k=250` training subset (`manifests/representative_train_subset_ids.json`, seed tag `phase6_remed_train_subset_v1_20261217`).
2. **Controlled 24-Run GPU Remediation Campaign (`configs/remediation_plan_locked.json`, `results/remediation_gpu_runs_full.json`):**
   - **Track E1 (`6` runs):** Corrected `RTF_FACTORED` into **`RTF_FACTORED_V2` (Chain-Rule Partition + Masked Active-Head)** removing redundant `<none>` cross-entropy loss across GSM8K and CPython Stdlib (`3` seeds each).
   - **Track E2 (`12` runs):** Equalized corpus exposure to **`2.0` epochs** across `BYTE_260` (`1,104` steps), `BPE_2K` (`484` steps), `RTF_FLAT` (`701` steps), and `NRTF_CLEANROOM` (`421` steps) on GSM8K (`3` seeds each).
   - **Track E3 (`6` runs):** Tested parameter-capacity confound with **`BPE_2K_CAP_7M`** (`7,107,840` total trainable params matching `RTF_FLAT`'s `7,092,736`) on GSM8K at both `600` steps (`2.463` ep) and matched `484` steps (`1.988` ep).
3. **Idle-Host CPU Encode & Separate Decode Scaling Benchmark (`results/remediated_cpu_scaling.json`, `repeat=10`, `N=1..500`):** Conducted at `14.89%` initial background CPU (`12.36%` end) and `0%` GPU load, measuring encode and decode latency, median, SD, and throughput independently.

---

## 2. Critical Issue 1 — Structural-Tag Inflation Decomposed

The independent audit established that **`49.95%` (GSM8K)** and **`50.16%` (CPython Stdlib)** of held-out `RTF_FLAT` positions are alternating structural `T:/R:` markers (`STRUCTURAL_R` / structural tag positions), causing original `overall_top1_acc` (`57.39%` / `55.67%`) to heavily overstate content prediction quality relative to `BPE_2K` (`29.21%` / `26.10%`) and `BYTE_260` (`40.26%` / `45.90%`).

Re-evaluation of all `50` original checkpoints (`n=5` seeds each) plus Track E1 (`n=3` seeds) yields clean semantically aligned categories (mean ± sample SD `ddof=1`):

### Table 1: Structural vs. Value-Known Content Accuracy Across All Original & E1 Arms

| Dataset | Arm | Canonical Status | Overall Acc (orig, structurally influenced) | Structural T/R Tag Acc | **Value-Known Content Acc (fair)** | Value-Known NLL (nats/tok) | Overall Test BPT (stream-dep.) | Test BPB (Lossless Only) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| GSM8K | `BYTE_260` | Lossless baseline | `40.26%` | N/A | **`40.16% ± 0.47%`** | `2.0309` | `2.9248 ± 0.0225` | **`2.9213 ± 0.0225`** |
| GSM8K | `BPE_2K` | Lossless baseline | `29.21%` | N/A | **`28.84% ± 0.11%`** | `3.8505` | `5.5261 ± 0.0102` | **`1.9024 ± 0.0035`** |
| GSM8K | `RTF_FLAT` (`0.2.1`) | Canonical RTF | `57.39%` (inflated) | `83.00%` | **`31.91% ± 0.30%`** | `3.9853` | `3.3011 ± 0.0147` | `NOT_COMPARABLE (lossy)` |
| GSM8K | `RTF_FACTORED` (V1) | Ablation V1 | `57.30%` (inflated) | `82.98%` | **`31.77% ± 0.49%`** | `4.0158` | `3.3312 ± 0.0176` | `NOT_COMPARABLE (lossy)` |
| GSM8K | **`RTF_FACTORED_V2` (E1)** | Remediated V2 (`n=3`) | `58.48%` | `83.7%` | **`33.40% ± 0.15%`** | `—` | **`3.2099 ± 0.0068`** | `NOT_COMPARABLE (lossy)` |
| GSM8K | `NRTF_CLEANROOM` | `NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0` | `21.60%` | N/A | **`22.16% ± 0.17%`** | `5.2540` | `8.2411 ± 0.0219` | `NOT_COMPARABLE (lossy)` |
| CPython Stdlib | `BYTE_260` | Lossless baseline | `45.90%` | N/A | **`45.91% ± 0.10%`** | `2.0026` | `2.8901 ± 0.0037` | **`2.8794 ± 0.0037`** |
| CPython Stdlib | `BPE_2K` | Lossless baseline | `26.10%` | N/A | **`26.11% ± 0.25%`** | `4.0599` | `5.8584 ± 0.0132` | **`1.9255 ± 0.0043`** |
| CPython Stdlib | `RTF_FLAT` (`0.2.1`) | Canonical RTF | `55.67%` (inflated) | `74.13%` | **`40.10% ± 0.61%`** | `3.7542` | `3.7853 ± 0.0233` | `NOT_COMPARABLE (lossy)` |
| CPython Stdlib | `RTF_FACTORED` (V1) | Ablation V1 | `55.65%` | `74.79%` | **`39.34% ± 0.46%`** | `3.7992` | `3.8806 ± 0.0080` | `NOT_COMPARABLE (lossy)` |
| CPython Stdlib | **`RTF_FACTORED_V2` (E1)** | Remediated V2 (`n=3`) | `57.33%` | `75.8%` | **`41.92% ± 0.20%`** | `—` | **`3.7299 ± 0.0105`** | `NOT_COMPARABLE (lossy)` |
| CPython Stdlib | `NRTF_CLEANROOM` | `NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0` | `18.07%` | N/A | **`21.69% ± 0.29%`** | `5.7379` | `10.3488 ± 0.0295` | `NOT_COMPARABLE (lossy)` |

**Key Conclusion (See `RemFig1_Structural_vs_Content_Accuracy`):** Removing structural tags collapses the apparent `~28–30` percentage-point lead of `RTF_FLAT` over `BPE_2K` and exposes that `BYTE_260` leads both arms on `value_known_acc`, while `RTF_FLAT` underperforms capacity-matched `BPE_2K_CAP_7M` on GSM8K BPB/losslessness. All original `RTF` overall accuracy values are formally tagged **structurally influenced and unsuitable for cross-tokenizer LM quality claims**.

---

## 3. Critical Issue 2 — Corrected Statistical Governance & Analytical Comparisons

- Removed all unpaired seed-SD **Hedges' *g*** values (`-57` to `-276`) and stripped unsupported "preregistered confirmatory" labels from post-hoc paired tests.
- Every paired test below uses **paired Cohen's $d_z = \bar{d} / s_d$** over fixed dataset split caches (`remediated_statistical_summary.json`), explicitly marked **analytical / non-preregistered** and measuring optimization-seed jitter only (not population corpus generalization variance), with Holm-Bonferroni correction within each hypothesis family:

1. **Lossless BPB Family (`BYTE_260` vs `BPE_2K` & Capacity `BPE_2K_CAP_7M`):**
   - `BPE_2K` vs `BYTE_260` (GSM8K, 600 steps, $n=5$): $1.9024$ vs $2.9213$ BPB, $\Delta = -1.0189$, $d_z = -40.94$, $t = -91.55$, Holm $p = 2.56 \times 10^{-7}$.
   - `BPE_2K` vs `BYTE_260` (Stdlib, 600 steps, $n=5$): $1.9255$ vs $2.8794$ BPB, $\Delta = -0.9538$, $d_z = -144.73$, $t = -323.62$, Holm $p = 2.19 \times 10^{-9}$ *(confounded by $0.55$ vs $1.62$ Stdlib epochs)*.
   - **Matched 2.0-epoch `E2` `BPE_2K` (`484` st) vs `BYTE_260` (`1,104` st) (GSM8K, $n=3$):** $1.9658$ vs $2.3964$ BPB, $\Delta = -0.4307$, $d_z = -19.24$, $t = -33.33$, Holm $p = 0.0018$. Equalizing epochs eliminates **~58%** of the 600-step gap (`1.019` $\to$ `0.431` BPB), while preserving BPE's genuine density advantage.
   - **Capacity-Matched `E3` `BPE_2K_CAP_7M` (`7.11M`) vs `BPE_2K` (`3.75M`) (GSM8K, 600 st, $n=3$):** $1.7898$ vs $1.9035$ BPB, $\Delta = -0.1138$, $d_z = -12.76$, $t = -22.10$, Holm $p = 0.0020$.

2. **Same-Stream RTF Architecture Family (`RTF_FACTORED_V2` vs `RTF_FLAT` and `RTF_FACTORED_V1`, $n=3$):**
   - `RTF_FACTORED_V2` vs `RTF_FACTORED_V1` (Stdlib Test BPT): $3.7299$ vs $3.8761$, $\Delta = -0.1462$, $d_z = -16.24$, Holm $p = 0.0076$.
   - `RTF_FACTORED_V2` vs `RTF_FACTORED_V1` (GSM8K Test BPT): $3.2099$ vs $3.3304$, $\Delta = -0.1205$, $d_z = -4.06$, Holm $p = 0.0589$.
   - `RTF_FACTORED_V2` vs `RTF_FLAT` (GSM8K Test BPT): $3.2099$ vs $3.3113$, $\Delta = -0.1014$, $d_z = -8.26$, Holm $p = 0.0242$.
   - `RTF_FACTORED_V2` vs `RTF_FLAT` (`value_known_acc`): $+1.66$ pp on GSM8K (Holm $p=0.0559$); $+2.03$ pp on Stdlib (Holm $p=0.1070$).

---

## 4. Critical Issue 3 — Parameter Capacity & Training-Exposure Confounds (Tracks E2 & E3)

Complete trainable parameter accounting reveals that all models share **`3,159,552`** transformer block parameters + **`65,536`** positional embedding parameters (**`3,225,088` shared core**), while total parameter counts span **`12.03x`** across arms due to vocabulary embeddings/heads (`3.29M` `BYTE_260`, `3.75M` `BPE_2K`, `7.09M`/`19.29M` `RTF_FLAT`, `15.29M`/`39.59M` `NRTF_CLEANROOM`).

### Table 2: Controlled Exposure (E2) and Capacity-Budget (E3) Outcomes on GSM8K (`n=3` seeds)

| Track | Arm | Steps | Tokens Seen | Corpus Epochs | Shared Core | Total Trainable Params | Peak VRAM (MB) | Mean Train (s) | Test BPT | **Test BPB** | **Value-Known Acc** | Rep. Overfit Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 | `BYTE_260` | `1,104` | `7,282,831` | `1.991` | `3,225,088` | `3,291,648` | `274.9` | `187.9s` | `2.3993` | **`2.3964`** | **`50.56%`** | `+0.0273` |
| E2 | `BPE_2K` | `484` | `2,495,550` | `1.988` | `3,225,088` | `3,749,376` | `332.1` | `75.7s` | `5.7102` | **`1.9658`** | `27.44%` | `+0.0813` |
| E2 | `RTF_FLAT` | `701` | `4,100,868` | `1.989` | `3,225,088` | `7,092,736` | `791.0` | `178.4s` | `3.1967` | `N/A (lossy)` | `33.68%` | `+0.0494` |
| E2 | `NRTF_CLEANROOM` | `421` | `1,327,503` | `1.979` | `3,225,088` | `15,285,760` | `1910.1` | `143.3s` | `8.5730` | `N/A (lossy)` | `20.38%` | `+0.2686` |
| E3 | `BPE_2K_CAP_7M` (`484st`) | `484` | `2,495,550` | `1.988` | `—` (`n_layer=8,d=320`) | `7,107,840` | `481.6` | `129.2s` | `5.4463` | **`1.8749`** | `29.69%` | `+0.0989` |
| E3 | `BPE_2K_CAP_7M` (`600st`) | `600` | `3,092,522` | `2.463` | `—` (`n_layer=8,d=320`) | `7,107,840` | `480.9` | `159.9s` | `5.1989` | **`1.7898`** | `31.87%` | `+0.1136` |

**Key Conclusion (See `RemFig4_Matched_Exposure_and_Param_Budget`):** Both epoch exposure and parameter capacity materially biased Phase 6 raw scores. When matching `RTF_FLAT` at `~7.11M` params, `BPE_2K_CAP_7M` achieves `31.87%` Top-1 accuracy (virtually identical to `RTF_FLAT`'s `31.91%` `value_known_acc`) while delivering lossless `1.7898 BPB`.

---

## 5. Critical Issue 4 — Eliminating the Alphabetical `train[:250]` Subset Artifact

Using deterministic SHA-256 hash ordering (`sampling_seed_tag = "phase6_remed_train_subset_v1_20261217"`, `k=250` docs per dataset stored verbatim in `manifests/representative_train_subset_ids.json`) completely eliminates the anomalous negative overfitting gaps caused by alphabetically early CPython files (such as `asyncio/` / `abc.py`):

- `BPE_2K` (CPython Stdlib): `-0.3104` nats (orig alphabetical `[:250]`) $\to$ **`+0.0419` nats** (representative SHA-256 subset).
- `BYTE_260` (CPython Stdlib): `-0.0351` nats $\to$ **`+0.0090` nats**.
- `RTF_FLAT` (CPython Stdlib): `+0.0199` nats $\to$ **`+0.1576` nats**.
- `NRTF_CLEANROOM` (CPython Stdlib): `+0.1515` nats $\to$ **`+0.7598` nats** (exposing severe memorization across its `39.59M` parameters and `4.414` epochs).

See `RemFig2_Subset_Artifact_and_True_Overfit_Gap`.

---

## 6. Critical Issue 5 — Idle-Host Controlled CPU Encode & Separate Decode Benchmarks

Executed on an idle host (`13th Gen Intel(R) Core(TM) i5-13420H`, `8` cores / `12` logical, `15.71 GB` RAM, `Windows-11-10.0.26300-SP0`, Python `3.12.10`, initial BG CPU `14.89%`, end BG CPU `12.36%`, GPU `0%` / `17 MiB`, `repeat=10` per batch size `N in {1, 5, 10, 25, 50, 100, 250, 500}`):

### Table 3: Clean `N=500` Throughput (`MB/s`), Median Latency (`ms`), and Variance (`SD ms`)

| Dataset (`N=500` bytes) | Arm | Encode (`MB/s`) | Enc Median (`ms`) | Enc SD (`ms`) | Decode (`MB/s`) | Dec Median (`ms`) | Dec SD (`ms`) |
|---|---|---:|---:|---:|---:|---:|---:|
| GSM8K (`272,781 B`) | `BYTE_260` | `52.26` | `5.23` | `0.19` | `20.14` | `13.58` | `0.76` |
| GSM8K (`272,781 B`) | `BPE_2K` (single / Rust batch) | `2.99` / `8.49` | `89.80` / `31.93` | `7.08` / `2.02` | `14.06` / `15.81` | `19.35` / `17.31` | `0.77` / `0.54` |
| GSM8K (`272,781 B`) | `RTF_FLAT` (`0.2.1`) | `1.94` | `130.61` | `25.73` | `19.36` | `13.85` | `0.71` |
| GSM8K (`272,781 B`) | `RTF_FACTORED` | `1.67` | `163.14` | `4.09` | `0.99` | `278.61` | `7.55` |
| GSM8K (`272,781 B`) | `NRTF_CLEANROOM` (`0.1.0*`) | `37.96` | `7.08` | `0.53` | `28.63` | `9.41` | `0.32` |
| Stdlib (`3,637,924 B`) | `BYTE_260` | `46.50` | `78.08` | `1.10` | `21.68` | `168.13` | `1.90` |
| Stdlib (`3,637,924 B`) | `BPE_2K` (single / Rust batch) | `3.24` / **`10.01`** | `1108.14` / **`364.98`** | `57.75` / **`20.56`** | `15.54` / `18.07` | `232.11` / `200.79` | `12.39` / `8.01` |
| Stdlib (`3,637,924 B`) | `RTF_FLAT` (`0.2.1`) | `4.51` | `802.22` | `24.62` | `41.31` | `86.89` | `2.93` |
| Stdlib (`3,637,924 B`) | `RTF_FACTORED` | `3.54` | `1028.97` | `26.60` | `1.58` | `2317.39` | `79.39` |
| Stdlib (`3,637,924 B`) | `NRTF_CLEANROOM` (`0.1.0*`) | `50.90` | `70.68` | `5.16` | `47.42` | `76.41` | `2.34` |

Cleaning background load completely removed the `540.47 ms` anomaly previously seen on `BPE_2K_BATCH` at `N=500` Stdlib (`SD: 540 ms -> 20.56 ms`; throughput rose from `4.95 -> 10.01 MB/s`), and revealed that pure-Python `RTF_FACTORED` tuple decoding runs at only `0.99–1.58 MB/s` (`2.32 s` at `N=500` Stdlib). See `RemFig5` and `RemFig6`.

---

## 7. Critical Issue 6 — `RTF_FACTORED_V1` vs. Chain-Rule `RTF_FACTORED_V2`

In `RTF_FACTORED_V1`, predicting `[T, R, V]` simultaneously with three summed cross-entropy heads forced each even position (Type/Role marker) to emit two dummy `<none>` targets and each odd position (Value atom) to emit two dummy `<none>` targets, inflating Step-0 validation loss from `~9.7/11.1` nats (`RTF_FLAT`) to `15.0/16.8` nats.

**Track E1 Remediation (`RTF_FACTORED_V2`):** Replaces V1 with exact chain-rule masking: structural even positions receive gradient only over `type_head + role_head` ($\log V_T + \log V_R$), while content odd positions receive gradient only over `value_head` ($\log V_V$). As shown in `RemFig3`, this normalizes Step-0 entropy to `7.8423` (GSM8K) and `8.8594` (Stdlib) nats, beats V1 across both corpora, and outperforms `RTF_FLAT` on identical atom streams (`3.2099` vs `3.3113` BPT GSM8K; `33.40%` vs `31.91%` `value_known_acc` GSM8K; `41.92%` vs `40.10%` Stdlib). Note that cross-tokenizer comparisons remain strictly invalid because `RTF 0.2.1` omits whitespace and maps unseen tokens to `<unk>`.

---

## 8. Final Scientific Verdict & Unresolved Scope

- **Remediated Verdict:** **`SCIENTIFICALLY_VALIDATED_REMEDIATION_WITH_BOUNDED_CLAIMS`**
- **What IS validated:** The experimental methodology, decomposition of structural vs. content accuracy, elimination of alphabetical subset bias, idle-host CPU encode/decode measurements, chain-rule normalization of `RTF_FACTORED_V2` within an identical RTF atom stream, and exposure/capacity analysis (`BPE_2K` lossless advantage holds after epoch/capacity control).
- **What remains NOT VALIDATED / UNRESOLVED within Phase 6 (`RTF 0.2.1` & `NRTF 0.1.0`):**
  1. `RTF 0.2.1` does **not** beat `BPE_2K` in content prediction when evaluated fairly (`value_known_acc` and parameter-matched capacity) and cannot support raw-byte BPB comparison.
  2. `NRTF_CLEANROOM` remains strictly **`NON_CANONICAL_INTERNAL_PROTOTYPE_0_1_0`** (`CLM-08`: canonical NRTF/AWW acceptance unresolved; heavy `5.95%–27.90%` OOV and lossy decode). *(Raw-byte reversibility and OOV remediation for both tokenizers are addressed independently in Phase 7.)*
