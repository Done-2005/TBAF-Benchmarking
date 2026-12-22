# Phase 10 - Chart Catalog

**Audit:** Phase 10 Comprehensive RTF/NRTF Research Audit  
**Catalog version:** 1.1 (remediated, final)  
**Date:** 2026-12-22 (initial catalog 2026-12-20; corrected after critical review 2026-12-21; final governance and manifest 2026-12-22)  
**Output root:** `<workspace>\RTF_Comparison_Charts_and_Research_Validation\PHASE10_COMPREHENSIVE_COMPARISON\`  
**Charts inventoried:** 10 (Fig01-Fig10), each with one source CSV, one 300 DPI PNG, one SVG  
**Validation status:** 10/10 PASS; 1,097 checks, 0 failed (665 evidence/derived = 606 value-vs-evidence + 59 derived consistency; 659 numeric evidence records + 6 boolean records); 376/376 plotted values match source CSVs; comparison tables 36/36 PASS  
**Environment:** Python 3.12.10; matplotlib 3.11.2; numpy 2.5.3; pandas 3.1.2; Windows 11 host. No packages installed for Phase 10.

---

## 1. Catalog conventions

### 1.1 File naming

Each chart uses `<FigNN>_<Descriptive_Name>` in three directories:

| Artifact | Directory | Example |
|---|---|---|
| Source CSV | `Source_Data/` | `Source_Data/Fig01_Master_Tokens_Per_Byte.csv` |
| 300 DPI PNG | `PNG_300DPI/` | `PNG_300DPI/Fig01_Master_Tokens_Per_Byte.png` |
| SVG | `SVG/` | `SVG/Fig01_Master_Tokens_Per_Byte.svg` |

**Documented filename-stem exceptions (three charts):** the source CSV stem differs from the PNG/SVG stem in capitalization or wording for Fig05, Fig07 and Fig08. The legacy source CSV names were retained for traceability; the validator maps each explicitly to its PNG/SVG stem.

| Chart | Source CSV stem | PNG/SVG stem | Difference |
|---|---|---|---|
| Fig05 | `Fig05_Losslessness_OOV_Comparison` | `Fig05_Losslessness_And_OOV_Comparison` | CSV omits `_And` |
| Fig07 | `Fig07_Phase7_to_Phase8_Improvements` | `Fig07_Phase7_To_Phase8_Improvements` | CSV uses lowercase `to`; PNG/SVG use `To` |
| Fig08 | `Fig08_LM_BPB_and_Parameter_Budget` | `Fig08_LM_BPB_And_Parameter_Budget` | CSV uses lowercase `and`; PNG/SVG use `And` |

All other charts use the identical stem in all three directories. All paths in this catalog are relative to the output root unless stated otherwise.

### 1.2 Visual and provenance standards

- **Publication design:** consistent serif/sans typography, colorblind-friendly palette, clear panel letters, units on every quantitative axis, legends where needed, title + subtitle + reading notes + source footer.
- **Axes:** quantitative bar charts start at zero; no truncated y-axes. Fig03 Panel B uses a full linear 0-54 MB/s range for the 46.50 MB/s P6 BYTE bar.
- **Phase encoding:**
  - P6 reference baselines are visually distinguished (e.g. hatched/hollow in Fig02/Fig08; separate panel in Fig03/Fig04).
  - P7 and P8 measured runs are solid and explicitly phase-labelled.
  - Lossy legacy/diagnostic arms are isolated in separately labelled panels or excluded from lossless charts.
- **NRTF labelling:** `NRTF*` always means `NON_CANONICAL_INTERNAL_PROTOTYPE` (`0.2.0*` = P7 version; `0.3.0*` = P8 version; `0.1.0*` = P7 lossy legacy where shown). Canonical rights/canonical acceptance = `NOT_VALIDATED` (G14 PARTIAL).
- **Missing values:** `NOT MEASURED` or `NOT_COMPARABLE` is displayed; no missing BPB, accuracy or throughput value is imputed or plotted as zero.
- **No combined score:** no chart computes a composite score across dimensions.
- **Plot integrity:** every plotted value is logged to `Validation/plotted_values.json` (376 events) and independently verified against its source CSV cell.
- **Provenance:** each chart footer names its Phase 10 source CSV and underlying P6/P7/P8 evidence files.

### 1.3 Label glossary

| Label | Meaning |
|---|---|
| `P6 ref` / `P6 reference` | Phase 6 result carried into this comparison; **not** a Phase 8 joint run |
| `P7` / `P8` | Measured in that phase |
| `NRTF*` | Non-canonical internal NRTF prototype |
| `RTF 0.3.0 exact`, `NRTF 0.2.0* exact` | P7 exact lossless versions (re-benchmarked in P8 where stated) |
| `RTF 0.4.0 exact`, `NRTF 0.3.0* exact` | P8 exact lossless versions |
| `RTF 0.4.0 struct_bf` | P8 lossy structural-backoff diagnostic; not a candidate |
| `NOT MEASURED` | No evidence exists; no imputation |
| `NOT_COMPARABLE` / `NOT_COMPARABLE_LOSSY` | Metric is undefined or invalid for the arm's lossy representation |
| `DEF-P7-01` | Historical P7 JSON mislabel of NRTF runs as RTF canonical status; raw file untouched, annotated in Phase 10 |

### 1.4 Chart index

| ID | Stem (PNG/SVG; source CSV exceptions in §1.1) | Primary question answered | Source CSV rows | Validation |
|---|---|---|---:|---|
| Fig01 | `Fig01_Master_Tokens_Per_Byte` | Lossless token density across 3 datasets | 18 | PASS |
| Fig02 | `Fig02_Master_BPB_Comparison` | Master BPB comparison 6 arms x 3 datasets | 18 | PASS |
| Fig03 | `Fig03_Encode_Throughput_Comparison` | Lossless encode throughput | 15 | PASS |
| Fig04 | `Fig04_Decode_Throughput_Comparison` | Lossless decode throughput (plus separate lossy legacy panel) | 21 | PASS |
| Fig05 | `Fig05_Losslessness_And_OOV_Comparison` | Reconstruction, OOV, fallback and adversarial context | 21 | PASS |
| Fig06 | `Fig06_Phase6_Matched_Budget_Comparison` | P6 steps/total-parameter-matched contrast (architecture NOT matched) and equal-epoch context | 4 | PASS |
| Fig07 | `Fig07_Phase7_To_Phase8_Improvements` | P7 -> P8 paired improvements | 30 | PASS |
| Fig08 | `Fig08_LM_BPB_And_Parameter_Budget` | BPB alongside parameter and exposure budgets | 13 | PASS |
| Fig09 | `Fig09_Structural_Tag_Inflation` | Structural-tag inflation of RTF accuracy | 22 | PASS |
| Fig10 | `Fig10_Tokenizer_Tradeoff_Dashboard` | Overall trade-off dashboard (no combined score) | 6 | PASS |

---

## 2. Fig01 - Master Tokens per UTF-8 Byte

| Field | Detail |
|---|---|
| Stem | `Fig01_Master_Tokens_Per_Byte` |
| Title | "Lossless Tokenization Efficiency: Tokens per UTF-8 Byte (Phase 6-8 Evidence)" |
| PNG | `PNG_300DPI/Fig01_Master_Tokens_Per_Byte.png` (5274 x 2697 px, 300 DPI) |
| SVG | `SVG/Fig01_Master_Tokens_Per_Byte.svg` |
| Source CSV | `Source_Data/Fig01_Master_Tokens_Per_Byte.csv` (18 rows, 14 columns) |
| Question answered | How many tokens per raw UTF-8 byte do lossless BYTE, BPE, RTF and NRTF produce on GSM8K, CPython Stdlib and MBPP? |

**Panels and encoding:** 3 dataset panels (GSM8K, CPython Stdlib, MBPP). Six lossless arms per panel: P6 BYTE_260, P6 BPE_2K, P7 RTF 0.3.0, P8 RTF 0.4.0, P7 NRTF 0.2.0*, P8 NRTF 0.3.0*. Bars start at zero; y-axis "Tokens per UTF-8 byte (lower is better)".

**Source columns:** `chart_id, dataset, dataset_label, arm_id, architecture, version_label, phase, provenance_status, lossless_status, vocab_size, tokens_per_byte, unit, source_ref, notes`.

**Key values (tokens/byte):**

| Dataset | BYTE | BPE | RTF 0.3.0 | RTF 0.4.0 | NRTF 0.2.0* | NRTF 0.3.0* |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1.003616 | 0.346358 | 0.975265 | 0.972100 | 0.509787 | 0.509800 |
| CPython Stdlib | 1.000275 | 0.330037 | 1.126794 | 0.697500 | 0.510755 | 0.404700 |
| MBPP | 1.004285 | 0.411834 | 1.258495 | 1.222700 | 0.703233 | 0.626000 |

**Provenance labels visible:** P6 BYTE/BPE labelled "P6 reference baseline carried forward"; P6 lossy RTF_FLAT/NRTF_CLEANROOM excluded; P7/P8 exact arms labelled; NRTF* non-canonical footnote; "Test split"; "Lossless tokenizers only".

**Missing values:** none in the lossless scope; lossy P6 arms deliberately absent and explained in footer.

**Evidence sources:** P6 Fig1 source CSV; P7 intrinsic CSVs; P8 benchmark CSV.

**Validation:** PASS — 18 plotted entries; 36 checks (36 value-vs-evidence + 0 derived consistency); structure, units, labels, provenance and PNG/SVG checks all pass.

**Relationship to existing charts:** Supplements/replaces the token-density panel of `ToycStyle_Fig09` and extends earlier `CompFig01`/`CompFig05` to a lossless-only, all-phase, all-dataset view. Does not modify them.

---

## 3. Fig02 - Master BPB Comparison

| Field | Detail |
|---|---|
| Stem | `Fig02_Master_BPB_Comparison` |
| Title | "Master Language-Model BPB Comparison (Phase 6 Reference, Phase 7 Measured, Phase 8 Measured)" |
| PNG | `PNG_300DPI/Fig02_Master_BPB_Comparison.png` (6921 x 3395 px, 300 DPI) |
| SVG | `SVG/Fig02_Master_BPB_Comparison.svg` |
| Source CSV | `Source_Data/Fig02_Master_BPB_Comparison.csv` (18 rows, 19 columns) |
| Question answered | What test-split BPB has been measured for each lossless arm on each dataset, with what parameters, exposure, precision and provenance? |

**Panels and encoding:** 3 dataset panels (GSM8K, CPython Stdlib, MBPP) with 6 arms each (BYTE_260, BPE_2K, RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*). Solid bars = P7/P8 measured lossless runs; hatched bars with distinct visual ID = P6 reference baselines carried into comparison (not P8 joint reruns). `NOT MEASURED` cells are labelled and not drawn as bars. Error bars = +/-1 SD across seeds (P6 n=5; P7/P8 n=3). Per-bar annotations include params, epochs, n/phase. Y-axis "Bits per byte (lower is better)". 10 MEASURED cells, 8 NOT_MEASURED cells.

**Mandatory warning (verbatim in image/SVG and validated):**

> "These measurements are not a fully matched-budget, equal-exposure comparison. Numerical ranking does not establish tokenizer superiority."

**Source columns (19):** `chart_id, dataset, dataset_label, arm_id, architecture, version_label, phase, provenance_type, phase_provenance, n_seeds, bpb_mean, bpb_sd, bpb_status, total_params, train_corpus_epochs, value_known_acc_test_pct, value_known_acc_sd_pct, source_ref, notes`.

**Measured headline cells (BPB mean +/- SD):**

| Dataset | Arm | BPB | n | Params | Epochs |
|---|---|---|---:|---:|---:|
| GSM8K | BYTE_260 | 2.921323 +/- 0.022465 | 5 | 3,291,648 | 1.082795 |
| GSM8K | BPE_2K | 1.902400 +/- 0.003501 | 5 | 3,749,376 | 2.465242 |
| GSM8K | RTF 0.3.0 | 2.091374 +/- 0.008239 | 3 | 6,296,064 | 1.153130 |
| GSM8K | NRTF 0.2.0* | 1.967931 +/- 0.010685 | 3 | 5,322,240 | 1.931425 |
| CPython | BYTE_260 | 2.879387 +/- 0.003668 | 5 | 3,291,648 | 0.552406 |
| CPython | BPE_2K | 1.925544 +/- 0.004347 | 5 | 3,749,376 | 1.619465 |
| CPython | RTF 0.3.0 | 2.759202 +/- 0.005075 | 3 | 10,810,112 | 0.566847 |
| CPython | RTF 0.4.0 | 2.019259 +/- 0.010799 | 3 | 13,080,064 | 0.880405 |
| CPython | NRTF 0.2.0* | 1.989803 +/- 0.006563 | 3 | 5,322,240 | 1.141558 |
| CPython | NRTF 0.3.0* | 1.801012 +/- 0.004315 | 3 | 5,322,240 | 1.380747 |

Not measured: P8 GSM8K RTF 0.4.0 and NRTF 0.3.0*; all six MBPP cells.

**Provenance labels visible:** P6 reference vs P7/P8 measured; P7 NRTF DEF-P7-01 annotation; NRTF non-canonical rights NOT_VALIDATED; absent evidence is not zero; split = test.

**Missing values:** 8 explicit `NOT MEASURED`; no imputation.

**Evidence sources:** P6 `remediated_50run_eval.json`; P7 `phase7_lm_runs.json`; P8 `phase8_lm_bounded_runs.json`.

**Validation:** PASS — 20 plotted entries; 70 checks (70 value-vs-evidence + 0 derived consistency); exact warning present true; NOT MEASURED visibility check passes. BPB protocol disclosure (256-token chunks, first token of each chunk unscored, all raw bytes in denominator) is present in the chart footnote/reading notes (the source CSV carries the plotted values and numeric fields, not the warning or protocol text).

**Relationship to existing charts:** Replaces the BPB panel of `ToycStyle_Fig09` and earlier `CompFig09`/`P8Fig3` for audit purposes; adds all-dataset coverage, explicit provenance, params/epochs and the required warning. Historical charts untouched.

---

## 4. Fig03 - Encoding Throughput Comparison

| Field | Detail |
|---|---|
| Stem | `Fig03_Encode_Throughput_Comparison` |
| Title | "Encoding Throughput (Lossless Arms Only): Controlled Phase 8 Benchmark and Phase 6 Reference Condition" |
| PNG | `PNG_300DPI/Fig03_Encode_Throughput_Comparison.png` (5262 x 3226 px, 300 DPI) |
| SVG | `SVG/Fig03_Encode_Throughput_Comparison.svg` |
| Source CSV | `Source_Data/Fig03_Encode_Throughput_Comparison.csv` (15 rows, 19 columns) |
| Question answered | How fast do lossless tokenizers encode on the controlled P8 harness, and what does the separate P6 reference condition show? |

**Panels and encoding:**

- **Panel A - P8 controlled lossless encode:** 3 datasets x 4 exact arms (RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*) = 12 rows. Idle host, whole test split, repeat=5, raw encode, 100% byte-exact arms only. Error bars = SD. Y-axis starts at zero, "Encode throughput (MB/s, higher is better)".
- **Panel B - P6 lossless reference:** CPython Stdlib only, N=500-doc batch (3,637,924 bytes), repeat=10, different harness/corpus slice. BYTE_260 and BPE_2K (single-loop + Rust batch). Y-axis full linear 0-54 MB/s to keep the 46.50 MB/s BYTE bar visible without truncation.

**Source columns:** `chart_id, panel, condition, dataset, dataset_label, arm_id, architecture, version_label, phase, lossless_status, decode_mode, metric, value, sd_value, unit, n_docs, repeats, source_ref, notes`.

**Key values:** Panel A encode MB/s — RTF 0.3.0 1.73 / 2.66 / 1.76 (GSM8K/CPython/MBPP); RTF 0.4.0 2.60 / 5.23 / 2.84; NRTF 0.2.0* 8.17 / 9.62 / 7.37; NRTF 0.3.0* 8.67 / 12.28 / 9.22. Panel B CPython — BYTE_260 46.500781; BPE_2K single 3.241493; BPE_2K Rust batch 10.005277.

**Excluded/labelled:** lossy P6 RTF_FLAT/RTF_FACTORED/NRTF_CLEANROOM and P8 lossy arms excluded (0% byte-exact). P7 original encode timings are a different condition and not mixed.

**Missing values:** P6 arms and P8 arms occupy separate panels; no imputation.

**Evidence sources:** P8 `PHASE8_BENCHMARK_RESULTS.csv`; P6 `remediated_cpu_scaling.csv`.

**Validation:** PASS — 27 plotted entries; 27 checks (27 value-vs-evidence + 0 derived consistency); includes full-axis check for Panel B.

**Relationship to existing charts:** Extends `P8Fig1`, `RemFig5`, `CompFig02` with lossless-only controlled panels and explicit harness separation.

---

## 5. Fig04 - Decoding Throughput Comparison

| Field | Detail |
|---|---|
| Stem | `Fig04_Decode_Throughput_Comparison` |
| Title | "Decoding Throughput: Controlled Lossless Primary Panels vs Separately Labeled Historical Lossy Legacy Panel" |
| PNG | `PNG_300DPI/Fig04_Decode_Throughput_Comparison.png` (5321 x 4342 px, 300 DPI) |
| SVG | `SVG/Fig04_Decode_Throughput_Comparison.svg` |
| Source CSV | `Source_Data/Fig04_Decode_Throughput_Comparison.csv` (21 rows, 19 columns) |
| Question answered | How fast do the exact arms decode, and how do historical lossy legacy decodes compare without contaminating the lossless ranking? |

**Panels and encoding:**

- **Panel A - P8 controlled lossless decode:** 3 datasets x 4 exact arms = 12 rows; `raw_byte_decode`, repeat=5, SHA-256 verified; error bars SD; y-axis from zero.
- **Panel B - P6 lossless reference (CPython Stdlib):** BYTE_260 + BPE_2K single + BPE_2K batch = 3 rows; N=500-doc batch, repeat=10, different harness/corpus slice.
- **Panel C - P8 historical lossy legacy:** 3 datasets x (RTF 0.2.1, NRTF 0.1.0*) = 6 rows; `legacy_string_or_sym_decode`, 0% byte-exact, explicitly marked `[LOSSY legacy; not comparable]` and "do not compare to Panels A-B".

**Source columns:** same schema as Fig03.

**Key values:** Panel A decode MB/s — RTF 0.3.0 4.26 / 4.18 / 3.87; RTF 0.4.0 8.87 / 12.73 / 7.54; NRTF 0.2.0* 6.24 / 5.61 / 4.22; NRTF 0.3.0* 16.41 / 22.28 / 14.61 (GSM8K/CPython/MBPP). Panel B CPython — BYTE 21.676878; BPE single 15.543638; BPE batch 18.069497. Panel C lossy legacy CPython — RTF 0.2.1 54.71; NRTF 0.1.0* 41.57; GSM8K 22.32 / 26.67; MBPP 25.66 / 37.07.

**Missing values:** none within each panel's defined scope; cross-panel non-comparability labelled.

**Evidence sources:** P8 `PHASE8_BENCHMARK_RESULTS.csv`; P6 `remediated_cpu_scaling.csv`.

**Validation:** PASS — 33 plotted entries; 39 checks (39 value-vs-evidence + 0 derived consistency).

**Relationship to existing charts:** Replaces `CompFig02`/`CompFig06` historical lossy/exact mixtures with explicit panel separation.

---

## 6. Fig05 - Losslessness, OOV, Fallback and Adversarial Context

| Field | Detail |
|---|---|
| Stem | `Fig05_Losslessness_And_OOV_Comparison` |
| Title | "Losslessness and OOV: Byte-Exact Reconstruction, UNK Rates, Byte-Fallback Share and Adversarial Validation" |
| PNG | `PNG_300DPI/Fig05_Losslessness_And_OOV_Comparison.png` (5732 x 3942 px, 300 DPI) |
| SVG | `SVG/Fig05_Losslessness_And_OOV_Comparison.svg` |
| Source CSV | `Source_Data/Fig05_Losslessness_OOV_Comparison.csv` (21 rows, 20 columns; CSV stem omits `_And` — see §1.1) |
| Question answered | Which arms reconstruct source bytes exactly, what are their OOV/UNK and byte-fallback rates, and what adversarial evidence exists? |

**Panels and encoding:** 3 datasets x 7 arms (21 rows), all from the P8 benchmark:
RTF 0.2.1 (legacy lossy), RTF 0.3.0 exact, RTF 0.4.0 exact, RTF 0.4.0 struct_bf (lossy diagnostic), NRTF 0.1.0* (legacy lossy), NRTF 0.2.0* exact, NRTF 0.3.0* exact.

- **Panels A-C (exact reconstruction):** % documents with byte-exact SHA-256 parity, 3 dataset panels (1,319 / 179 / 257 docs tested). Exact arms 100%; lossy arms 0%.
- **Panel D (OOV rate):** % test tokens, with exact arms at 0% and legacy lossy arms nonzero.
- **Panel E (fallback rate):** % test tokens; shows exact arms achieve 0% OOV via UTF-8 byte fallback, with fallback higher for NRTF (8.69-24.28%) and MBPP.
- **Adversarial annotation:** separate TBAF_FINAL_TECHNICAL_AUDIT_001 provenance — 13/13 adversarial inputs reconstructed byte-exact (100%) for audited versions RTF 0.3.0/0.4.0/0.4.1 and NRTF 0.2.0*/0.3.0*/0.3.1* (internal prototypes). This is a report-level annotation, not a row in the 21-row CSV.

**Source columns:** `chart_id, dataset, dataset_label, track, arm_id, p8_arm, architecture, version_label, phase, lossless_status, docs_tested, exact_byte_sha256_hits, exact_byte_pct, oov_unk_count, oov_pct, fallback_token_count, fallback_pct, decode_mode, source_ref, notes`.

**Key values:** exact arms 100% SHA-256 hits, 0% OOV. Fallback % (GSM8K/CPython/MBPP): RTF 0.3.0 4.03/31.54/15.94; RTF 0.4.0 3.73/4.73/13.21; RTF struct_bf 5.97/5.92/17.23; NRTF 0.2.0* 8.68/29.98/34.49; NRTF 0.3.0* 8.69/17.09/24.28. Legacy lossy OOV: RTF 0.2.1 0.8272/3.6880/5.2409; NRTF 0.1.0* 5.9509/16.6439/27.8962.

**Missing values:** no missing cells; legacy lossy arms have 0 fallback but nonzero OOV, explained in the panel note.

**Evidence sources:** P8 `PHASE8_RECONSTRUCTION_RESULTS.csv`, `PHASE8_OOV_RESULTS.csv`, `PHASE8_BENCHMARK_RESULTS.csv`; separate technical audit for adversarial annotation.

**Validation:** PASS — 105 plotted entries; 152 checks (151 value-vs-evidence + 1 derived consistency).

**Relationship to existing charts:** Extends `P8Fig2`, `CompFig04`, `CompFig08`, `CompFig11` with one unified exact/OOV/fallback panel and explicit lossless flags. Note: P6 Fig2 OOV values differ slightly for legacy arms because of phase; Fig05 uses P8 benchmark values.

---

## 7. Fig06 - Phase 6 Steps-Matched / Total-Parameter-Matched Contrast (Legacy Stem Retained)

| Field | Detail |
|---|---|
| Stem | `Fig06_Phase6_Matched_Budget_Comparison` (legacy filename stem retained for traceability; qualifier banner in figure and CSV metadata) |
| Title | "Phase 6 Steps-Matched / Total-Parameter-Matched Contrast (ARCHITECTURE NOT MATCHED): BPE_2K_CAP_7M vs RTF_FLAT (GSM8K, test split)" |
| PNG | `PNG_300DPI/Fig06_Phase6_Matched_Budget_Comparison.png` (8073 x 2938 px, 300 DPI) |
| SVG | `SVG/Fig06_Phase6_Matched_Budget_Comparison.svg` |
| Source CSV | `Source_Data/Fig06_Phase6_Matched_Budget_Comparison.csv` (4 rows, 22 columns) |
| Question answered | What happens to the BPE-vs-RTF_FLAT comparison when steps (600) and total parameters (~7.1M) are matched but architecture is NOT matched, and what is the equal-epoch context? |

**Panels and encoding:**

- **Panel A - Primary steps-matched / total-parameter-matched contrast (600 steps, ~7.1M total params, GSM8K; ARCHITECTURE NOT MATCHED):** BPE_2K_CAP_7M n=3 vs RTF_FLAT n=5. Value-known content accuracy 31.870670% +/- 0.255982 vs 31.914166% +/- 0.299757 (near tie; no formal equivalence test; denominators 249,841/251,156 vs 201,226/411,528). Total parameters matched only: E3 widened backbone (shared core 6,452,480 vs 3,225,088; embedding/untied head 655,360 vs 3,867,648); exposure differs (2.463125 vs 1.701995 epochs).
- **Panel B - Equal-epoch context (~2.0 epochs; schedule differs; NOT the primary bars):** BPE_CAP 484 steps 29.694219% vs RTF_FLAT E2 701 steps 33.677557%; explicit note not to substitute E2 RTF (33.68%) for the 600-step RTF row (31.91%); optimizer steps/warmup schedules differ.
- **Panel C - BPB comparability at total-parameter match:** BPE_CAP lossless BPB 1.789767 +/- 0.005968; RTF_FLAT BPB `NOT_COMPARABLE_LOSSY` (lossy). No BPB imputed.

**Source columns (22):** `chart_id, panel, dataset, dataset_label, arm_id, architecture, version_label, phase, steps, n_seeds, total_params, train_corpus_epochs, value_known_acc_pct, value_known_acc_sd_pct, bpb_mean, bpb_sd, bpb_status, overall_top1_acc_pct, structural_top1_acc_pct, source_ref, matched_budget_qualifier, notes`.

**Key values:** params 7,107,840 vs 7,092,736 (total-parameter match; architecture NOT matched); steps 600 vs 600; epochs 2.463125 vs 1.701995; value-known 31.870670% vs 31.914166%; RTF overall top-1 57.385743% (structurally inflated; structural share 49.953831%). Value-known accuracy is a tokenization-dependent descriptive content-position accuracy, not a general fairness anchor.

**Missing values:** RTF BPB blank / `NOT_COMPARABLE_LOSSY` (lossy RTF 0.2.1; no byte-exact BPB).

**Evidence sources:** P6 remediation JSON/CSV (`E3 600/484`, `E2 701`, `remediated_50run_eval.json`).

**Validation:** PASS — 10 plotted entries; 24 checks (23 value-vs-evidence + 1 derived consistency).

**Relationship to existing charts:** Refines `RemFig4` by separating the primary 600-step total-parameter-matched contrast from the E2 equal-epoch context, adding an explicit BPB comparability panel, and making the E2 substitution trap visible. The legacy filename stem `Matched_Budget` is retained for traceability only; the figure's qualifier banner and CSV metadata state that architecture is NOT matched. RemFig4 untouched.

---

## 8. Fig07 - Phase 7 to Phase 8 Improvements

| Field | Detail |
|---|---|
| Stem | `Fig07_Phase7_To_Phase8_Improvements` (PNG/SVG; source CSV uses lowercase `to` — see §1.1) |
| Title | "Phase 7 Version to Phase 8 Version: Paired Lossless Improvement Summary (RTF and NRTF Separately)" |
| PNG | `PNG_300DPI/Fig07_Phase7_To_Phase8_Improvements.png` (5824 x 4562 px, 300 DPI) |
| SVG | `SVG/Fig07_Phase7_To_Phase8_Improvements.svg` |
| Source CSV | `Source_Data/Fig07_Phase7_to_Phase8_Improvements.csv` (30 rows, 20 columns; CSV uses lowercase `to` while PNG/SVG use `To` — see §1.1) |
| Question answered | How much did RTF 0.3.0 -> 0.4.0 and NRTF 0.2.0* -> 0.3.0* improve between the P7 version and P8 version under one controlled P8 benchmark? |

**Panels and encoding:** 10 metric panels + 2 summary panels:
- A1 RTF tokens/byte, A2 RTF encode, A3 RTF decode; B1 NRTF tokens/byte, B2 NRTF encode, B3 NRTF decode. Each panel has 3 dataset groups (GSM8K/CPython/MBPP) with paired P7-version vs P8-version bars; label = % change, green = improvement.
- C Losslessness (byte-exact SHA-256 parity): 100% -> 100% for all exact pairs, 0.0 pp change.
- D OOV rate: 0% -> 0% for all exact pairs, with note that zero OOV is achieved via UTF-8 byte fallback.

**Source columns:** `chart_id, architecture, dataset, dataset_label, metric, unit, direction_better, phase7_arm_id, phase7_version_label, phase8_arm_id, phase8_version_label, phase7_value, phase8_value, delta_abs, pct_change, phase7_sd, phase8_sd, condition, source_ref, notes`.

**Condition:** `P8 idle-host benchmark (repeat=5) for both versions; exact lossless arms only`. Both P7-version and P8-version values are P8 re-benchmarks; P7 original timings under a different condition are not mixed.

**Key percentages (GSM8K / CPython / MBPP):**

| Metric | RTF 0.3.0 -> 0.4.0 | NRTF 0.2.0* -> 0.3.0* |
|---|---:|---:|
| tokens/byte | -0.328% / -38.099% / -2.845% | 0.000% / -20.771% / -10.978% |
| encode MB/s | +50.289% / +96.617% / +61.364% | +6.120% / +27.651% / +25.102% |
| decode MB/s | +108.216% / +204.545% / +94.832% | +162.981% / +297.148% / +246.209% |

**Missing values:** none; all 30 cells measured under the same P8 condition.

**Evidence sources:** P8 `PHASE8_BENCHMARK_RESULTS.csv` (P7-version re-benchmark rows and P8-version rows).

**Validation:** PASS — 60 plotted entries; 138 checks (84 value-vs-evidence + 54 derived consistency); all deltas and percentages recomputed.

**Relationship to existing charts:** Replaces the mixed improvement/regression summary of `CompFig12` for lossless version-to-version improvements without mixing lossy trade-off bars. Values match CompFig12 where they overlap (e.g. RTF decode +204.55%, NRTF decode +297.15%).

---

## 9. Fig08 - LM BPB and Parameter Budget

| Field | Detail |
|---|---|
| Stem | `Fig08_LM_BPB_And_Parameter_Budget` (PNG/SVG; source CSV uses lowercase `and` — see §1.1) |
| Title | "Language-Model BPB and Parameter Budget: BPB Alongside Parameters and Training Exposure" |
| PNG | `PNG_300DPI/Fig08_LM_BPB_And_Parameter_Budget.png` (7621 x 2929 px, 300 DPI) |
| SVG | `SVG/Fig08_LM_BPB_And_Parameter_Budget.svg` |
| Source CSV | `Source_Data/Fig08_LM_BPB_and_Parameter_Budget.csv` (13 rows, 19 columns; CSV uses lowercase `and` while PNG/SVG use `And` — see §1.1) |
| Question answered | How does BPB relate to parameter count and training exposure across the measured LM arms, and where is evidence missing? |

**Panels and encoding:**

- **Panel A (GSM8K test BPB):** measured bars for P6 BYTE/BPE (hatched P6 refs), P6 BPE_2K_CAP_7M control, P7 RTF 0.3.0 and NRTF 0.2.0*; explicit text "P8 RTF 0.4.0 / NRTF 0.3.0* on GSM8K: NOT MEASURED (P8 LM check = CPython only)".
- **Panel B (CPython test BPB):** measured bars for P6 BYTE/BPE (hatched refs), P7 RTF 0.3.0 and NRTF 0.2.0*, P8 RTF 0.4.0 and NRTF 0.3.0*.
- **Panel C (BPB vs parameter budget, all measured arms):** scatter of test BPB vs total trainable LM parameters (millions); GSM8K = circles, CPython = squares; P6 refs hollow markers; annotated with params/epochs.
- **Reading notes:** explicit "NOT a controlled tokenizer-only comparison: tokenizers, phases, parameter budgets, exposures and dataset coverage differ. Numerical ordering does not establish tokenizer superiority." Confounders listed (e.g. CPython epochs 0.55-1.38; GSM8K 1.08-2.47). P8 GSM8K/MBPP LM NOT MEASURED. BPB protocol disclosed: 256-token non-overlapping chunks, first token of each chunk never scored, denominator = all raw test bytes (BPB over scored tokens against raw test bytes, not complete raw-stream likelihood). E3 note: total-parameter-matched only, NOT architecture-matched (widened backbone shared core 6,452,480 vs 3,225,088; embedding/head 655,360 vs 3,867,648).

**Source columns:** `chart_id, dataset, dataset_label, arm_id, architecture, version_label, phase, phase_role, n_seeds, status, test_bpb_mean, test_bpb_sd, total_params, train_corpus_epochs, value_known_acc_test_pct, value_known_acc_sd_pct, overall_top1_acc_pct, source_ref, notes`.

**Rows (13):** 11 MEASURED + 2 NOT_MEASURED (P8 GSM8K RTF 0.4.0 and NRTF 0.3.0*). MBPP absent by design (no LM run).

**Evidence sources:** P6 `remediated_50run_eval.json` and `PHASE6_REMEDIATION_RESULTS.json` (E3); P7 `phase7_lm_runs.json`; P8 `phase8_lm_bounded_runs.json`.

**Validation:** PASS — 33 plotted entries; 88 checks (88 value-vs-evidence + 0 derived consistency).

**Relationship to existing charts:** Extends the BPB-vs-params view of `RemFig4` Panel B and `ToycStyle_Fig09` left panel with proper confounder annotations and explicit missing P8 GSM8K rows. Does not replace them.

---

## 10. Fig09 - Structural-Tag Inflation

| Field | Detail |
|---|---|
| Stem | `Fig09_Structural_Tag_Inflation` |
| Title | "Structural-Tag Inflation of RTF Overall Accuracy: Position Composition and Accuracy Interpretation" |
| PNG | `PNG_300DPI/Fig09_Structural_Tag_Inflation.png` (8008 x 3638 px, 300 DPI) |
| SVG | `SVG/Fig09_Structural_Tag_Inflation.svg` |
| Source CSV | `Source_Data/Fig09_Structural_Tag_Inflation.csv` (22 rows, 11 columns) |
| Question answered | Why is RTF_FLAT overall top-1 accuracy not comparable to BYTE/BPE overall accuracy, and what does the tokenization-dependent descriptive value-known content-position accuracy show? |

**Panels and encoding:** 4 panels, Phase 6 data:

- **A. RTF_FLAT position composition - GSM8K:** structural 49.953831%, value-known 48.897280%, other/UNK/EOS 1.148889%.
- **B. RTF_FLAT position composition - CPython:** structural 50.155671%, value-known 46.120116%, other/UNK/EOS 3.724213%.
- **C. Accuracy decomposition - GSM8K:** RTF_FLAT overall / structural / value-known accuracy, with BYTE_260 and BPE_2K value-known accuracy for content comparison.
- **D. Accuracy decomposition - CPython:** same for CPython.
- **Annotation panel data (CSV `v2_annotation`):** RTF_FACTORED_V2 (E1, n=3) GSM8K overall 58.48%, structural 83.74%, value-known 33.40%; CPython overall 57.33%, structural 75.77%, value-known 41.92%; shown as a robustness check that the pattern persists after factored chain-rule correction.

**Source columns:** `chart_id, panel, dataset, dataset_label, arm, metric, value_pct, unit, definition, source_ref, notes`.

**Metrics in CSV:** `structural_T_R_share_pct`, `value_known_share_pct`, `other_unk_eos_share_pct`, `overall_top1_acc_pct`, `structural_top1_acc_pct`, `value_known_acc_pct`.

**Key values:** RTF_FLAT structural share 49.953831% GSM8K / 50.155671% CPython; structural top-1 83.003590% / 74.132845%; overall 57.385743% / 55.673781%; value-known 31.914166% / 40.095205%. Byte/BPE value-known accuracy: BYTE 40.158516% / 45.909881%; BPE 28.842504% / 26.113726%. (BYTE/BPE overall accuracy is not part of the Fig09 CSV; it appears in RemFig1 and the Phase 6 analysis.)

**Provenance labels:** P6 re-evaluated original RTF_FLAT 0.2.1 checkpoints, n=5, test split; E1 V2 n=3; explicit visual caveat that value-known content accuracy is a tokenization-dependent descriptive content-position accuracy, **NOT a general fairness anchor**, with differing target counts/denominators (GSM8K: RTF_FLAT 201,226 of 411,528 scored tokens; BYTE_260 727,372 of 728,686; BPE_2K 249,841 of 251,156). Lossy RTF status is visible in panel titles ("lossy RTF 0.2.1").

**Missing values:** no missing cells; non-structural arms have structural share 0% / N/A.

**Scope note:** Fig09 is P6 + E1 V2 only. P7/P8 structural decomposition values quoted in the reports come from raw P7/P8 JSON and are not plotted in Fig09.

**Evidence sources:** P6 `results/remediated_50run_eval.json` (RTF_FLAT/BYTE/BPE, n=5); P6 `PHASE6_REMEDIATION_RESULTS.json` (E1 V2, n=3).

**Validation:** PASS — 22 plotted entries; 24 checks (22 value-vs-evidence + 2 derived consistency).

**Relationship to existing charts:** Quantitative successor to `RemFig1` (P6 structural vs content accuracy) with explicit percent units, position composition, and E1 V2 robustness annotation. RemFig1 untouched.

---

## 11. Fig10 - Tokenizer Trade-off Dashboard

| Field | Detail |
|---|---|
| Stem | `Fig10_Tokenizer_Tradeoff_Dashboard` |
| Title | "Tokenizer Trade-off Dashboard: Evidence Across Efficiency, Losslessness, Throughput, LM BPB, Accuracy, Limits and Governance" |
| PNG | `PNG_300DPI/Fig10_Tokenizer_Tradeoff_Dashboard.png` (6090 x 3645 px, 300 DPI) |
| SVG | `SVG/Fig10_Tokenizer_Tradeoff_Dashboard.svg` |
| Source CSV | `Source_Data/Fig10_Tokenizer_Tradeoff_Dashboard.csv` (6 rows, 26 columns) |
| Question answered | What is the multidimensional trade-off across tokenizer arms without inventing a composite score? |

**Panels and encoding:** A six-row comparison table/dashboard with columns for:

- arm / phase / governance status;
- CPython tokens per byte, lossless %, P8 controlled encode/decode MB/s (with `NOT MEASURED` notes for P6 arms), separate P6 reference encode/decode MB/s columns (with notes);
- CPython BPB mean/SD, value-known accuracy mean/SD, LM params, epochs, train seconds, peak VRAM note;
- source references and notes.

**Rows (6 arms):** BYTE_260, BPE_2K, RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*.

**Governance labels:** BYTE/BPE `P6 lossless reference baseline (not RTF/NRTF)`; RTF 0.3.0 `P7 improved candidate`; RTF 0.4.0 `P8 validated engineering candidate; canonical RTF 0.2.1 preserved untouched`; NRTF 0.2.0* `NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0; canonical rights NOT_VALIDATED (DEF-P7-01 label corrected in Phase 10 presentation)`; NRTF 0.3.0* `NON_CANONICAL_INTERNAL_PROTOTYPE_0_3_0; canonical rights NOT_VALIDATED (G14 PARTIAL)`.

**Mandatory design statement in image:** "NO COMBINED / COMPOSITE SCORE IS COMPUTED. Trade-offs are application-dependent; P6 reference throughput and P8 controlled throughput use different harnesses and must not be ranked against each other." Plus coverage and governance notes.

**Source columns:** `chart_id, arm_id, architecture, version_label, phase, governance_status, tokens_per_byte_cpython, lossless_pct, encode_p8_controlled_mb_s, encode_p8_note, encode_p6_ref_mb_s, encode_p6_ref_note, decode_p8_controlled_mb_s, decode_p8_note, decode_p6_ref_mb_s, decode_p6_ref_note, bpb_cpython_mean, bpb_cpython_sd, value_known_acc_cpython_test_pct, value_known_acc_sd_pct, lm_params_total, lm_epochs_cpython, lm_train_seconds_cpython, peak_vram_mb_note, source_refs, notes`.

**Missing values:** P6 arms have `NOT MEASURED in P8` in P8 columns; P7/P8 arms have blank P6 reference columns with notes; lossy arms excluded; no composite score column.

**Evidence sources:** P6 Fig1/Fig2, `remediated_50run_eval.json`, `remediated_cpu_scaling.csv`; P7 intrinsic CSVs + `phase7_lm_runs.json`; P8 benchmark/reconstruction/OOV CSVs + `phase8_lm_bounded_runs.json`.

**Validation:** PASS — 48 plotted entries; 67 checks (66 value-vs-evidence + 1 derived consistency).

**Relationship to existing charts:** New synthesis dashboard. It complements rather than replaces the narrative charts and makes the no-combined-score rule explicit. No combined score exists anywhere in Phase 10.

---

## 12. Chart-to-claim map

| Claim | Supporting Phase 10 charts | Key caveat carried |
|---|---|---|
| BPE_2K is best lossless token density (headline) | Fig01, Fig10 | P6 reference baseline; NRTF* non-canonical |
| BPE_2K lowest headline GSM8K BPB; E3 `BPE_2K_CAP_7M` lowest observed overall | Fig02, Fig08 | P6 carried-forward; unmatched budgets; E3 total-parameter-matched only, architecture NOT matched, 2.463 epochs, n=3 |
| NRTF 0.3.0* lowest observed CPython BPB | Fig02, Fig08, Fig10 | Non-canonical; unmatched (1.42x BPE_2K params, fewer epochs); P6 BPE reference carried forward; scored-token BPB protocol; no GSM8K/MBPP |
| RTF does not beat the BPE_2K reference on BPB/density | Fig01, Fig02, Fig07, Fig10 | Lossless only; exact RTF 0.3.0/0.4.0; P7 RTF LM tokenizer fit differs from exact_ws benchmark fit |
| Exact versions are lossless, zero OOV | Fig05, Fig07 | OOV zero via byte fallback; fallback rates shown |
| RTF/NRTF recovered speed P7 -> P8 | Fig03, Fig04, Fig07 | P8 controlled harness only; pure Python |
| NRTF 0.3.0* fastest in P8 controlled lossless panel | Fig03, Fig04, Fig10 | Within P8 harness; not cross-harness rank |
| BYTE fastest in P6 reference panel | Fig03, Fig04 | P6 harness/corpus slice; separate panel |
| P6 steps/total-parameter match (architecture NOT matched) is a near tie on descriptive content accuracy; RTF BPB not comparable | Fig06 | n=3 vs n=5; no equivalence test; lossy RTF; differing denominators 249,841/251,156 vs 201,226/411,528; E2 context has optimizer-step/warmup/schedule confound |
| Structural tags inflate RTF overall accuracy | Fig09 | `value_known_acc` is a tokenization-dependent descriptive content-position metric with differing denominators, not a fairness anchor |
| Missing evidence is not zero | Fig02, Fig08, Fig10 | `NOT MEASURED` explicit; no imputation |
| BPB is over scored tokens against raw test bytes, not complete raw-stream likelihood | Fig02, Fig06, Fig08 | 256-token non-overlapping chunks, chunks <2 dropped, first token of each chunk unscored, all raw test bytes in denominator; 0.396%-0.607% of tokens excluded across the 14 BPB-measured rows (up to 0.981% including lossy no-BPB arms); no rescoring |
| E3 is total-parameter-matched only, NOT architecture-matched | Fig06, Fig08 | Shared core 6,452,480 vs 3,225,088; embedding/untied head 655,360 vs 3,867,648 |
| No combined score | Fig10 | Trade-off is application-dependent |

---

## 13. Reproducibility and validation commands

Run from the output root `<workspace>\RTF_Comparison_Charts_and_Research_Validation\PHASE10_COMPREHENSIVE_COMPARISON\`:

```powershell
python Scripts\run_phase10_charts.py
python Scripts\validate_phase10.py
python Scripts\validate_phase10_tables.py
```

- `run_phase10_charts.py` rebuilds all 10 source CSVs from raw P6/P7/P8 evidence, renders 10 PNG + 10 SVG files, and writes `Validation/plotted_values.json` (376 entries).
- `validate_phase10.py` independently re-reads raw evidence, validates all 1,097 checks, and rewrites `PHASE10_CHART_VALIDATION.csv` plus `Validation/all_checks.csv`, `evidence_value_checks.csv`, `plotted_values_check.csv`, `png_integrity.csv`, `validation_summary.json`.
- `validate_phase10_tables.py` validates `PHASE10_MASTER_COMPARISON.csv` and `PHASE10_BPB_COMPARISON.csv` (36/36 checks) and writes `Validation/table_validation_summary.json` and `Validation/table_validation_checks.csv`.
- `build_phase10_comparison_tables.py` rebuilds the two comparison tables from raw evidence if needed; it was already run and validated.

**Important:** re-running chart scripts rewrites only files inside the Phase 10 directory. It does not modify historical Phase 6/7/8 artifacts.

### Validation snapshot

| Metric | Value |
|---|---:|
| Charts | 10 |
| Charts PASS | 10 |
| Charts FAIL | 0 |
| Total checks | 1,097 |
| Failed checks | 0 |
| Evidence value-vs-evidence checks | 606 (0 failed) |
| Derived consistency checks | 59 (0 failed) |
| Evidence + derived checks | 665 (0 failed): 659 numeric records + 6 boolean consistency records |
| Plotted log entries | 376 |
| Plotted entries matching CSV | 376 |
| Exact Fig02 warning present | true (Fig02 chart/SVG + BPB table `naive_rank_warning` column; checked by the chart and table validators) |
| Table checks | 36/36 (0 failed) |
| Master table rows x columns | 28 x 43 |
| BPB table rows x columns | 28 x 29 |
| BPB status counts | 14 MEASURED, 8 NOT_MEASURED, 6 NOT_COMPARABLE_LOSSY |

---

## 14. Missing evidence referenced by charts

| Missing item | Shown in charts as | Not imputed from |
|---|---|---|
| MBPP LM BPB all arms | `NOT MEASURED` / MBPP panel note (Fig02), MBPP absent (Fig08) | No proxy or carry-over |
| P8 GSM8K RTF 0.4.0 / NRTF 0.3.0* BPB | `NOT MEASURED` (Fig02, Fig08) | No P7 carry-over |
| P8 throughput for P6 BYTE/BPE | absent from Panel A; separate P6 reference panel (Fig03/04); `NOT MEASURED in P8` (Fig10) | No cross-harness merge |
| Lossy RTF 0.2.1 / NRTF 0.1.0* / RTF struct_bf BPB | `NOT_COMPARABLE_LOSSY` (Fig06); excluded from Fig02/Fig08 | No lossy BPB |
| Lossless decode for lossy legacy arms | separate labelled lossy panel (Fig04 Panel C) | Not ranked with exact |
| Canonical NRTF rights | `NOT_VALIDATED` governance text (Fig01/02/03/04/10 etc.) | Not assumed canonical |
| Peak VRAM for all arms | mostly not recorded; report-level notes only (Fig10) | No invented memory values |
| P8 joint BPE/BYTE LM and throughput | P6 reference labels throughout | No claimed joint run |

---

## 15. Related non-chart artifacts

| Artifact | Purpose |
|---|---|
| `PHASE10_MASTER_COMPARISON.csv` | 28-row, 10-arm master evidence table (tokenizer, LM, throughput, provenance, governance) |
| `PHASE10_BPB_COMPARISON.csv` | 28-row BPB audit table including E2/E3 controls and lossy exclusions |
| `PHASE10_CHART_VALIDATION.csv` | One row per chart, all validation groups PASS |
| `PHASE10_METHODOLOGICAL_FAIRNESS_AUDIT.md` | Fairness grading by comparison and actual three-reviewer critical review plus post-correction re-check record (Section 10) |
| `PHASE10_EXISTING_CHART_REVIEW.md` | Review of the four target existing charts plus related P6/P7/P8 charts; no edits made |
| `PHASE10_CHART_VALIDATION_REPORT.md` | Full validation methodology and per-chart results |
| `PHASE10_LIMITATIONS_AND_BLOCKERS.md` | Blocker/limitation register and missing-evidence priorities |
| `PHASE10_PUBLICATION_READINESS.md` | Allowed/prohibited claims and publication conditions |
| `PHASE10_FINAL_DECISION.md` | 16-question decision record and final verdict |
| `PHASE10_MASTER_RESEARCH_REPORT.md` | Integrated master report |
| `PHASE10_MANIFEST.sha256` | SHA-256 manifest: 62 entries covering all Phase 10 deliverables except itself and transient cache; independently verified 2026-12-22 with 0 missing, 0 extra, 0 mismatches (Final Decision Section 6.4) |

**Catalog end.** This catalog is included in `PHASE10_MANIFEST.sha256`. One row per chart with machine-readable validation groups is in `PHASE10_CHART_VALIDATION.csv`; exact PNG dimensions are in `Validation/png_integrity.csv`.
