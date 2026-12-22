# Phase 10 - Chart Validation Report

**Audit:** Phase 10 Comprehensive RTF/NRTF Research Audit  
**Validated:** 10 new Phase 10 charts, their 10 source CSVs, 10 PNGs (300 DPI), 10 SVGs and the plotted-value log.  
**Validator:** `Scripts/validate_phase10.py` (independent of the chart-rendering code; reads raw P6/P7/P8 evidence directly).  
**Result:** **10/10 charts PASS, 1,097/1,097 checks PASS, 0 failed** (665 evidence/derived checks = 606 value-vs-evidence + 59 derived consistency; 659 numeric evidence records + 6 boolean records; 376/376 plotted values match CSV).  
**Machine-readable result:** `PHASE10_CHART_VALIDATION.csv`, `Validation/validation_summary.json`, `Validation/all_checks.csv`, `Validation/evidence_value_checks.csv`, `Validation/plotted_values_check.csv`, `Validation/png_integrity.csv`.  
**Comparison tables:** `PHASE10_MASTER_COMPARISON.csv` and `PHASE10_BPB_COMPARISON.csv` pass 36/36 independent checks (`Validation/table_validation_summary.json`, `Validation/table_validation_checks.csv`).  
**Review status:** Corrected after three internal critical reviewer passes (R1/R2/R3) and post-correction re-reviews; all reviewer findings closed as `Corrected and verified`, recorded in `PHASE10_METHODOLOGICAL_FAIRNESS_AUDIT.md` Section 10 and `PHASE10_FINAL_DECISION.md` Section 6. Validator result above is from the final rebuilt artifacts (final rerun 2026-12-22).

---

## 1. Validation design

The chart generator and the validator are separate programs:

| Role | Script | Output |
|---|---|---|
| Build source data and render charts | `Scripts/generate_phase10_charts_and_data.py`, `phase10_plot_common.py`, `render_fig01_05.py`, `render_fig06_10.py`, `run_phase10_charts.py` | 10 CSVs, 10 PNGs, 10 SVGs, `Validation/plotted_values.json` |
| Validate charts independently | `Scripts/validate_phase10.py` | `PHASE10_CHART_VALIDATION.csv` + 4 validation CSVs + `validation_summary.json` |
| Build comparison tables | `Scripts/build_phase10_comparison_tables.py` | `PHASE10_MASTER_COMPARISON.csv`, `PHASE10_BPB_COMPARISON.csv` |
| Validate comparison tables independently | `Scripts/validate_phase10_tables.py` | `Validation/table_validation_summary.json`, `table_validation_checks.csv` |

The chart validator does **not** trust the source CSVs. For every numeric cell it loads the original evidence files from:

- `TBAF_PHASE6_CONFIRMATORY_VALIDATION_001\figures\Source_Data\` (Fig1/Fig2 tokenizer/OOV reference tables);
- `TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001\PHASE6_REMEDIATION_RESULTS.json`, `results\remediated_50run_eval.json`, `results\remediated_cpu_scaling.csv`;
- `TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001\PHASE7_RTF_BASELINE_VS_IMPROVED.csv`, `PHASE7_NRTF_BASELINE_VS_IMPROVED.csv`, `results\phase7_lm_runs.json`;
- `TBAF_PHASE8_FINAL_CLOSURE_001\PHASE8_BENCHMARK_RESULTS.csv`, `PHASE8_RECONSTRUCTION_RESULTS.csv`, `PHASE8_OOV_RESULTS.csv`, `results\phase8_lm_bounded_runs.json`.

It then compares the source CSV against those raw values, checks derived metrics by recomputation, checks source-CSV structural expectations, verifies every logged plotted value against the CSV cell it came from, parses the PNG header for 300 DPI and dimensions, and confirms the SVG exists and contains the required text.

### 1.1 Check categories

Each chart is checked for all of the following:

1. **Source CSV exists and structure is valid** — expected row count, unique keys, required columns, no missing labels.
2. **Values vs original evidence** — every measured cell re-read from raw P6/P7/P8 JSON/CSV and compared within tolerance `1e-6` (and exact match for integer counts). No evidence value is taken from a Phase 10 report.
3. **Derived consistency** — ratios, percent changes, deltas and means recomputed and compared.
4. **Units** — each metric has an explicit unit in the source CSV and the chart axis/annotation states it (tok/B, MB/s, BPB, %, bytes, params).
5. **Version labels** — RTF 0.3.0/0.4.0, NRTF 0.2.0*/0.3.0*, BYTE_260, BPE_2K, BPE_2K_CAP_7M, RTF_FLAT, and legacy labels are present and correct.
6. **Dataset labels** — GSM8K, CPython Stdlib, MBPP or their source keys `gsm8k_main`, `cpython_stdlib`, `mbpp_sanitized` are explicitly attached to every row.
7. **Phase provenance** — P6 reference / P7 / P8 / carried-forward / non-canonical status fields are present and consistent.
8. **Missing-value handling** — expected unmeasured cells are physically absent or explicitly `NOT_MEASURED` / `NOT_COMPARABLE_LOSSY`; no number is invented; no placeholder zero is plotted.
9. **Plotted values match source CSV** — chart drawing functions emit a `PLOT_LOG` record for every bar/point/annotation value they plot. Each logged value is matched to its CSV row key and unit and compared numerically. 376/376 logged entries match.
10. **PNG + SVG existence and integrity** — both files exist, are non-empty, PNG dimensions are sensible and PNG `pHYs` metadata reports 300 DPI (read as 299.9994 due to pixel-per-metre integer rounding; tolerance accepts 299.99-300.01).
11. **Source reference in chart** — each chart carries a source-reference or chart-ID footer tying it to its source CSV/evidence.
12. **Required text** — special mandatory strings: the exact Fig02 warning; BPB protocol disclosure (256-token chunks, first token of each chunk never scored, all raw bytes in denominator, not complete raw-stream likelihood); Fig06 steps/total-parameter-matched-only qualifier, architecture-not-matched warning and denominator caveat; Fig08 chunking/E3 total-parameter-matched-only/architecture-not-matched caveat; Fig09 value-known descriptive/non-fair-anchor caveat and target counts; NRTF non-canonical governance labels; missing-value labels.

In addition, `Scripts/validate_phase10_tables.py` independently validates the two comparison tables: row/column counts, evidence values against raw P6/P7/P8 sources, status counts (14 `MEASURED`, 8 `NOT_MEASURED`, 6 `NOT_COMPARABLE_LOSSY`), E2/E3 control values and structural shares, NOT_MEASURED row provenance metadata, naive-rank restriction to 10 headline measured cells, and the exact Fig02 warning sentence in the `naive_rank_warning` field (36/36 checks).

---

## 2. Summary result

```text
charts_total ................ 10
charts_pass ................. 10
charts_fail ................. 0
total_checks ................ 1097
failed_checks ............... 0
value_vs_evidence_checks_total 606
value_vs_evidence_checks_failed 0
derived_consistency_checks_total 59
derived_consistency_checks_failed 0
evidence_and_derived_checks_total 665
evidence_and_derived_checks_failed 0
numeric_evidence_records_total 659
numeric_evidence_records_failed 0
boolean_evidence_checks_total 6
boolean_evidence_checks_failed 0
plotted_log_entries ......... 376
plotted_log_entries_matching 376
exact_warning_fig02_present . true
```

### 2.1 Per-chart results

| Chart ID | Chart stem (PNG/SVG) | Source CSV rows | Value-vs-evidence | Derived | Total checks | Plotted entries | PNG px | Result |
|---|---|---|---:|---:|---:|---:|---|---|
| Fig01 | `Fig01_Master_Tokens_Per_Byte` | 18 | 36 | 0 | 36 | 18 | 5274 x 2697 | PASS |
| Fig02 | `Fig02_Master_BPB_Comparison` | 18 | 70 | 0 | 70 | 20 | 6921 x 3395 | PASS |
| Fig03 | `Fig03_Encode_Throughput_Comparison` | 15 | 27 | 0 | 27 | 27 | 5262 x 3226 | PASS |
| Fig04 | `Fig04_Decode_Throughput_Comparison` | 21 | 39 | 0 | 39 | 33 | 5321 x 4342 | PASS |
| Fig05 | `Fig05_Losslessness_And_OOV_Comparison` (CSV stem omits `_And`) | 21 | 151 | 1 | 152 | 105 | 5732 x 3942 | PASS |
| Fig06 | `Fig06_Phase6_Matched_Budget_Comparison` (legacy stem retained) | 4 | 23 | 1 | 24 | 10 | 8073 x 2938 | PASS |
| Fig07 | `Fig07_Phase7_To_Phase8_Improvements` (CSV uses `to`) | 30 | 84 | 54 | 138 | 60 | 5824 x 4562 | PASS |
| Fig08 | `Fig08_LM_BPB_And_Parameter_Budget` (CSV uses `and`) | 13 | 88 | 0 | 88 | 33 | 7621 x 2929 | PASS |
| Fig09 | `Fig09_Structural_Tag_Inflation` | 22 | 22 | 2 | 24 | 22 | 8008 x 3638 | PASS |
| Fig10 | `Fig10_Tokenizer_Tradeoff_Dashboard` | 6 | 66 | 1 | 67 | 48 | 6090 x 3645 | PASS |
| **Total** | | **168** | **606** | **59** | **665** evidence/derived (+432 structure/labels/missing/required-text/PNG-SVG checks = **1,097 total**) | **376** | | **10/10 PASS** |

All PNGs report `dpi_x = 299.9994`, `dpi_y = 299.9994` from `pHYs`. All SVGs exist and are non-empty. Full paths and pixel dimensions are in `Validation/png_integrity.csv`.

---

## 3. Chart-by-chart validation notes

### Fig01 - Master Tokens per UTF-8 Byte

- **Source:** `Source_Data/Fig01_Master_Tokens_Per_Byte.csv`, 18 rows = 3 datasets x 6 lossless arms (BYTE_260, BPE_2K, RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*).
- **Evidence:** P6 Fig1 source CSV (BYTE/BPE), P7 CSVs and P8 benchmark CSV.
- **Checks passed:** token density values, vocab sizes, arm labels, lossless-only filter (lossy RTF 0.2.1/NRTF 0.1.0 absent), units `tokens per UTF-8 byte`, lower-is-better label, dataset labels, version/phase labels, no truncated axis.
- **Missing values:** none expected; all 6 arms x 3 datasets are measured in the lossless category.
- **Plotted entries:** 18/18 match CSV.

### Fig02 - Master BPB Comparison

- **Source:** `Source_Data/Fig02_Master_BPB_Comparison.csv`, 18 rows = 6 arms x 3 datasets; 10 `MEASURED`, 8 `NOT_MEASURED`.
- **Evidence:** P6 remediated 50-run re-evaluation (BYTE/BPE), P7 `phase7_lm_runs.json` (RTF 0.3.0, NRTF 0.2.0*), P8 `phase8_lm_bounded_runs.json` (RTF 0.4.0, NRTF 0.3.0*).
- **Checks passed (70 checks = 70 value-vs-evidence + 0 derived):** every BPB mean and SD, n=5 vs n=3, total params, epochs, value-known accuracy, dataset/phase labels, status flags, P6 reference carry-forward status, and BPB protocol disclosure (256-token non-overlapping chunks, first token of each chunk never scored, all raw test bytes in denominator, BPB over scored tokens against raw test bytes, not complete raw-stream likelihood).
- **P6 reference distinction:** P6 BYTE/BPE rows carry `provenance_type = P6_REFERENCE_BASELINE_CARRIED_FORWARD` and distinct hatched visual encoding, separate from P7/P8 measured bars.
- **Missing values:** 8 `NOT_MEASURED` cells (P8 GSM8K RTF 0.4.0 and NRTF 0.3.0; all 6 MBPP cells). They are labelled `no LM run` / `NOT_MEASURED` on the chart and are not plotted as zero.
- **Required warning:** the exact string

  > These measurements are not a fully matched-budget, equal-exposure comparison. Numerical ranking does not establish tokenizer superiority.

  is present verbatim in the chart image/SVG (checked by the chart validator) and in the BPB comparison table's `naive_rank_warning` field (checked by the table validator for all 10 headline measured cells). The Fig02 source CSV contains the plotted values and numeric fields, not the warning text. `exact_warning_fig02_present = true` (SVG check).
- **Plotted entries:** 20/20 logged entries (10 means + associated annotations) match CSV.

### Fig03 - Encode Throughput Comparison

- **Source:** 15 rows: Panel A P8 controlled lossless encode (3 datasets x 4 arms = 12: RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*) + Panel B P6 lossless reference (CPython Stdlib only: BYTE_260 and two BPE_2K rows, single-loop and Rust batch = 3). There is no lossy row in this encode table. The P6 reference is a separate visual panel, never merged with or ranked against the P8 controlled panel.
- **Checks passed (27 checks = 27 value-vs-evidence + 0 derived):** all MB/s means and SDs, condition, exact/lossless flags, `n` and `repeats`, dataset labels, panel separation. Panel B y-axis is full linear 0-54 MB/s to accommodate P6 BYTE_260 46.50 MB/s without truncation.
- **Missing values:** P6 BYTE/BPE are absent from the P8 controlled panel by design and shown only in the P6 reference panel.
- **Plotted entries:** 27/27 match.

### Fig04 - Decode Throughput Comparison

- **Source:** 21 rows in three panels: Panel A P8 controlled lossless decode (3 datasets x 4 arms = 12); Panel B P6 lossless reference decode (CPython Stdlib only: BYTE_260 plus two BPE_2K rows = 3); Panel C P8 historical lossy legacy decode (3 datasets x RTF 0.2.1 + NRTF 0.1.0* = 6). All `decode_mode` values are explicit.
- **Checks passed (39 checks = 39 value-vs-evidence + 0 derived):** decode MB/s, SDs, lossless/legacy grouping, `decode_mode` (`raw_byte_decode` vs `legacy_string_or_sym_decode`), panel separation, units, axis labels.
- **Missing values / comparability:** lossy legacy decodes are never placed in the lossless ranking; NRTF labels carry `*`; P6 and P8 never share a rank axis.
- **Plotted entries:** 33/33 match.

### Fig05 - Losslessness, OOV and Fallback

- **Source:** 21 rows = 3 datasets x 7 arms (RTF 0.2.1 lossy legacy, RTF 0.3.0 exact, RTF 0.4.0 exact, RTF 0.4.0 struct_bf lossy diagnostic, NRTF 0.1.0* lossy legacy, NRTF 0.2.0* exact, NRTF 0.3.0* exact), all under phase `P8 benchmark`. Includes exact reconstruction hits/percentages, OOV and fallback.
- **Checks passed (152 checks = 151 value-vs-evidence + 1 derived consistency):** exact SHA-256 hit counts and percentages (100% for the four exact arms: 1,319/179/257 docs; 0% for the three lossy arms), OOV counts/percentages, fallback counts/percentages, P8 OOV CSV and reconstruction CSV values, lossless vs lossy classification, non-canonical NRTF labels, derived percentage consistency.
- **Missing values:** no missing cells; the P8 benchmark covers the full 1,755 documents (1,319 + 179 + 257) for all 7 arms.
- **Phase-specific legacy OOV note:** the P8 benchmark records RTF 0.2.1 OOV as 0.8272/3.6880/5.2409% and NRTF 0.1.0* as 5.9509/16.6439/27.8962%, while the earlier P6 Fig2 table records 0.829885/3.689967/5.260016% and 5.950930/16.643913/27.896189%. Fig05 uses the P8 benchmark values; both are evidence-correct for their respective phases and are not mixed.
- **Plotted entries:** 105/105 match.

### Fig06 - Phase 6 Steps-Matched / Total-Parameter-Matched Contrast (Legacy Stem Retained)

- **Source:** 4 rows: primary comparator `RTF_FLAT` 600-step n=5 vs `BPE_2K_CAP_7M` 600-step n=3; secondary equal-epoch context `RTF_FLAT` E2 701-step vs `BPE_2K_CAP_7M` 484-step (schedule differs; not the primary bars). The legacy filename stem `Fig06_Phase6_Matched_Budget_Comparison` is retained for traceability; the figure carries a qualifier banner and CSV metadata stating that architecture is NOT matched.
- **Checks passed (24 checks = 23 value-vs-evidence + 1 derived consistency):** steps, n, params (7,092,736 vs 7,107,840), epochs (1.701995 vs 2.463125; 1.989123 vs 1.987650), value-known accuracy (31.914166% vs 31.870670%; 33.677557% vs 29.694219%), BPB (RTF blank/`NOT_COMPARABLE_LOSSY`; BPE 1.789767 and 1.874929), overall/structural accuracy, provenance, and required qualifier text: total-parameter-matched only / architecture NOT matched (shared core 6,452,480 vs 3,225,088; embedding/head 655,360 vs 3,867,648), exposures differ, near tie not a capacity-matched tokenizer win, value-known accuracy tokenization-dependent/not a general fairness anchor, denominators 249,841/251,156 vs 201,226/411,528.
- **Missing values:** RTF BPB is explicitly `NOT_COMPARABLE_LOSSY`, not zero.
- **Plotted entries:** 10/10 match.

### Fig07 - Phase 7 to Phase 8 Improvements

- **Source:** 30 rows = 2 architectures x 3 datasets x 5 metrics: `tokens_per_byte`, `encode_mb_s`, `decode_mb_s`, `exact_byte_pct`, `oov_pct`. Both versions are taken from the P8 idle-host benchmark (`repeat=5`) under the condition `P8 idle-host benchmark (repeat=5) for both versions; exact lossless arms only`.
- **Checks passed (138 checks = 84 value-vs-evidence + 54 derived consistency):** P7-rebenchmarked values, P8 values, absolute delta, percent change (all recomputed), direction convention, dataset and version labels, condition label, unit labels, token-density/speed/exactness/OOV metrics.
- **Missing values:** none; all 30 cells are measured under the P8 controlled harness. P7 original CPU harness numbers are not mixed into the delta calculation.
- **Plotted entries:** 60/60 match.

### Fig08 - LM BPB and Parameter Budget

- **Source:** 13 rows: 11 `MEASURED` rows (P6 BYTE/BPE on GSM8K and CPython; P6 BPE_2K_CAP_7M capacity control on GSM8K; P7 RTF/NRTF on GSM8K and CPython; P8 RTF/NRTF on CPython) plus 2 `NOT_MEASURED` P8 GSM8K rows (RTF 0.4.0, NRTF 0.3.0*).
- **Checks passed (88 checks = 88 value-vs-evidence + 0 derived):** BPB, SD, params, epochs, value-known accuracy, overall top-1, n, phase role, status, lossless/lossy exclusions, and required disclosures: BPB over scored tokens against raw test bytes (256-token chunks, first token of each chunk never scored, all raw bytes in denominator, not complete raw-stream likelihood) and E3 total-parameter-matched only / architecture NOT matched (shared core 6,452,480 vs 3,225,088; embedding/head 655,360 vs 3,867,648).
- **Missing values:** the 2 unmeasured P8 GSM8K rows are explicitly `NOT_MEASURED` and are not plotted as points; MBPP is absent from the LM chart entirely because no LM run exists for any arm.
- **Plotted entries:** 33/33 match.

### Fig09 - Structural-Tag Inflation

- **Source:** 22 rows in three panels, all from Phase 6 remediation: `accuracy` (2 datasets x [BYTE_260, BPE_2K, RTF_FLAT overall/structural/value-known] = 10), `position_composition` (2 datasets x RTF_FLAT structural/value-known/other share = 6), and `v2_annotation` (2 datasets x RTF_FACTORED_V2 overall/structural/value-known = 6).
- **Checks passed (24 checks = 22 value-vs-evidence + 2 derived consistency):** structural share (RTF_FLAT 49.953831% GSM8K, 50.155671% CPython), structural accuracy (83.003590% / 74.132845%), overall accuracy (57.385743% / 55.673781%), value-known accuracy (31.914166% / 40.095205%), position-composition shares, and E1 RTF_FACTORED_V2 annotation values (GSM8K overall 58.480994%, structural 83.743729%, value-known 33.397937%; CPython overall 57.334347%, structural 75.769620%, value-known 41.915737%). Non-structural arms have structural share 0% / N/A. Required caveat checks confirm value-known accuracy is labelled tokenization-dependent descriptive content-position only, NOT a general fairness anchor, with target counts/denominators (RTF_FLAT 201,226 of 411,528; BYTE_260 727,372 of 728,686; BPE_2K 249,841 of 251,156), and that the stale phrase "is the fair comparison" is absent.
- **Scope note:** Fig09 itself is Phase 6 plus the E1 chain-rule annotation. P7/P8 structural decomposition figures quoted in the narrative reports come from the raw P7/P8 LM JSON and are not plotted in Fig09.
- **Plotted entries:** 22/22 match.

### Fig10 - Overall Trade-off Dashboard

- **Source:** 6 rows, one per arm: BYTE_260, BPE_2K, RTF 0.3.0, RTF 0.4.0, NRTF 0.2.0*, NRTF 0.3.0*.
- **Checks passed (67 checks = 66 value-vs-evidence + 1 derived consistency):** governance status, CPython tokens/byte, lossless %, P8 controlled encode/decode (with `NOT MEASURED` for P6 arms in the P8 column), P6 reference encode/decode (separate column), CPython BPB mean/SD, value-known accuracy, params, epochs, train time, source refs. No combined score column exists.
- **Governance:** NRTF rows carry `NON_CANONICAL_INTERNAL_PROTOTYPE_0_2_0` / `..._0_3_0`; RTF 0.4.0 labelled engineering candidate.
- **Plotted entries:** 48/48 match.

---

## 4. Special checks

### 4.1 Fig02 exact warning

The validator extracted all SVG `<text>` content and confirmed the exact sentence (including punctuation and spacing):

> "These measurements are not a fully matched-budget, equal-exposure comparison. Numerical ranking does not establish tokenizer superiority."

The same string is present in the BPB comparison table's `naive_rank_warning` field for all 10 headline measured cells (asserted by the table validator). The Fig02 source CSV contains the plotted values and numeric fields, not the warning prose. Result: `exact_warning_fig02_present = true` (SVG check).

### 4.2 Fig02 provenance distinction

Checked that:

- P6 BYTE/BPE bars are flagged as carried-forward reference baselines, not P8 joint runs.
- P7 and P8 measured bars have distinct phase labels.
- P8 GSM8K RTF/NRTF and all MBPP cells are `NOT_MEASURED`.
- Dataset, params, epochs, n and phase appear in the visual annotation.

### 4.3 Lossy/lossless separation

Checked that no lossy arm appears in lossless token-density bars (Fig01), lossless throughput panels/ranks (Fig03/04), or measured BPB cells (Fig02/06/08). Lossy legacy arms appear only in labelled lossy context panels (Fig03/04/05) or as `NOT_COMPARABLE_LOSSY` in Fig06.

### 4.4 Plot integrity

`Validation/plotted_values.json` holds 376 plot events emitted by the matplotlib drawing functions. Each event carries chart ID, row key, unit, column and plotted value. The independent validator loaded the corresponding source CSV, recomputed the CSV value from the row key/column, and compared:

- 376 / 376 events matched.
- 0 mismatches.

This closes the common gap where a CSV is correct but a chart plots a different value, wrong unit, transposed series or stale constant.

### 4.5 PNG 300 DPI

The validator read the PNG `pHYs` chunk and computed pixels per metre x 0.0254. Result: 299.9994 DPI for all 10 images. This is the expected integer-rounded value for matplotlib's `dpi=300` and is accepted as 300 DPI. Dimensions are in Section 2.1.

### 4.6 Visual inspection

Each PNG was opened and visually inspected during production for:

- label clipping or overlap;
- readable legends, units and source footers;
- axis ranges not misleadingly truncated (e.g. Fig03 Panel B starts at 0 and extends to 54 MB/s for 46.50 MB/s BYTE; bar charts start at 0);
- lossy vs lossless and P6-reference vs P7/P8 distinction;
- NRTF non-canonical/governance labels on relevant figures.

Layout fixes were made before the final validation run. After the reviewer-mandated corrections, all 10 charts were rebuilt and the final PNGs visually inspected again; the affected figures were specifically re-checked for the Fig02 MBPP NOT-MEASURED callouts, Fig06 qualifier banner and footers, Fig08 BPB-protocol/E3 notes and footers, Fig09 value-known caveat, and Fig10 governance labels. The validator result above corresponds to the final rebuilt files.

---

## 5. What the validation does and does not prove

### Proven

- All 10 charts and their source CSVs exist; all 10 SVGs exist; all 10 PNGs are 300 DPI.
- Every measured source-CSV value matches original P6/P7/P8 evidence within tolerance: 606 value-vs-evidence checks, 0 mismatches.
- All 59 derived-consistency calculations checked are internally consistent, 0 mismatches. Together, 665 evidence/derived checks (659 numeric + 6 boolean records) passed, plus 432 structure/label/missing-value/required-text/PNG-SVG checks, for 1,097 total checks and 0 failures.
- All 376 plotted values match their source CSV cells.
- Missing values are labelled (`NOT_MEASURED` / `NOT_COMPARABLE_LOSSY`), not fabricated; lossy arms are excluded from BPB/lossless rankings.
- Version, dataset, phase and NRTF non-canonical provenance fields are present and checked.
- The exact Fig02 warning text is present in the chart/SVG (checked by the chart validator) and the BPB-table rank-warning field (checked by the table validator); the Fig02 source CSV carries plotted values, not warning prose.
- Required post-review disclosures are present: BPB evaluation protocol; E3 total-parameter-matched-only/architecture-not-matched; `value_known_acc` descriptive/tokenization-dependent with denominators, not a fairness anchor; Fig06 qualifier; NRTF non-canonical governance labels.
- The comparison tables pass 36/36 checks (master 28x43; BPB 28x29; 14 MEASURED / 8 NOT_MEASURED / 6 NOT_COMPARABLE_LOSSY; all 8 NOT_MEASURED rows carry `provenance_type=NOT_MEASURED`).

### Not proven by automation

- It cannot prove the scientific design is unbiased; the fairness audit addresses that separately and concludes `PARTIALLY_FAIR_BUT_HONESTLY_BOUNDED`.
- It cannot detect every possible visual ambiguity; human inspection and the existing-chart review cover that.
- It does not validate historical Phase 6/7/8 charts; those were reviewed separately in `PHASE10_EXISTING_CHART_REVIEW.md` and never modified.
- It does not validate the truthful interpretation of every word in the reports; three internal critical reviewer passes, post-correction re-reviews and final governance verification cover that (no external peer review).

---

## 6. Failures, fixes and residual notes

| Item | Outcome |
|---|---|
| Validation failures in final run | **None.** 0 / 1,097 chart checks; 0 / 36 table checks. |
| Earlier validator defects | During development, the table validator was corrected because Fig02 `bpb_status` strings did not contain a plain `MEASURED` token and because it referenced a non-existent Fig02 `tokens_per_byte` comparison. After correction and the later reviewer-mandated remediation (NOT_MEASURED provenance, E2 structural shares, rank warning, etc.), tables were rebuilt and validated 36/36. Chart validation was not weakened. |
| Reviewer-mandated chart/table corrections | (R2 M5) BPB protocol disclosed and relabelled as BPB over scored tokens against raw test bytes; (R2 M2) E2 structural shares populated in both tables; (R2 m1) E2 optimizer-step/warmup/schedule confound disclosed; (R2 M3) E3 relabelled total-parameter-matched only / architecture NOT matched; (R2 M4) `value_known_acc` relabelled descriptive/tokenization-dependent with target counts/denominators and removed as fairness anchor; (R1 M2) lowest-GSM8K-BPB scope bounded to E3 control; (R1 M3) NOT_MEASURED rows given `provenance_type=NOT_MEASURED` and absence checks; (R3 m-1) exact Fig02 warning appended to BPB-table rank warning; (R3 m-4) catalog stem exceptions documented. All affected charts were rebuilt and all 10 visually re-inspected; validators rerun green. |
| PNG DPI reading | 299.9994 instead of exactly 300 due to pHYs integer rounding; accepted within tolerance. |
| Compact chart footers | Full condition strings live in the source CSVs; the existing-chart review notes this as an accepted limitation. |
| One-entry P6/P8 legacy RTF vocab offset | No harmonisation; phase-appropriate values retained and documented. |
| Fig05 P6 vs P8 legacy OOV difference | Both retained as phase-appropriate evidence; no mixing. |

---

## 7. Chart validation verdict

> **PASS.** 10/10 charts validated, 1,097 checks, 0 failed (665 evidence/derived = 606 value-vs-evidence + 59 derived consistency; 659 numeric + 6 boolean records), 376/376 plotted values matching source CSVs, 300 DPI PNGs and SVGs present, exact Fig02 warning present, missing values and lossy/lossless separation handled correctly, required remediation disclosures present. Comparison tables: 36/36 checks PASS.

**Residual limitations:** the validation confirms fidelity to the existing evidence and presence of required disclosures, not the adequacy of that evidence for a matched-parameter-budget/architecture tokenizer comparison. The latter limitation is documented in `PHASE10_METHODOLOGICAL_FAIRNESS_AUDIT.md`, `PHASE10_LIMITATIONS_AND_BLOCKERS.md` and `PHASE10_FINAL_DECISION.md`.
