# FIGURE_CATALOG — TBAF_RESEARCH_PUBLICATION_FIGURES_002_REDESIGN

Date (UTC): 2026-12-15
Verdict: REDESIGN_COMPLETE (model-behaviour figures redesigned; intrinsic figures preserved unchanged)
Reference style: visual presentation inspired by academic chart conventions in `toyc (2).pdf` (white background, clear titles/axes/legends, panel/comparison charts, log scale where appropriate, info line). No data/text/design copied from reference.

## Group A — Intrinsic tokenizer comparison (PRESERVED UNCHANGED)
Source: `TBAF_RESEARCH_PAPER_FIGURE_COMPLETION_001` (manifest 41/41 BAD=0). Copied byte-identically; hashes recorded in verification/SOURCE_HASH_VERIFICATION.json.

| ID | File | Status |
|---|---|---|
| A1 | figures/intrinsic_tokenizer/fig01_capability_matrix.svg | PRESERVED |
| A2 | figures/intrinsic_tokenizer/fig02_fertility.svg | PRESERVED |
| A3 | figures/intrinsic_tokenizer/fig03_vocabulary_composition.svg | PRESERVED |
| A4 | figures/intrinsic_tokenizer/fig04_unk_and_oov.svg | PRESERVED |
| A5 | figures/intrinsic_tokenizer/fig05_preservation.svg | PRESERVED |
| A6 | figures/intrinsic_tokenizer/fig06_encode_latency.svg | PRESERVED |
| A7 | figures/intrinsic_tokenizer/fig07_decode_latency.svg | PRESERVED |
| A8 | figures/intrinsic_tokenizer/fig08_encode_throughput.svg | PRESERVED |
| A9 | figures/intrinsic_tokenizer/fig09_length_scaling.svg | PRESERVED |
| A10 | figures/intrinsic_tokenizer/fig10_memory.svg | PRESERVED |
| A11 | figures/intrinsic_tokenizer/fig11_robustness.svg | PRESERVED |

## Group B — Model behaviour (REDESIGNED)
Source data unchanged: `TBAF_PHASE4H_CAMPAIGN_EXECUTION_001` (52/52 BAD=0), audit 0 mismatches.

| ID | File | Redesign notes | Status |
|---|---|---|---|
| B1 | figures/model_behaviour/B1_training_loss_progression_sparse.svg | Redesigned: clearer academic styling, log y-axis, per-arm colors + per-seed markers/line styles, explicit sparse-sample caveat, hardware/config info line | REDESIGNED |
| B2 | figures/model_behaviour/B2_final_training_loss.svg | Redesigned: per-seed points + mean±pop std, value labels, info line, caveats | REDESIGNED |
| B3 | figures/model_behaviour/B3_validation_bits_per_token.svg | Redesigned with F-004 caveat prominent | REDESIGNED |
| B4 | figures/model_behaviour/B4_test_bits_per_token.svg | Redesigned with F-004 caveat prominent | REDESIGNED |
| B5 | figures/model_behaviour/B5_seed_variability.svg | Redesigned grouped bars (pop std) with clear units | REDESIGNED |
| B6 | figures/model_behaviour/B6_training_gpu_hours.svg | Redesigned with budget context | REDESIGNED |
| B7 | figures/model_behaviour/B7_wall_clock_minutes.svg | Redesigned; wall-clock scope explicit | REDESIGNED |
| B8 | figures/model_behaviour/B8_peak_gpu_memory.svg | Redesigned; measurement scope explicit (PyTorch CUDA alloc peak) | REDESIGNED |
| B9 | figures/model_behaviour/B9_train_vs_test_scatter.svg | Redesigned scatter; non-equivalence caveat explicit | REDESIGNED |

## Exports
PNG exports for all 20 SVG figures in `exports/` (for paper insertion). SVG remains primary vector format.

## Gaps (unchanged)
- B1 full per-step trace unavailable (sparse recorded step_records only).
- No GPU temperature/utilization time series.
- No source-text-normalized cross-tokenizer compression metric (F-004).
- No new benchmark measurements.
