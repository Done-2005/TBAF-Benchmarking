# RESEARCH_CHART_METHODOLOGY

## Purpose
Improve visual presentation of TBAF research figures (academic paper style) without changing any underlying measurement.

## Reference style (visual only)
Inspired by the chart presentation conventions in `toyc (2).pdf` supplied by owner: white background, clear titles, readable axes/units, thin gridlines, compact legends, log scale where ranges require it, comparison charts/panels, and a small hardware/config context line. No data, text, conclusions, or exact designs copied.

## Data integrity
- No benchmark reruns, no training/inference, no raw-result edits, no checkpoint edits.
- All model-behaviour values sourced from verified campaign records (RUN_RESULTS.json / AGGREGATED_DESCRIPTIVE_RESULTS.json / per-run run_result.json step_records).
- Intrinsic A1–A11 figures preserved byte-identically from `TBAF_RESEARCH_PAPER_FIGURE_COMPLETION_001`.

## Redesign decisions
- B1: log10 y-axis for large loss range; sparse points only (recorded step_records); per-arm color + marker/line style for grayscale resilience.
- B2-B4/B6-B8: per-seed points shown individually (no hidden runs) + mean±population std (ddof=0). n=3 labeled.
- B5: grouped bars for population std by metric; metric units labeled.
- B9: scatter only; no regression line, no correlation claim.
- All figures include explicit caveats (F-001/F-004/F-005/scope) and hardware/config info line.

## Validation
- Independent recomputation of all plotted aggregates matches recorded aggregates (verification/FIGURE_DATA_VALIDATION.json).
- Original intrinsic SVG SHA-256 hashes recorded and unchanged.
- Manifest generated for redesigned package.

## Exports
SVG is primary. PNG exports generated via headless Microsoft Edge for paper insertion.
