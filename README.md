# TBAF-Benchmarking

Tokenizer Benchmarking & Analysis Framework (TBAF) — research benchmarking framework used for RTF/NRTF tokenizer evaluation.

## Contents
- `tbaf/` — TBAF framework source (corpus, intrinsic metrics, adapters, performance/robustness, reports, charts, schemas, tests, model-behavior interface/spec). Includes the TBAF config and baseline evidence manifests produced by the framework.
- `publication_figures_redesign/` — derived publication-ready model-behaviour figures (B1–B9 redesigned), preserved intrinsic figures copies, exports (PNG), validation, and documentation. Generated from verified campaign evidence (no new measurements).

## What this is
- A controlled, evidence-first benchmarking framework for tokenizer intrinsic evaluation and bounded model-behavior study support.
- Includes adapter/registry structure, preregistration/config schema, and chart/report generation utilities.

## What this is NOT
- Not a claim of tokenizer superiority.
- Not the canonical frozen research evidence package (see `TBAF-Evidence`).
- Not a full downstream LLM training framework.

## Reproduction / usage
- Python >= 3.10. See `tbaf/README.md`, `tbaf/DEVELOPMENT_PLAN.md`, `tbaf/PREREGISTRATION_PROTOCOL.md`, and `tbaf/CONFIG_SCHEMA.json`.
- Tests: `python -m pytest -q` from `tbaf/` (after installing test deps). 
- Publication figures were generated from existing verified evidence; see `publication_figures_redesign/documentation/`.

## Relationship
RTF/NRTF tokenizer products (`RTF-NRTF-Tokenizer`) -> **TBAF benchmarking framework (this repo)** -> research evidence (`TBAF-Evidence`) -> research paper/figures.

## Limitations
- Model-behaviour campaign: descriptive only, n=3 seeds/arm, single-domain corpus. No significance/superiority claims.
- Bits/token is tokenizer-stream-dependent (not source-text-normalized). 
- Determinism evidence narrow (char_reference, seed 20261213, 2 processes, 100 steps).
- No claim of peer review or scientific acceptance.
