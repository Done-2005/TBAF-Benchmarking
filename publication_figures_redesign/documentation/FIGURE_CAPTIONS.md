# FIGURE_CAPTIONS (Redesigned package)

All model-behaviour figures are descriptive only (n=3 seeds/arm: 20261213, 20261214, 20261215). No tokenizer winner, no model-superiority claim, no source-text compression claim, no source-text likelihood-equivalence claim.

## B1 — Training Loss Progression (Sparse Recorded Samples)
Training loss vs. training step for 12 runs (4 arms × 3 seeds). Only recorded `step_records` are plotted (28 sampled points per run; includes 1,10,50,100,500,1000,2000,2441 among others). Full per-step trace is not available; no interpolation or synthetic points added. Y-axis is log10-scaled. Loss is measured on each arm's own tokenized training stream and is not cross-tokenizer comparable as source-text quality/loss.

## B2 — Final Training Loss by Arm
Per-seed final training loss at step 2441 with mean ± population standard deviation (n=3). Descriptive only. Lower training loss is not interpreted as cross-tokenizer superiority or source-text generalization.

## B3 — Validation Bits-per-Token by Arm
Per-seed validation bits/token (final checkpoint, 34 locked 36-word validation windows) with mean ± population std (n=3). **F-004:** bits/token is per tokenizer token stream (different vocabularies/tokenizations), NOT source-text-normalized; do not interpret as equivalent source-text compression, source-text likelihood, or universal tokenizer superiority.

## B4 — Test Bits-per-Token by Arm
Per-seed test bits/token (final checkpoint, 34 locked 36-word test windows) with mean ± population std (n=3). **F-004 caveat applies.**

## B5 — Seed Variability (Population Std)
Within-arm population standard deviation across 3 seeds for final training loss, validation bits/token, and test bits/token. Descriptive variability only (n=3; no significance test). Metric units differ (loss units vs bits/token).

## B6 — Training GPU-Hours by Run
Measured CUDA-event GPU-hours per run with per-seed points and mean ± population std (n=3). Budget context: ceiling 4.0 GPU-h; stop/return 3.8; used before campaign 0.014374 h; cumulative after campaign 2.099649 h.

## B7 — Wall-Clock Training Time by Run
Wall-clock minutes per run including tokenizer load/fit, training, evaluation, and checkpoint save. Not pure GPU kernel time.

## B8 — Peak GPU Memory Allocation by Run
Peak CUDA allocated memory (`torch.cuda.max_memory_allocated`) per run process. Not total system/GPU memory across all processes. **F-001:** reported `n_params` elsewhere is trainable-parameter count; checkpoint state_dict also includes 256×256 causal_mask buffer (+65,536 elements).

## B9 — Training Loss vs Test Bits-per-Token
Per-run scatter (12 runs) of final training loss vs test bits/token. Descriptive only; does not imply training loss alone establishes generalization. Both axes are tokenizer-stream-dependent (F-004 applies to bits/token).

## Intrinsic figures A1–A11
Preserved unchanged from `TBAF_RESEARCH_PAPER_FIGURE_COMPLETION_001`. See that package's provenance/captions.
