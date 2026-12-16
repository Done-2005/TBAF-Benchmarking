# LIMITATIONS_AND_INTERPRETATION

## Mandatory caveats
- **F-001 (MAJOR, disclosed):** `n_params` is trainable-parameter count (`sum(p.numel() for p in model.parameters())`). Checkpoint state_dict also includes persistent non-parameter `causal_mask` buffer [256,256] (+65,536 elements). Accounting/name ambiguity only; no effect on results.
- **F-002 (minor, disclosed):** Phase 4H package contains both original blocked-preflight artifacts and post-alignment campaign execution artifacts; read PREFLIGHT_TOKENIZER_SMOKE + BLOCKER_STATUS + EXECUTION_START together.
- **F-003 (minor, disclosed):** BPE vocab hash also differs under 36w fit; alignment applied to all arms.
- **F-004 (observation, critical for interpretation):** Bits-per-token is tokenizer-stream-dependent (per arm's own tokenized stream), not source-text-normalized. No source-text compression / likelihood equivalence / universal superiority claim.
- **F-005 (observation, disclosed):** Determinism evidence is narrow: char_reference, seed 20261213, two independent fresh processes, 100 steps only (Phase 4E). No all-arm determinism claim.

## Model-behaviour scope limits
- 3 seeds per arm (descriptive only). No significance testing.
- Single-domain bounded corpus (TinyShakespeare-derived TBAF subset).
- No overall tokenizer winner.
- Training loss and test bits/token are not interchangeable.
- B1 sparse recorded observations only (28 points/run). No invented intermediate points.
- GPU temperature/utilization time series unavailable.
- Peak CUDA allocated memory is not total GPU/system memory.

## Intrinsic tokenizer scope limits
- RTF source-text round-trip is not supported.
- No unsupported byte-coverage claims.
- Intrinsic results do not establish downstream model superiority.
- Decode-only memory remains NOT MEASURED where applicable.

## Audit verdict (preserved)
`AUDIT_PASSED_WITH_DISCLOSED_LIMITATIONS` (post-campaign independent evidence audit, 12/12 manifest BAD=0).
