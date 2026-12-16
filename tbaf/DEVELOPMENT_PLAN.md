# TBAF Development Plan

This plan records module-by-module development, the verification required before
a module is considered complete, and the current status. A module is **not**
complete because it imports or type-checks; it is complete only when it
produces sealed evidence and passes its tests, failure tests and schema checks.

## Verification standard

Every module must demonstrate:

1. **Implementation** — the module runs end-to-end against real config and real
   corpus.
2. **Unit tests** — pure helpers and semantics.
3. **Integration tests** — adapter → metrics → evidence on the declared corpus.
4. **Failure tests** — hash mismatch, missing artifact, unsupported operation,
   malformed state, drift.
5. **Schema validation** — the sealed document validates against its JSON
   Schema.
6. **Hash verification** — sealed payload hash verifies; raw CSV/chart/report
   hashes match their recorded values.
7. **Limitations recorded** — unavailable capabilities appear as `NOT
   MEASURED` / `NOT SUPPORTED` / `NOT APPLICABLE`.

## Phase 0 — Read-only audit (complete)

- Audited tokenizer artifacts, adapters, prototype methodology, corpus
  manifests, identity register and candidate status without modifying anything.
- Confirmed both RTF wheels can be loaded sequentially in one process with
  module isolation.
- Confirmed available environment (Python 3.12, numpy, pytest, torch; no
  plotting/data-frame libraries) and selected dependency-free SVG charts.

## Phase 1 — Shared infrastructure (complete)

- `tbaf_common/hashing.py`, `jsonio.py`, `validation.py`, `integrity.py`,
  `context.py`, `environment.py`, `runrecord.py`, `documents.py`, `errors.py`.
- Tests: `tests/test_common.py` (known SHA vector, canonical JSON, seal/verify,
  tamper detection, schema validation edge cases, LF/CSV rules, code-hash
  exclusions, run-record failure capture).

## Phase 2 — Corpus (complete)

- `corpus/manifest.py`, `corpus/run.py`.
- Records provenance, rights basis, source URL, split statistics, cross-split
  overlap, upstream hash verification and excluded candidates.
- Tests: `tests/test_corpus.py` (split sizes, rights, upstream check, overlap,
  excluded rights-unknown candidate, schema validation, seal verification).

## Phase 3 — Tokenizer adapters and identity (complete)

- `tokenizer_adapters/base.py`, `wheel.py`, `rtf_adapter.py`, `aww_adapter.py`,
  `local_refs.py`, `reference_char.py`, `vendor/bpe_tokenizer.py`,
  `registry.py`, `run.py`.
- Identity evidence records explicit artifact hashes, versions, vocabulary and
  declared capabilities for `rtf_published`, `rtf_candidate`, `aww_candidate`,
  `bpe_reference` and `char_reference`.
- Tests: `tests/test_adapters.py` (sequential RTF load isolation, structured vs
  source-text decode, native OOV supplement, BPE byte fallback, char unseen
  character loss, AWW NFC contract, vocab composition, artifact hash mismatch,
  missing artifact, unsupported operation, identity hash recomputation).

## Phase 4 — Intrinsic metrics (complete)

- `intrinsic_metrics/metrics.py`, `run.py`.
- Measures fertility, UNK rate, source-word OOV, byte coverage, preservation,
  round trip and normalization with explicit statuses.
- Tests: `tests/test_intrinsic.py` (measured BPE metrics, char loss, AWW OOV,
  RTF not-supported round trip, RTF native OOV supplement, explicit
  NOT MEASURED fields, empty-input handling, similarity helpers, CSV/JSON
  consistency).

## Phase 5 — Performance (complete)

- `performance/bench.py`, `run.py`.
- Records ≥5 measured runs, warm-up exclusion, nearest-rank percentiles,
  throughput, `tracemalloc` peaks, scaling and within-process determinism.
- Tests: `tests/test_performance.py` (nearest-rank percentiles, dispersion,
  sample counts, scaling guard, configured minimum runs, evidence consistency,
  CSV row/hash integrity).

## Phase 6 — Robustness (complete)

- `robustness/probes.py`, `child_encode.py`, `run.py`.
- Records invalid IDs, malformed state, adversarial input, unsupported
  operations, repeated cycles, cross-process determinism and findings.
- Tests: `tests/test_robustness.py` (invalid-ID recording, unexpected
  acceptances preserved, malformed state, input failures preserved,
  unsupported operations explicit, repeated cycles, finding summaries, sealed
  evidence integrity).

## Phase 7 — Charts (complete)

- `charts/svg.py`, `charts/build.py`.
- Dependency-free SVG; hash-verified inputs; per-chart source/script/config
  hashes; failed attempts preserved with tracebacks.
- Tests: `tests/test_charts.py` (valid SVG and markup escaping, NOT MEASURED
  labels, line/status renderers, numeric helper rules, chart evidence and source
  hash verification, schema validation).

## Phase 8 — Reports and acceptance (complete)

- `reports/build.py`, `reports/acceptance.py`.
- Report separates measured results, interpretation, hypotheses, limitations,
  NOT MEASURED items, unanswered questions and reproducibility.
- Acceptance consumes real JUnit results and verifies all seals/hashes.
- Tests: `tests/test_reports_acceptance.py` (JUnit parsing and missing-file
  behaviour, report/acceptance consistency and hash, measured/interpretation
  separation, no-winner phrasing, complete/partial verdicts, schema validation).

## Phase 9 — Preregistration (complete)

- `preregistration.py` locks protocol, config and corpus hashes; drift raises
  `PreregistrationDriftError`; deviations require an explicit reason and are
  appended with old/new hashes.
- Tests: `tests/test_preregistration.py` (lock creation/reuse, protocol drift,
  mandatory reason, recorded deviation, config drift, real lock consistency).

## Phase 10 — Schemas (complete)

- `schemas/*.schema.json` for every sealed evidence document, run ledger and
  acceptance.
- Tests: `tests/test_schemas.py` (schema validity, config conformance,
  evidence-to-schema conformance, run-ledger accept/reject, no winner/aggregate
  fields).

## Phase 11 — Model behaviour interface (complete, interface only)

- `model_behavior/interface.py`, `MODEL_BEHAVIOR_CONFIG_SCHEMA.json`, `README.md`.
- `run()` always raises; `execution_status()` is `INTERFACE_ONLY`.
- Tests: `tests/test_model_behavior.py` (status, unconditional refusal,
  authorization cannot unlock execution, schema validation, <3 seeds rejected,
  no training code).

## Phase 12 — Pipeline and acceptance (complete)

- `run_all.py` executes preregistration → corpus → identity → intrinsic →
  performance → robustness → charts → reports → pytest → acceptance →
  `MANIFEST.sha256`.
- `--clean` removes only TBAF-generated outputs inside the TBAF project root.
- Run ledger records stages, status, environment, hardware and hashes.
- Tests: `tests/test_docs.py` (required deliverables and content) plus the full
  suite executed by the pipeline.

## Current status

The authoritative status is the acceptance verdict produced from real evidence
and real tests, written to `reports/ACCEPTANCE.md` and
`evidence/reports/acceptance.json`. It is one of:

- `TBAF_IMPLEMENTATION_COMPLETE` — all modules sealed and complete, all hashes
  match, all tests pass.
- `TBAF_IMPLEMENTATION_PARTIAL` — anything missing, unsealed, mismatched or
  failing, with explicit blockers.

## Known limitations (by design, not defects)

- RTF source-text round trip is `NOT SUPPORTED` (structured atom decode).
- Byte coverage is `NOT MEASURED` for RTF and AWW (no byte-fallback contract).
- Source-word OOV is `NOT APPLICABLE` to compositional tokenizers.
- Memory is `tracemalloc` Python allocation, not process RSS.
- Corpus is single-domain; no cross-domain generalisation claim is made.
- Latency is host-dependent microbenchmark data, not a transferable
  performance claim.
- Downstream model behaviour is `NOT MEASURED` (separate, unauthorized
  workstream).

## Remaining work (out of TBAF scope)

- Authorized downstream model-behaviour study (separate config, ≥3 seeds).
- A second rights-cleared domain corpus for cross-domain claims.
- Additional hosts for transferable latency claims.
- A licensed byte-fallback contract before any byte-coverage claim for RTF/AWW.
