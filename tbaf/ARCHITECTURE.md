# TBAF Architecture

This document describes module boundaries, data flow, identity separation,
sealing, and the guarantees that keep tokenizer-intrinsic evidence separate
from downstream model behaviour.

## Design principles

1. **Read-only with respect to products.** TBAF never writes to RTF, NRTF or
   AWW product code, published wheels, prototype evidence or historical
   evidence.
2. **Add-only evidence.** All TBAF outputs live under `TBAF/evidence/` (plus
   generated charts and reports inside TBAF).
3. **Identity before measurement.** Every arm is bound to an explicit adapter,
   artifact path and SHA-256 before it is measured.
4. **Failures are data.** A failed probe is recorded with its error type and
   traceback. Unsupported operations are `NOT SUPPORTED`, not successes.
5. **No fabricated values.** Missing data is `NOT MEASURED`; inapplicable data
   is `NOT APPLICABLE`; no missing value becomes zero.
6. **No winner, no aggregate.** There is no scoring function that combines
   metrics into a ranking.
7. **Preregistration precedes measurement.** Config, protocol and corpus hashes
   are locked before any stage runs.
8. **Raw evidence is the source of truth.** JSON and CSV outputs carry hashes;
   charts and reports are derived and must verify against them.

## Module map

```
tbaf_common/        shared hashing, IO, validation, sealing, run records
corpus/             provenance, splits, statistics, overlap
tokenizer_adapters/ adapters, wheel isolation, local references, identity
intrinsic_metrics/  fertility, UNK/OOV, coverage, preservation, round trip
performance/        latency percentiles, throughput, memory, scaling
robustness/         invalid IDs, malformed state, adversarial input, processes
charts/             dependency-free SVG renderers and chart provenance
reports/            Markdown report and acceptance verdict
model_behavior/     interface-only downstream contract
schemas/            JSON Schemas for every sealed document
tests/              unit, integration, failure, schema and hash tests
```

## Shared infrastructure (`tbaf_common/`)

- `hashing.py` — canonical JSON hashing, file hashing, code hashing.
- `jsonio.py` — canonical JSON/CSV writing with LF line endings and explicit
  missing-value tokens.
- `validation.py` — a small JSON-Schema subset validator (types, required,
  additionalProperties, enum, const, anyOf, pattern, minimum/minItems, …).
- `integrity.py` — canonical sealing (`seal`) and verification (`verify`) with
  payload hash, run ID, config/code hashes and input hashes.
- `context.py` — loads and validates `configs/tbaf_config.json`; resolves
  workspace artifacts and project paths.
- `environment.py` — environment/hardware capture.
- `runrecord.py` — run records and traceback-preserving failure records.
- `documents.py` — split loading and fixed-word-window documents.

Sealing rule: a document is hashed over its payload with the integrity block
removed; verification recomputes and compares. Tampering raises
`HashMismatchError`.

## Data flow

```
configs/tbaf_config.json
        │
        ▼
preregistration.ensure_lock  ──► evidence/preregistration_lock.json
        │
        ▼
corpus.run                   ──► evidence/corpus/corpus_manifest.json
        │
        ▼
tokenizer_adapters.run       ──► evidence/tokenizer_identity/tokenizer_identity.json
        │
        ▼
intrinsic_metrics.run        ──► evidence/intrinsic/tokenizer_quality.{json,csv}
        │
        ├──────────────► performance.run ──► evidence/performance/performance_raw.{json,csv}
        │
        └──────────────► robustness.run  ──► evidence/robustness/robustness.json
        │
        ▼
charts.run                   ──► charts/*.svg + evidence/charts/chart_manifest.json
        │
        ▼
reports.run                  ──► reports/TBAF_REPORT.md + evidence/reports/report_manifest.json
        │
        ▼
pytest                       ──► evidence/tests/junit.xml
        │
        ▼
reports.acceptance.run       ──► reports/ACCEPTANCE.md + evidence/reports/acceptance.json
        │
        ▼
MANIFEST.sha256
```

Each downstream stage verifies the seals and hashes of its inputs. Charts, for
example, refuse to render unless the intrinsic/performance/robustness evidence
is sealed and the raw CSVs match their recorded hashes.

## Adapter identity and isolation

`tokenizer_adapters/base.py` defines the adapter contract:

- `load()`, `fit(documents)`, `encode(text)`, `decode(ids)`;
- `vocab_size()`, `vocab()`, `special_ids()`, `unknown_id()`;
- `vocab_composition()`, `word_form_support()`, `supports(operation)`;
- `round_trip(text)`, `declared_round_trip()`, `surface_text(ids)`;
- `state_hash()`, `save(path)`, `load_state(path)`.

`tokenizer_adapters/wheel.py` extracts a wheel into an isolated directory,
verifies the wheel SHA-256 and each extracted member hash, and loads it without
leaving the package on `sys.path` after the adapter closes.

The published RTF (`0.2.1`) and candidate RTF (`0.2.2rc1`) share the top-level
`rtf` module name. They are therefore loaded **sequentially** with `rtf*` purged
before and after each load. They are never interleaved in one process. The
adapter records this isolation as part of its identity.

Local references:

- `vendor/bpe_tokenizer.py` — byte-level BPE, fitted on the training split only.
- `reference_char.py` — character-level reference with a closed vocabulary;
  unseen characters map to `UNK` and decode to U+FFFD (recorded as lossy).

Identity evidence (`tokenizer_identity.json`) records, per arm: adapter, role,
version, artifact path/hash, package, vocab size, special IDs, config, declared
capabilities, isolation notes and a per-arm identity hash. An overall identity
hash covers all arms.

## Intrinsic metrics

`intrinsic_metrics/metrics.py` measures, per arm and split:

- tokens, tokens/100 words, tokens/byte, bytes/token;
- UNK token rate with an explicit status;
- source-word OOV with category breakdown (closed-vocabulary arms only);
- byte coverage (only under a declared byte-fallback contract);
- character/word-form preservation and multiset F1;
- exact round-trip per the declared contract;
- normalization effects.

`intrinsic_metrics/run.py` writes a long CSV and a sealed JSON. Cells that are
unavailable are written as `NOT MEASURED`/`NOT SUPPORTED`/`NOT APPLICABLE`,
and every row lists its `not_measured_fields`.

## Performance

`performance/bench.py` records per-document encode/decode latency over
configured measured runs (minimum five), excludes warm-up runs, computes
nearest-rank p50/p95/p99, throughput, `tracemalloc` peaks, length scaling and
within-process determinism. `performance/run.py` writes raw samples to CSV and
a sealed summary to JSON, including hardware, environment and methodology.

## Robustness

`robustness/probes.py` probes:

- invalid token IDs (negative, huge, wrong type, float, bool, null);
- malformed serialized state (empty, truncated, non-JSON, scalar, null, wrong
  version, duplicate IDs);
- empty, large, long-word and adversarial Unicode inputs (NFC/NFD, emoji ZWJ,
  RTL, combining marks, control characters, mixed scripts, invalid surrogate);
- unsupported operations;
- repeated encode/decode determinism;
- cross-process encode determinism via a fresh child process.

Expected rejections are observations. Unexpected acceptances and input failures
are recorded as findings. Nothing is suppressed.

## Charts

`charts/svg.py` renders bar charts, line charts and status matrices as SVG with
text escaping and explicit `NOT MEASURED` labels. `charts/build.py` verifies
input seals and hashes, records source files/hashes, script hash and config hash
per chart, and preserves failed attempts with tracebacks. A failed chart
produces no SVG and is recorded in `failures`.

## Reports and acceptance

`reports/build.py` produces a research-quality Markdown report that separates:

- measured intrinsic results;
- measured performance results;
- measured robustness results;
- interpretation;
- hypotheses (not tested here);
- limitations and confounders;
- `NOT MEASURED` items;
- unanswered questions;
- evidence integrity;
- reproducibility.

`reports/acceptance.py` verifies module seals, CSV hashes, chart hashes and the
report hash, parses the JUnit test results, and emits
`TBAF_IMPLEMENTATION_COMPLETE` only when all modules are sealed/complete, all
hashes match and all tests pass. Otherwise it emits
`TBAF_IMPLEMENTATION_PARTIAL` with explicit blockers.

## Model behaviour boundary

`model_behavior/` defines an independent configuration schema and identity
contract (study, authorization, dataset, model, training seeds, evaluation,
evidence directory). `load_model_behavior_config()` enforces schema validity and
at least three seeds. `run()` always raises `ModelBehaviorNotAuthorized`.
`execution_status()` reports `INTERFACE_ONLY`, no training/inference, and
`results: null`. TBAF never reports model-behaviour metrics as measured.
