# TBAF — Tokenizer Benchmarking and Analysis Framework

TBAF is an independent, reproducible framework for measuring **intrinsic
properties of tokenizers**. It measures tokenization behaviour, performance and
robustness, preserves raw evidence, and generates hash-verified charts and
reports.

TBAF **never declares a winner**, **never computes an aggregate score** across
tokenizer-intrinsic metrics, and **never combines** tokenizer-intrinsic results
with downstream model behaviour. Missing measurements are reported as
`NOT MEASURED`, `NOT SUPPORTED` or `NOT APPLICABLE` — never as zero.

## Scope

TBAF answers questions such as:

- How many tokens does a tokenizer emit per 100 source words?
- What is the unknown/out-of-vocabulary rate, and on what basis?
- Does the tokenizer preserve bytes, characters or word forms?
- Is a declared round-trip contract actually satisfied?
- How fast are encode/decode, and with what dispersion?
- How does the tokenizer behave on malformed or adversarial input?
- Are identities, artifacts and evidence reproducible from hashes?

## Non-goals and hard boundaries

- TBAF does **not** modify RTF, NRTF or AWW product code.
- TBAF does **not** overwrite prototype or historical evidence.
- TBAF does **not** publish anything.
- TBAF does **not** train, fine-tune, calibrate, evaluate or run inference.
- TBAF does **not** declare a winner or compute an aggregate tokenizer score.
- TBAF does **not** convert unavailable data into zero.
- TBAF does **not** silently fall back to a different tokenizer or artifact.

Downstream model behaviour lives in a separate, interface-only workstream
(`model_behavior/`). Its `run()` always raises `ModelBehaviorNotAuthorized`.

## Quick start

Requirements: Python 3.12+, `pytest`. No plotting or data-frame library is
required; charts are dependency-free SVG.

Run the entire pipeline from the project root:

```powershell
py -3 run_all.py --clean
```

The runner enforces the preregistration lock, executes every stage in order,
runs the test suite, builds the acceptance verdict, writes
`evidence/run_ledger.json`, and finally writes `MANIFEST.sha256`.

Individual stages can also be invoked programmatically, for example:

```python
from tbaf_common.context import load_context
from tokenizer_adapters.registry import load_adapter
from tbaf_common.documents import documents_for_split

ctx = load_context(hash_code=False)
definition = next(a for a in ctx.config["arms"] if a["arm_id"] == "bpe_reference")
adapter = load_adapter(ctx, definition)
with adapter:
    adapter.fit(documents_for_split(ctx, "train"))
    ids = adapter.encode("hello world")
    print(ids, adapter.decode(ids))
```

## Repository layout

```
TBAF/
├── README.md                      this file
├── ARCHITECTURE.md                module and data-flow design
├── DEVELOPMENT_PLAN.md            module development and verification status
├── PREREGISTRATION_PROTOCOL.md    locked measurement protocol (v1.0.0)
├── CONFIG_SCHEMA.json             run-configuration schema
├── configs/tbaf_config.json       authoritative run configuration
├── preregistration.py             lock + drift/deviation enforcement
├── run_all.py                     end-to-end pipeline runner
├── corpus/                        provenance, splits, statistics
├── tokenizer_adapters/            identity-separated adapters + local refs
├── intrinsic_metrics/             intrinsic quality measurements
├── performance/                   latency, throughput, memory, scaling
├── robustness/                    invalid/malformed/adversarial probes
├── charts/                        dependency-free SVG generation
├── reports/                       Markdown report + acceptance verdict
├── model_behavior/                interface-only downstream workstream
├── schemas/                       JSON Schemas for sealed evidence
├── tests/                         unit, integration, failure and schema tests
└── evidence/                      sealed, machine-readable evidence
```

## Evidence outputs

All machine-readable outputs are written under `evidence/` and sealed with the
run ID, configuration hash, code hash, input hashes and a payload hash.

| Evidence | Meaning |
| --- | --- |
| `corpus/corpus_manifest.json` | Provenance, rights basis, split statistics, hashes |
| `tokenizer_identity/tokenizer_identity.json` | Per-arm identity, artifact hashes, vocab/config |
| `intrinsic/tokenizer_quality.{json,csv}` | Intrinsic measurements per arm and split |
| `performance/performance_raw.{json,csv}` | Latency, throughput, memory, scaling samples |
| `robustness/robustness.json` | Invalid/malformed/adversarial probes and findings |
| `charts/chart_manifest.json` | Chart source/hash/script/config provenance |
| `reports/report_manifest.json` | Report hash and measured/interpreted separation |
| `preregistration_lock.json` | Locked config/protocol/corpus hashes |
| `run_ledger.json` | Pipeline stages, status, environment, hardware |
| `tests/junit.xml` | Actual test results consumed by acceptance |
| `reports/acceptance.json` | Implementation verdict and blockers |

`MANIFEST.sha256` is written last and lists every produced file with its
SHA-256.

## Reproducibility contract

Every run records, at minimum:

- run ID and timestamps;
- configuration hash (canonical JSON) and configuration-file hash;
- code hash over source, schemas, docs and configuration;
- tokenizer identity hash per arm and an overall identity hash;
- corpus manifest hash;
- environment (Python, platform, packages) and hardware observations;
- command, exit code and status.

Re-running with a different configuration, protocol or corpus raises
`PreregistrationDriftError`. To record an intentional deviation, pass:

```powershell
py -3 run_all.py --allow-protocol-deviation --deviation-reason "reason"
```

The deviation (old and new hashes, reason, time, run ID) is appended to the
lock; it is never a silent overwrite.

## Measurement conventions

- **Fertility** is tokens per 100 source words, including specials.
- **Unknown token rate** is emitted UNK IDs divided by emitted tokens.
- **Source-word OOV** is a closed-vocabulary measure; it is
  `NOT APPLICABLE` to compositional tokenizers.
- **Byte coverage** is reported only against a declared byte-fallback contract.
- **Round trip** respects each adapter's declared contract:
  - RTF: structured atom decode; source-text round-trip is `NOT SUPPORTED`.
  - AWW: NFC/whitespace-normalized text.
  - BPE: exact text; char reference: exact only for seen characters.
- **Latency** uses `time.perf_counter_ns`, warm-up runs, at least five measured
  runs, and nearest-rank p50/p95/p99.
- **Memory** is a `tracemalloc` Python allocation peak, not process RSS.
- **Robustness** records expected errors as observations and unexpected
  acceptances as findings; nothing is suppressed.

## Status

The current verdict is produced by `reports/acceptance.py` from real evidence
and real test results, and is written to `reports/ACCEPTANCE.md` and
`evidence/reports/acceptance.json`. The only permitted verdicts are
`TBAF_IMPLEMENTATION_COMPLETE` and `TBAF_IMPLEMENTATION_PARTIAL`.

## No-winner policy

No tokenizer is declared best, winning or ranked. Charts and tables present
measurements side by side and explicitly mark unavailable cells. Consumers must
interpret results with the stated limitations and confounders, including
single-domain corpus, host-dependent latency and interface-only model
behaviour.
