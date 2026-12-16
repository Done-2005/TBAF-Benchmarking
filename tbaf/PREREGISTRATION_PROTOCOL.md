# TBAF Preregistration Protocol

- **Protocol version:** 1.0.0
- **Task:** `RTF_NRTF_PHASE5_DEFECT_RESOLUTION_001`
- **Framework:** Tokenizer Benchmarking and Analysis Framework (TBAF)
- **Status:** locked before measurement by `run_all.py`
- **Lock artifact:** `evidence/preregistration_lock.json`

## 1. Purpose and scope

TBAF measures **intrinsic tokenizer properties** and **implementation-level
performance and robustness** on a declared corpus. It does not measure
downstream model behaviour, does not train or evaluate models, does not publish
artifacts, and does not declare a winning tokenizer.

This protocol fixes the measurement plan before results are produced. The
configuration file `configs/tbaf_config.json` is the machine-readable source of
the parameters below; this document is the human-readable protocol. Their
hashes are recorded in the preregistration lock.

## 2. Research questions

Descriptive questions only:

1. How many tokens does each declared tokenizer identity emit per 100 source
   words, per source byte, and per UTF-8 byte on the declared splits?
2. What is each tokenizer's emitted unknown-token rate, and where applicable,
   its closed-vocabulary source-word OOV rate and category breakdown?
3. Which declared round-trip contracts are measurable, which fail on the
   measured text, and which are not supported?
4. What byte coverage and word-form preservation follow from each declared
   contract?
5. What are the encode/decode latency distributions, throughput, Python
   allocation peaks, and input-length scaling on the declared host?
6. How do the declared identities behave under invalid IDs, malformed state,
   empty/large inputs, Unicode and adversarial Unicode, unsupported operations,
   repeated cycles and a fresh process?

No confirmatory hypothesis test or ranking is preregistered.

## 3. Fixed corpus and fit protocol

- **Dataset:** `tinyshakespeare_experiment_subset_v1`; single domain
  `english_literature_drama`; public-domain source.
- **Splits:** `train`, `validation`, `test`, copied byte-for-byte from the
  prototype's processed corpus.
- **Fitting split:** `train` only. No evaluation split is used for fitting.
- **Document unit:** fixed 32-word window built with `str.split()`.
- **Corpus manifest:** every split SHA-256, size, statistics, provenance and
  train-to-evaluation vocabulary overlap are recorded before tokenizer
  measurement.
- **Excluded data:** `datasets/external` is excluded because rights and
  provenance are not established. It is recorded as `NOT INCLUDED`, never as
  measured data.

## 4. Fixed tokenizer identities

| Arm | Role | Identity status |
| --- | --- | --- |
| `rtf_published` | published baseline | published immutable `0.2.1` wheel |
| `rtf_candidate` | candidate | candidate `0.2.2rc1`, not published |
| `aww_candidate` | candidate | experimental AWW `0.1.0`, not canonical |
| `bpe_reference` | reference | local byte-BPE benchmark reference |
| `char_reference` | reference | local character benchmark reference |

Each identity is loaded from its declared artifact, hash-verified, fitted on the
declared training split, and recorded separately. A missing artifact, hash
mismatch or load failure is a recorded failure. **There is no fallback
tokenizer.** Published, candidate and reference identities are never merged.

## 5. Fixed intrinsic metric definitions

- **Word:** one `str.split()` token of the declared split.
- **Document:** one fixed 32-word window.
- **Tokens:** all emitted token IDs, including EOS and other specials.
- **Tokens per 100 words:** `100 × emitted tokens / source words`.
- **Tokens per byte:** emitted tokens divided by UTF-8 source bytes.
- **Bytes per token:** UTF-8 source bytes divided by emitted tokens.
- **Unknown-token rate:** emitted IDs equal to the adapter's declared UNK ID,
  divided by emitted tokens.
- **Source-word OOV:** for closed whole-word vocabularies only, the fraction of
  unique source word types absent from the fitted vocabulary, plus category
  breakdown and occurrence-weighted rate. It is `NOT APPLICABLE` where the
  tokenizer is compositional or atom-based; it is never reported as zero.
- **Byte coverage:** defined only for a declared byte-fallback contract, where it
  is 1.0 by construction. Otherwise `NOT MEASURED`.
- **Word-form coverage:** defined only for closed whole-word vocabularies;
  otherwise `NOT APPLICABLE`.
- **Round trip:** measured only under the adapter's **declared contract**:
  - RTF: structured atom decode; source-text round-trip `NOT SUPPORTED`.
  - AWW: NFC/whitespace-normalised text with explicit `<unk>`.
  - BPE: exact source text.
  - Char: exact source text only if every character was seen in fitting.
  - RTF character metrics use a derived value-only surface and are labelled as
    such; they are not a round-trip claim.

Unsupported operations are never converted into successful measurements or
zero values.

## 6. Fixed performance protocol

- Split: `test`.
- Runs: 7 (minimum 5). Warm-up runs: 2, excluded from statistics.
- Unit: one fixed-window document per sample.
- Percentiles: nearest-rank on sorted samples; p95/p99 use `ceil(n·p) − 1`.
- Timers: `time.perf_counter_ns`.
- Memory: `tracemalloc` peak Python allocation during a full-split encode and
  decode; explicitly **not** process RSS.
- Scaling lengths: 8, 16, 32, 64, 128, 256 words; 15 repeats each.
- Environment and hardware are recorded with each performance document.
- Microbenchmark results are host-dependent and are not transferable
  performance claims.

## 7. Fixed robustness protocol

- Invalid IDs include negative, out-of-range, wrong-type, boolean and null
  values.
- Valid state is saved and reloaded, then malformed states are probed: empty,
  truncated, non-JSON, scalar, null, wrong version, duplicated/contradictory
  IDs.
- Input probes include empty, whitespace-only, single word, NFC, NFD, emoji ZWJ,
  RTL Arabic, combining marks, control characters, a 1000-character word, mixed
  scripts, a lone surrogate and a repeated large input.
- Unsupported operations are checked against declared capabilities.
- Repeated encode/decode cycles check within-process determinism.
- A fresh Python child process with `PYTHONHASHSEED=0` checks cross-process
  determinism.
- Every expected error, unexpected error, unexpected acceptance and traceback is
  preserved. Findings are observations, not a severity or quality score.

## 8. Fixed analysis and reporting rules

1. Raw JSON/CSV outputs are the source of truth; charts and the report are
   derived artifacts.
2. Report measured results separately from interpretation, hypotheses,
   limitations, confounders, unanswered questions and NOT MEASURED items.
3. Never convert a missing measurement into zero.
4. Never compute an aggregate score across tokenizers or across metric families.
5. Never combine tokenizer-intrinsic metrics with downstream model-behaviour
   metrics.
6. Never declare a winner.
7. Report sample counts, dispersion and hardware with performance results.
8. Use at least 5 latency runs and at least 3 seeds for any future downstream
   model study.

## 9. Evidence integrity and lock

`run_all.py` writes `evidence/preregistration_lock.json` **before** the first
measurement. The lock contains:

- config SHA-256,
- protocol SHA-256,
- combined protocol/config SHA-256,
- corpus split hashes,
- run ID and timestamp,
- deviation list (empty at first lock).

Every subsequent stage verifies the seal of its inputs. On a later run, a
config or protocol hash mismatch aborts the pipeline unless an explicit
deviation is recorded with `--allow-protocol-deviation --deviation-reason`.
Deviations are appended with old/new hashes and a reason; they are never
silently overwritten.

Each evidence document is sealed with run ID, config hash, code hash, input
hashes and a payload self-hash. `MANIFEST.sha256` is written last.

## 10. Downstream model-behaviour separation

`model_behavior/` is an interface only. It has an independent configuration
schema, authorization fields, dataset/model identities, a minimum of three
seeds and a separate evidence directory. `model_behavior.run()` always raises;
no training, inference, calibration or evaluation is executed. Model behaviour
is reported as `NOT MEASURED`.

## 11. Limitations fixed in advance

- One small, single-domain public-domain corpus; no cross-domain claim.
- Fixed word-window convention affects token counts.
- Token counts include specials.
- Implementations differ in language and optimization; latency is not
  implementation-neutral.
- One host and environment for performance.
- `tracemalloc` is not process RSS.
- No statistical significance testing; descriptive statistics only.
- No downstream model evidence.

## 12. Acceptance of the framework itself

TBAF implementation acceptance is based on real tests and evidence, not
imports or type-checking alone. The acceptance report records modules, tests
passed/failed, missing capabilities, reproducibility, evidence integrity and
remaining work, and returns only `TBAF_IMPLEMENTATION_PARTIAL` or
`TBAF_IMPLEMENTATION_COMPLETE`.
