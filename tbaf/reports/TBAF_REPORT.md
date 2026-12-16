# TBAF Tokenizer-Intrinsic Benchmark Report

Tokenizer-intrinsic benchmarking and analysis only. This report contains no downstream model-behaviour measurement, no aggregate quality score, and no winner declaration.

## Document control

| Field | Value |
| --- | --- |
| Report run ID | tbaf-20261213T050535Z-607ee1de |
| Generated at (UTC) | 2026-12-13T05:09:19+00:00 |
| Protocol version | 1.0.0 |
| Config SHA-256 | 5610a896cce51f69e82effdf5582552c49dc7bdef7ca7eff6e22ecc295166092 |
| Code SHA-256 | f726564d5469f93ea3225428f8df3da8fe36a438a1d4938847c03c9a60aeb3ac |
| Corpus manifest SHA-256 | f34668822165119674713215383b977bbf5b219a0e1ddee8b97353eb532c32da |
| Tokenizer identity SHA-256 | 3c57b0fcd8f7f6ecdb47948d8893f5d0afe5df61792e465f85e9a3e7481724f7 |
| Overall identity SHA-256 | 3325dae0ab235a9ec32f67b213aaec513498c404885df1cc15d192f186c64f1e |
| Intrinsic JSON SHA-256 | 52a560ccf36fb33788328416502316ca05a51efbc8b851ac36290b6af585082b |
| Intrinsic CSV SHA-256 | a030f35eeb9de6cc5d7616b5dbfafd19586986f0d7f20067837cb06584544517 |
| Performance JSON SHA-256 | d91d7f65234d7f96811c7dbc1f4f89665dc48120cd401fcef15e97c7cb80bd11 |
| Performance CSV SHA-256 | d0b8d7db4af7cf6d6fd4548e5306d67be89f8a4f25010ce4eaba083c74379b8c |
| Robustness JSON SHA-256 | 3f49c3fed21651e4a4d98338779c65fe76142222d60e327210fce8ad23657b4b |
| Chart manifest SHA-256 | 9bda83a5bdb4c99f2665c219a8e896e9a2e014c370dd39b15e92f5c1507b4842 |

Raw machine-readable evidence is the source of truth. Charts and this report are derived artifacts.

## Scope and preregistered protocol

The unit of measurement is a fixed word window of 32 whitespace-delimited words. All tokenizers are fitted on the `train` split only. Intrinsic metrics are reported for the `train, validation, test` splits, with `test` designated as the primary reporting split. Performance is measured on the `test` split over 7 runs after 2 warm-up runs. No test split is used for fitting.

The following outcomes were fixed before measurement: tokenizer-intrinsic metrics and downstream model-behaviour metrics are never combined; no aggregate score is computed; a missing capability is reported as NOT SUPPORTED, NOT APPLICABLE or NOT MEASURED and is never converted to zero.

## Corpus

| Split | Words | Characters | Unique words | Bytes | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| test | 1200 | 6711 | 618 | 6711 | fd39642b93f31c6f919e754828c760733008cc51d81cbabc50494768d0e316e7 |
| train | 9600 | 53183 | 3202 | 53183 | b56169677a09ecf2e8c31b88b2df40f1c889e545945da712aaffb3d850a26d16 |
| validation | 1200 | 6479 | 555 | 6479 | a39996815f6706d406cc0f029313a50e375dcfadd31a992b03f216e5d36022c0 |

Source: TinyShakespeare (Karpathy char-rnn input.txt) experiment subset (public-domain Shakespeare text). Rights basis: Public-domain source text; no third-party corpus rights asserted. Declared domain labels: english_literature_drama. Upstream raw hash verification status: checked.

Train-to-evaluation word-form overlap (a corpus property, not a tokenizer property):

| Split | Types | Types unseen in train | Type OOV rate | Tokens | Tokens unseen in train | Token OOV rate |
| --- | --- | --- | --- | --- | --- | --- |
| test | 618 | 279 | 0.4515 | 1200 | 311 | 0.2592 |
| validation | 555 | 231 | 0.4162 | 1200 | 250 | 0.2083 |

Excluded candidates: datasets/external (NOT INCLUDED: Rights, provenance and licensing not established in the repository; excluded from measurement until a rights determination exists.).

## Tokenizer identities

| Arm | Role | Version | Identity status | Artifact SHA-256 | Hash | Vocab | Vocab SHA-256 | Declared round-trip | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rtf_published | published_baseline | 0.2.1 | PUBLISHED_IMMUTABLE_BASELINE | 143e77ba1f5c1991… | MATCH | 2430 | cd7cbd08f2e05a3b… | structured_atom_decode | NOT SUPPORTED |
| rtf_candidate | candidate | 0.2.2-rc1 | CANDIDATE_NOT_RELEASED | e1ffdb9bbf8e6289… | MATCH | 2423 | eb4c6944492c9bc2… | structured_atom_decode | NOT SUPPORTED |
| aww_candidate | candidate | 0.1.0 | NOT_CANONICAL_EXPERIMENTAL_CANDIDATE | 4195c8685e1e59fb… | MATCH | 3205 | d38257e6b990f26d… | nfc_whitespace_normalized_text | MEASURED |
| bpe_reference | reference | 1.0.0 | BENCHMARK_REFERENCE_NOT_PRODUCT | f454c166d60b15fe… | MATCH | 2048 | 358b6bc1acdda1c2… | exact_source_text | MEASURED |
| char_reference | reference | 1.0.0 | BENCHMARK_REFERENCE_NOT_PRODUCT | 2bbca865f3014e94… | MATCH | 61 | 5eedf5ffc01e1e19… | exact_source_text_if_all_characters_seen | MEASURED |

Published, candidate and reference identities are kept separate. Each identity was loaded from its declared artifact, hash-verified, and fitted on the declared training split. Failures are recorded in `evidence/tokenizer_identity/tokenizer_identity.json`; there is no fallback tokenizer.

## Measured intrinsic results

Tokens include every emitted ID, including EOS and other specials. A word is a `str.split()` token of the declared split. `source_word_oov` is a closed-vocabulary measure and is NOT APPLICABLE to compositional tokenizers. Byte coverage is only defined for tokenizers that declare a byte-fallback contract.

### Split: `train`

| Arm | Tokens | Tokens/100 words | Tokens/byte | Bytes/token | UNK token rate | Round-trip contract status | Exact round-trip rate | Char multiset F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rtf_published | 23894 | 248.896 | 0.45183 | 2.2132 | 0 | NOT SUPPORTED | NOT MEASURED | 0.9785 |
| rtf_candidate | 23894 | 248.896 | 0.45183 | 2.2132 | 0 | NOT SUPPORTED | NOT MEASURED | 0.9785 |
| aww_candidate | 9900 | 103.125 | 0.18721 | 5.3417 | 0 | MEASURED | 1.0000 | 1.0000 |
| bpe_reference | 14464 | 150.667 | 0.27351 | 3.6562 | 0 | MEASURED | 1.0000 | 1.0000 |
| char_reference | 53183 | 553.990 | 1.00567 | 0.9944 | 0 | MEASURED | 1.0000 | 1.0000 |

| Arm | Byte coverage status | Byte coverage | Word-form coverage status | Word-form coverage | Source-word OOV status (token rate) |
| --- | --- | --- | --- | --- | --- |
| rtf_published | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| rtf_candidate | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| aww_candidate | NOT MEASURED | NOT MEASURED | MEASURED | 1.0000 | MEASURED (0) |
| bpe_reference | MEASURED_BY_CONSTRUCTION | 1.0000 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| char_reference | MEASURED | 1.0000 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |

Unknown-token rates use each adapter's declared UNK ID. `NOT APPLICABLE` means the concept does not exist for that tokenizer; `NOT MEASURED` means the capability was absent or undefined. Neither is zero.

### Split: `validation`

| Arm | Tokens | Tokens/100 words | Tokens/byte | Bytes/token | UNK token rate | Round-trip contract status | Exact round-trip rate | Char multiset F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rtf_published | 2984 | 248.667 | 0.46328 | 2.1585 | 0.0556 | NOT SUPPORTED | NOT MEASURED | 0.8435 |
| rtf_candidate | 2984 | 248.667 | 0.46328 | 2.1585 | 0.0553 | NOT SUPPORTED | NOT MEASURED | 0.8438 |
| aww_candidate | 1238 | 103.167 | 0.19221 | 5.2027 | 0.2019 | MEASURED | 0 | 0.8002 |
| bpe_reference | 1881 | 156.750 | 0.29204 | 3.4242 | 0 | MEASURED | 1.0000 | 1.0000 |
| char_reference | 6479 | 539.917 | 1.00590 | 0.9941 | 0 | MEASURED | 1.0000 | 1.0000 |

| Arm | Byte coverage status | Byte coverage | Word-form coverage status | Word-form coverage | Source-word OOV status (token rate) |
| --- | --- | --- | --- | --- | --- |
| rtf_published | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| rtf_candidate | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| aww_candidate | NOT MEASURED | NOT MEASURED | MEASURED | 0.5838 | MEASURED (0.2083) |
| bpe_reference | MEASURED_BY_CONSTRUCTION | 1.0000 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| char_reference | MEASURED | 1.0000 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |

Unknown-token rates use each adapter's declared UNK ID. `NOT APPLICABLE` means the concept does not exist for that tokenizer; `NOT MEASURED` means the capability was absent or undefined. Neither is zero.

### Split: `test` (primary)

| Arm | Tokens | Tokens/100 words | Tokens/byte | Bytes/token | UNK token rate | Round-trip contract status | Exact round-trip rate | Char multiset F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rtf_published | 2882 | 240.167 | 0.43189 | 2.3154 | 0.0708 | NOT SUPPORTED | NOT MEASURED | 0.7977 |
| rtf_candidate | 2882 | 240.167 | 0.43189 | 2.3154 | 0.0708 | NOT SUPPORTED | NOT MEASURED | 0.7977 |
| aww_candidate | 1238 | 103.167 | 0.18552 | 5.3901 | 0.2512 | MEASURED | 0 | 0.7546 |
| bpe_reference | 2065 | 172.083 | 0.30946 | 3.2315 | 0 | MEASURED | 1.0000 | 1.0000 |
| char_reference | 6711 | 559.250 | 1.00569 | 0.9943 | 1.490e-04 | MEASURED | 0.9737 | 0.9999 |

| Arm | Byte coverage status | Byte coverage | Word-form coverage status | Word-form coverage | Source-word OOV status (token rate) |
| --- | --- | --- | --- | --- | --- |
| rtf_published | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| rtf_candidate | NOT MEASURED | NOT MEASURED | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| aww_candidate | NOT MEASURED | NOT MEASURED | MEASURED | 0.5485 | MEASURED (0.2592) |
| bpe_reference | MEASURED_BY_CONSTRUCTION | 1.0000 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |
| char_reference | MEASURED | 0.9999 | NOT APPLICABLE | NOT MEASURED | NOT APPLICABLE |

Unknown-token rates use each adapter's declared UNK ID. `NOT APPLICABLE` means the concept does not exist for that tokenizer; `NOT MEASURED` means the capability was absent or undefined. Neither is zero.

## Measured performance results

| Arm | Encode p50 | Encode p95 | Encode p99 | Decode p50 | Encode throughput | Peak Python allocation (encode) |
| --- | --- | --- | --- | --- | --- | --- |
| rtf_published | 0.1133 ms | 0.2502 ms | 0.3078 ms | 0.0175 ms | 1.330 MB/s | 0.150 MB |
| rtf_candidate | 0.0999 ms | 0.1218 ms | 0.2306 ms | 0.0205 ms | 1.716 MB/s | 0.212 MB |
| aww_candidate | 0.0073 ms | 0.0087 ms | 0.0131 ms | 0.0054 ms | 21.576 MB/s | 0.074 MB |
| bpe_reference | 17.2241 ms | 31.6622 ms | 36.3700 ms | 0.0376 ms | 0.009 MB/s | 0.113 MB |
| char_reference | 0.0228 ms | 0.0349 ms | 0.1079 ms | 0.0447 ms | 6.844 MB/s | 0.120 MB |

Timing uses `nearest-rank on sorted per-operation samples; p95/p99 use ceil(n*p)-1 index`. Peak memory uses `tracemalloc peak Python allocations during a full-split encode and decode; not process RSS`. Measurements were taken on the host recorded in the sealed performance document and are not transferable performance claims.

Within-process determinism: `rtf_published`=yes, `rtf_candidate`=yes, `aww_candidate`=yes, `bpe_reference`=yes, `char_reference`=yes.

Input-length scaling (median of repeated single inputs):

| Arm | Input words | Tokens | Encode p50 (ms) | Decode p50 (ms) |
| --- | --- | --- | --- | --- |
| rtf_published | 8 | 20 | 0.0220 | 0.0037 |
| rtf_published | 16 | 38 | 0.0413 | 0.0063 |
| rtf_published | 32 | 78 | 0.0848 | 0.0132 |
| rtf_published | 64 | 154 | 0.2137 | 0.0333 |
| rtf_published | 128 | 306 | 0.4248 | 0.0637 |
| rtf_published | 256 | 660 | 0.7770 | 0.1149 |
| rtf_candidate | 8 | 20 | 0.0275 | 0.0057 |
| rtf_candidate | 16 | 38 | 0.0523 | 0.0099 |
| rtf_candidate | 32 | 78 | 0.0967 | 0.0198 |
| rtf_candidate | 64 | 154 | 0.2202 | 0.0458 |
| rtf_candidate | 128 | 306 | 0.3529 | 0.0720 |
| rtf_candidate | 256 | 660 | 0.9067 | 0.1946 |
| aww_candidate | 8 | 9 | 0.0020 | 0.0018 |
| aww_candidate | 16 | 17 | 0.0034 | 0.0028 |
| aww_candidate | 32 | 33 | 0.0059 | 0.0049 |
| aww_candidate | 64 | 65 | 0.0114 | 0.0094 |
| aww_candidate | 128 | 129 | 0.0229 | 0.0183 |
| aww_candidate | 256 | 257 | 0.0466 | 0.0373 |
| bpe_reference | 8 | 13 | 3.1499 | 0.0061 |
| bpe_reference | 16 | 33 | 8.6911 | 0.0207 |
| bpe_reference | 32 | 61 | 17.1873 | 0.0366 |
| bpe_reference | 64 | 107 | 32.7377 | 0.0566 |
| bpe_reference | 128 | 216 | 72.1985 | 0.1073 |
| bpe_reference | 256 | 438 | 176.1124 | 0.1792 |
| char_reference | 8 | 39 | 0.0047 | 0.0098 |
| char_reference | 16 | 93 | 0.0114 | 0.0227 |
| char_reference | 32 | 174 | 0.0339 | 0.0592 |
| char_reference | 64 | 334 | 0.0419 | 0.0840 |
| char_reference | 128 | 689 | 0.0778 | 0.1629 |
| char_reference | 256 | 1494 | 0.1648 | 0.3523 |

## Measured robustness results

| Arm | Probe groups | Recorded findings | Repeated encode identical |
| --- | --- | --- | --- |
| rtf_published | 6 | 2 | yes |
| rtf_candidate | 6 | 0 | yes |
| aww_candidate | 6 | 0 | yes |
| bpe_reference | 6 | 1 | yes |
| char_reference | 6 | 1 | yes |

Recorded observations (not a severity ranking):

- rtf_published: malformed state 'wrong_version' was unexpectedly accepted
- rtf_published: malformed state 'duplicate_ids' was unexpectedly accepted
- bpe_reference: encode failed for input 'invalid_surrogate' (UnicodeEncodeError)
- char_reference: malformed state 'duplicate_ids' was unexpectedly accepted

Expected errors are retained verbatim. Malformed serialized states that are accepted are reported as unexpected acceptances; unexpected errors are not suppressed. Cross-process checks compare a fresh child-process encode against the parent encode.

## Charts

| Chart | Split | SHA-256 | Sources |
| --- | --- | --- | --- |
| `charts/vocab_size_by_arm.svg` | test | b5ac20f32e61a00d… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/tokens_per_100_words.svg` | test | 2fc2ec20bdb0e03d… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/bytes_per_token.svg` | test | 8af1810d0bba2986… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/unknown_token_rate.svg` | test | f7092698acb3c638… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/exact_round_trip_rate.svg` | test | db988fa63160916f… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/char_preservation.svg` | test | c3c1b603dac3b480… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/encode_latency_percentiles.svg` | test | a36f14753db3231d… | evidence/performance/performance_raw.json, evidence/performance/performance_raw.csv |
| `charts/decode_latency_percentiles.svg` | test | 298a0be1d198c375… | evidence/performance/performance_raw.json, evidence/performance/performance_raw.csv |
| `charts/encode_throughput.svg` | test | c3188803c552f8ae… | evidence/performance/performance_raw.json, evidence/performance/performance_raw.csv |
| `charts/encode_peak_memory.svg` | — | 6145906bd9470a26… | evidence/performance/performance_raw.json, evidence/performance/performance_raw.csv |
| `charts/encode_length_scaling.svg` | — | 1a9de53ddf28f1e1… | evidence/performance/performance_raw.json, evidence/performance/performance_raw.csv |
| `charts/capability_status_matrix.svg` | — | 5ff4224e0c30254d… | evidence/intrinsic/tokenizer_quality.json, evidence/intrinsic/tokenizer_quality.csv |
| `charts/robustness_findings.svg` | — | 58cc3e8e5332ac39… | evidence/robustness/robustness.json |

## Interpretation

These are descriptive observations about tokenizer-intrinsic behaviour on one small English literary corpus. They are not a ranking, because tokenizer-intrinsic properties are not interchangeable with downstream model quality and no downstream measurement was authorized or executed.

- On the primary split, token granularity differs substantially between identities. Higher tokens per 100 words means a more fragmented representation of the same source text; it is a design property, not a quality score.
- The byte-level BPE reference reports zero unknown tokens by construction because it has byte fallback; this is not evidence that it preserves lexical identity or semantics.
- The character reference reports non-zero UNK only when evaluation text contains characters unseen during fitting; any such case is a visible lossy case, not a zero.
- RTF decodes to structured atom symbols, so a source-text round-trip is not a declared capability. The reported character metrics for RTF are computed on an explicitly derived value-only surface and must not be read as a round-trip result.
- The AWW candidate declares NFC-normalized, whitespace-delimited whole-word atoms with `<unk>` for unknown words. Its exact-normalized round-trip rate is expected to fall on splits containing words unseen during fitting; the measured values and OOV counts are reported above.
- Source-word OOV is a closed-vocabulary corpus-vs-vocabulary measure. It does not exist for compositional or atom-based tokenizers, so it is reported as NOT APPLICABLE there rather than as zero.

## Hypotheses (not tested here)

- Tokenization granularity and OOV handling may affect downstream learning efficiency or generation behaviour, but this report makes no such measurement and provides no evidence for or against it.
- Source-word OOV differences between the closed-vocabulary identities may translate into different downstream robustness to unseen vocabulary; that is a model-behaviour question for a separate, authorized workstream.
- Host-dependent latency differences observed here may not persist across machines, Python versions, or optimized implementations.

## Limitations and confounders

- Single domain only; cross-domain generalisation cannot be measured from this corpus.
- Corpus is small (12,000 words upstream); estimates are descriptive, not population-level inference.
- Word counts use Python str.split() after the declared whitespace normalisation.
- Fit and evaluation splits derive from one public-domain literary source.
- Single source, single domain and small corpus: no cross-domain or population-level generalization.
- Word windows and document boundaries are an analysis convention; token counts depend on that convention.
- Token counts include EOS/specials, which slightly changes tokens per 100 words relative to a content-only count.
- The tokenizers are implemented in different languages/libraries and at different levels of optimization; latency comparisons are not implementation-neutral.
- Microbenchmark timings are host-dependent and were collected on one machine in one environment.
- Tracemalloc peak Python allocation excludes interpreter baseline and untracked native allocations; it is not process RSS.
- RTF character metrics use a derived value-only reconstruction and omit structural atoms.
- No statistical significance testing is performed; descriptive statistics and sample counts are reported instead.
- No downstream model training, inference, calibration or evaluation was performed.

## NOT MEASURED

The following capabilities or questions are explicitly not measured. They are not zero and they are not silently omitted.

| Arm | Split | Not-measured fields |
| --- | --- | --- |
| rtf_published | train | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| rtf_published | validation | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| rtf_published | test | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| rtf_candidate | train | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| rtf_candidate | validation | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| rtf_candidate | test | byte_coverage, word_form_coverage, exact_round_trip_rate, source_word_oov |
| aww_candidate | train | byte_coverage |
| aww_candidate | validation | byte_coverage |
| aww_candidate | test | byte_coverage |
| bpe_reference | train | word_form_coverage, source_word_oov |
| bpe_reference | validation | word_form_coverage, source_word_oov |
| bpe_reference | test | word_form_coverage, source_word_oov |
| char_reference | train | word_form_coverage, source_word_oov |
| char_reference | validation | word_form_coverage, source_word_oov |
| char_reference | test | word_form_coverage, source_word_oov |

- Downstream model behaviour, including training, inference, fine-tuning, generation quality, calibration and task accuracy: NOT MEASURED (separate workstream, interface only, execution not authorized).
- Cross-domain generalization: NOT MEASURED (no second domain in the measured corpus).
- Tokenizer semantic fidelity beyond the declared contracts: NOT MEASURED.
- Process RSS and native memory: NOT MEASURED (tracemalloc covers Python allocations only).
- Statistical uncertainty for token-count metrics: NOT MEASURED (descriptive counts only).

## Unanswered questions

- Would the observed intrinsic differences persist on a multi-domain corpus?
- How do the declared contracts map to downstream model quality under a fixed training budget?
- Are the latency differences stable under an implementation-matched benchmark?
- Does the observed source-word OOV rate affect generation or comprehension behaviour?

## Evidence integrity

Every evidence document is sealed with the run ID, config hash, code hash, input hashes and a payload self-hash. This report verified the self-hash of each upstream document, the intrinsic and performance CSV hashes, and every recorded chart file hash before writing. A failure at any verification step aborts report generation rather than emitting a partial claim.

No winner is declared. No aggregate score is computed. Tokenizer-intrinsic results and downstream model behaviour remain permanently separate.

## Reproducibility

Run the pipeline with:

```powershell
$env:PYTHONIOENCODING="utf-8"
py -3 run_all.py
```

The pipeline writes a preregistration lock before measurement, records run identity and environment, preserves raw outputs, and writes `MANIFEST.sha256` last. Re-running without changing config or protocol regenerates evidence; changed config or protocol requires an explicit deviation record.

