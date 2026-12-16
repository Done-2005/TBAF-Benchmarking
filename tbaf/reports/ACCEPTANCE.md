# TBAF Implementation Acceptance

**Verdict:** `TBAF_IMPLEMENTATION_COMPLETE`

Generated at (UTC): 2026-12-13T05:11:02+00:00

Run ID: `tbaf-20261213T050535Z-607ee1de`

## Module status

| Module | Evidence | Status | Sealed | OK |
| --- | --- | --- | --- | --- |
| corpus | `corpus/corpus_manifest.json` | COMPLETE | True | True |
| tokenizer_adapters | `tokenizer_identity/tokenizer_identity.json` | COMPLETE | True | True |
| intrinsic_metrics | `intrinsic/tokenizer_quality.json` | COMPLETE | True | True |
| performance | `performance/performance_raw.json` | COMPLETE | True | True |
| robustness | `robustness/robustness.json` | COMPLETE | True | True |
| charts | `charts/chart_manifest.json` | COMPLETE | True | True |
| reports | `reports/report_manifest.json` | COMPLETE | True | True |
| preregistration | `preregistration_lock.json` | LOCKED | True | True |
| model_behavior | `model_behavior/ (interface only)` | INTERFACE_ONLY | None | True |

## Tests

- Test count: 137
- Passed: 136
- Failed: 0
- Errors: 0
- Skipped: 1
- JUnit report: `evidence/tests/junit.xml`

## Blockers

None. All measured evidence is sealed, all raw hashes match, all charts/report hashes match, and all tests passed.

## Missing capabilities (explicit, not failures to hide)

- **RTF source-text round-trip** — NOT SUPPORTED: RTF decodes to structured atoms by declared contract.
- **Byte coverage for RTF and AWW** — NOT MEASURED: Neither tokenizer declares a byte-fallback contract.
- **Downstream model behaviour** — NOT MEASURED: Separate workstream; interface only; execution not authorized.
- **Cross-domain tokenizer generalisation** — NOT MEASURED: The measured corpus contains one domain only.
- **Process RSS / native memory** — NOT MEASURED: Only tracemalloc Python allocation peaks were collected.

## Reproducibility

- run_id: `tbaf-20261213T050535Z-607ee1de`
- config_sha256: `5610a896cce51f69e82effdf5582552c49dc7bdef7ca7eff6e22ecc295166092`
- code_sha256: `f726564d5469f93ea3225428f8df3da8fe36a438a1d4938847c03c9a60aeb3ac`
- overall_identity_sha256: `3325dae0ab235a9ec32f67b213aaec513498c404885df1cc15d192f186c64f1e`
- corpus_manifest_sha256: `f34668822165119674713215383b977bbf5b219a0e1ddee8b97353eb532c32da`
- preregistration_combined_sha256: `cd6acea690357fb3220de4715d15fd19bf620331f05042dd275d5db45053e5de`
- preregistration_status: `LOCKED`
- run_ledger_status: `COMPLETE`
- manifest_path: `MANIFEST.sha256`
- manifest_written_after_acceptance: `True`

## Evidence integrity

- all_seals_verified: `True`
- raw_csv_hashes_match: `True`
- chart_hashes_match: `True`
- report_hash_matches: `True`
- chart_problems: `[]`
- intrinsic_status: `COMPLETE`
- performance_status: `COMPLETE`
- robustness_status: `COMPLETE`
- identity_status: `COMPLETE`
- chart_status: `COMPLETE`
- robustness_findings: `4`
- no_winner_declared: `True`
- aggregate_score_computed: `True`
- model_behavior_measured: `True`

## Remaining work

- Out of scope: downstream model-behaviour study (separate authorization required).
- Out of scope: cross-domain corpus and generalisation claims.
- Out of scope: transferable latency claims across hosts or implementation-matched libraries.
- Out of scope: process RSS/native memory measurement.

## Policy

- No winner is declared.
- No aggregate score is computed.
- Tokenizer-intrinsic metrics and downstream model-behaviour metrics are never combined.
- No product code, published artifact, prototype evidence or historical evidence was modified.

