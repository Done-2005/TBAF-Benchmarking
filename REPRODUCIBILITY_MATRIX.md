# Reproducibility Matrix — Phases (`9`) & Tasks (`21`)

Synchronized with [`reproduction_tasks.json`](reproduction_tasks.json) (`schema_version = 2.0.0`). *Phase 11 does not exist.*

## 1. Phase Matrix (`9` Defined Phases / Tracks)

| Phase ID | Track | Authorization Status | Reproducibility Status | Tasks |
|---|---|---|---|---|
| `canonical-baseline` | TBAF | `AUTHORIZED` | **`FULLY REPRODUCIBLE`** | `tokenizer-rtf-021` |
| `phase5` | TBAF | `HISTORICAL_SUPERSEDED` | `NOT REPRODUCIBLE` | `phase5-5b-historical` |
| `phase6` | TBAF | `HISTORICAL_READ_ONLY` | `NOT REPRODUCIBLE` | `token-density`, `phase6-confirmatory`, `phase6-remediation` |
| `phase7` | TBAF | `AUTHORIZED_UNIT_TESTS_ONLY` | `REPRODUCIBLE WITH LIMITATIONS` | `tokenizer-rtf-030`, `tokenizer-nrtf-020`, `phase7-lm-and-cpu` |
| `phase8` | TBAF | `AUTHORIZED_UNIT_TESTS_ONLY` | `REPRODUCIBLE WITH LIMITATIONS` | `tokenizer-rtf-040-041`, `tokenizer-nrtf-030-031`, `reconstruction`, `throughput`, `phase8-lm`, `python-bpe-bench`, `rust-bpe-bench`, `rust-rtf-nrtf-bench` |
| `phase9` | TBAF | **`NOT AUTHORIZED`** | **`NOT AUTHORIZED`** | `tbaf-phase9` *(refused, rc=3)* |
| `phase10` | TBAF | `AUTHORIZED_READ_ONLY_VERIFICATION` | **`FULLY REPRODUCIBLE`** *(read-only)* | `evidence-manifests`, `phase10-table-checks`, `phase10-charts-validate` |
| `goose-phase9` | Goose *(sep.)* | `DOCUMENTATION ONLY` | `DOCUMENTATION ONLY` | `goose-phase9-archive` *(refused, rc=3)* |
| `goose-phase10` | Goose *(sep.)* | `DOCUMENTATION ONLY` | `DOCUMENTATION ONLY` | `goose-phase10-archive` *(refused, rc=3)* |

## 2. Task Matrix (`21` Tasks)

| Task ID | Phase | Status | Auth | Exact Version | Comparison Method | Primary Limitations |
|---|---|---|---|---|---|---|
| `evidence-manifests` | `phase10` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | Archive @ `B:8a981c77…` | SHA-256 vs `7` core manifests | Integrity of retained files only |
| `phase10-table-checks` | `phase10` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | Phase 10 @ `B:8a981c77…` | CSV invariants + `72/72` boundaries | No logit rescore / raw stream replay |
| `tokenizer-rtf-021` | `canonical-baseline` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | **`RTF 0.2.1`** *(canonical)* | `pytest` exit code (`NOT VERIFIED` vs benchmarks) | Canonical unit tests only |
| `tokenizer-rtf-030` | `phase7` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | `RTF 0.3.0` *(eng.)* | `pytest` vs historical `5 passed` | Engineering-only; not promoted |
| `tokenizer-nrtf-020` | `phase7` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | `NRTF 0.2.0*` *(non-canon.)* | `pytest` vs historical `5 passed` | `G14 PARTIAL`, `P8-CLM-08 NOT_VALIDATED` |
| `tokenizer-rtf-040-041` | `phase8` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | `RTF 0.4.0/0.4.1` *(eng.)* | `pytest` vs historical `5` & `6 passed` | Engineering-only; not promoted |
| `tokenizer-nrtf-030-031` | `phase8` | **`FULLY REPRODUCIBLE`** | `AUTHORIZED` | `NRTF 0.3.0*/0.3.1*` *(non-canon.)* | `pytest` vs historical `4` & `7 passed` | `G14 PARTIAL`, `P8-CLM-08 NOT_VALIDATED` |
| `phase10-charts-validate` | `phase10` | `REPRODUCIBLE WITH LIMITATIONS` | `AUTHORIZED_READ_ONLY_VERIFICATION` | Phase 10 scripts | `validate_phase10*.py` | Redacted `<workspace>` + `pandas` |
| `tbaf-framework` | `phase8` | `REPRODUCIBLE WITH LIMITATIONS` | `REQUIRES_MISSING_INPUTS` | TBAF v1.0.0 | `MANIFEST.sha256` / `ACCEPTANCE.md` | `3` unpublished local `.whl` refs |
| `rust-bpe-bench` | `phase8` | `REPRODUCIBLE WITH LIMITATIONS` | `REQUIRES_MISSING_INPUTS` | `bpe_2k_rs` (`tokenizers=0.23.2`) | `benchmark_summary.csv` | `datasets_prepared/` unpublished |
| `rust-rtf-nrtf-bench` | `phase8` | `REPRODUCIBLE WITH LIMITATIONS` | `REQUIRES_MISSING_INPUTS` | `rtf_v4_rs 0.4.1`, `nrtf_v3_rs 0.3.1*` | `RTF_NRTF_RUST_ACCEL_001_RESULTS/` | Cross-repo assembly + datasets |
| `reconstruction` | `phase8` | `EXECUTION AVAILABLE, RESULT NOT FULLY VERIFIABLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.3.0/0.4.0`, `NRTF 0.2.0*/0.3.0*` | `TEST_B_REPORT.md` (`PARTIAL`) | `58` byte cases & `23,376` hashes absent |
| `python-bpe-bench` | `phase8` | `EXECUTION AVAILABLE, RESULT NOT FULLY VERIFIABLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.4.1`, `NRTF 0.3.1*`, `BPE_2K` | `benchmark_summary.csv` | Hardcoded WS path + datasets/cache |
| `token-density` | `phase6` | `NOT REPRODUCIBLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.2.1–0.4.0`, `NRTF`, `BYTE`, `BPE` | `PHASE10_MASTER_COMPARISON.csv` | `datasets_prepared/` unpublished |
| `throughput` | `phase8` | `NOT REPRODUCIBLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.2.1–0.4.0`, `NRTF 0.1.0*–0.3.0*` | `TEST_C_REPORT.md` | Aggregate-only P7/P8 raw timings |
| `phase5-5b-historical` | `phase5` | `NOT REPRODUCIBLE` | `HISTORICAL_SUPERSEDED` | Superseded | Audit docs in Repo B | Missing datasets + `45` local `.pt` |
| `phase6-confirmatory` | `phase6` | `NOT REPRODUCIBLE` | `HISTORICAL_READ_ONLY` | Phase 6 (50 runs) | `phase6_per_run_results.csv` | Missing datasets, cache, `50` `.pt`, logits |
| `phase6-remediation` | `phase6` | `NOT REPRODUCIBLE` | `HISTORICAL_READ_ONLY` | Phase 6R (24 runs) | `remediation_gpu_runs_full.json` | Missing datasets, `24` `.pt`, logits |
| `phase7-lm-and-cpu` | `phase7` | `NOT REPRODUCIBLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.3.0`, `NRTF 0.2.0*` | `phase7_lm_runs.json` | Missing datasets/logits (`12` `.pt` in B) |
| `phase8-lm` | `phase8` | `NOT REPRODUCIBLE` | `REQUIRES_MISSING_INPUTS` | `RTF 0.4.0`, `NRTF 0.3.0*` | `PHASE8_BENCHMARK_RESULTS.csv` | Missing datasets/logits (`6` `.pt` in B) |
| `tbaf-phase9` | `phase9` | **`NOT AUTHORIZED`** | **`NOT AUTHORIZED`** | N/A | N/A | Unauthorized (`0` files) |
| `goose-phase9-archive` | `goose-phase9` | `DOCUMENTATION ONLY` | `DOCUMENTATION ONLY` | Goose `v2026.5` | Archive inspection only | Separate track; binaries/venvs excluded |
| `goose-phase10-archive` | `goose-phase10` | `DOCUMENTATION ONLY` | `DOCUMENTATION ONLY` | Goose `v2026.5` | Archive inspection only | `ODR-D-010 NOT_GRANTED` |

*(Count note: `7 + 4 + 2 + 7 + 1 + 2 = 23` total catalogued tasks across `9` phases.)*

## 3. Unavailable Inputs & Dependencies (Public Repos Alone)

- `datasets_raw/`, `datasets_prepared/{gsm8k,cpython_stdlib,mbpp}`, `cache/*.pkl`
- `58` byte cases, `23,376` per-document hash pairs, per-token LM logits, P7/P8 raw timing arrays
- `119` unpublished local model checkpoints (`6,244.41 MiB`: P5=30, P5B=15, P6=50, P6R=24); `18` P7/P8 checkpoints (`836.33 MiB`) **are** published in Repo B `models/`
- `3` pre-built local wheel paths referenced in `tbaf/configs/tbaf_config.json` & Repo A `.whl` GitHub Releases
- `torch` / `numpy` exact versions (`NOT_VERIFIED` in manifests)
- Goose compiler `v2026.5` binaries & `stage_d/envs/` venvs (`ODR-D-010 NOT_GRANTED`)
- `G_CHAT_HISTORY_EXPORTS` (`0` files locally)
