# Task & Script Catalogue (`Done-2005/TBAF-Benchmarking`)

Use `python reproduce.py --info <task-id>` or `python reproduce.py --phase-info <phase-id>` to inspect full machine-readable metadata from [`reproduction_tasks.json`](reproduction_tasks.json).

---

## A. Runnable Via `reproduce.py` (`FULLY REPRODUCIBLE` — `7` Tasks)

| Task ID | Phase | Standalone Command (from Repo C root) | Dependencies | Runtime |
|---|---|---|---|---|
| `evidence-manifests` | `phase10` | `python reproduce.py --task evidence-manifests` | Python `>= 3.10` (stdlib) | `< 5s` |
| `phase10-table-checks` | `phase10` | `python reproduce.py --task phase10-table-checks` | Python `>= 3.10` (stdlib) | `< 1s` |
| `tokenizer-rtf-021` | `canonical-baseline` | `PYTHONPATH=../RTF-NRTF-Tokenizer/rtf_published/relational-token-framework/src python -m pytest ../RTF-NRTF-Tokenizer/rtf_published/relational-token-framework/tests -q` | Python `>= 3.10`, `pytest` | `< 10s` |
| `tokenizer-rtf-030` | `phase7` | `PYTHONPATH=../RTF-NRTF-Tokenizer/rtf_engineering/rtf_v0_3_0/src python -m pytest ../RTF-NRTF-Tokenizer/rtf_engineering/rtf_v0_3_0/tests -q` | Python `>= 3.10`, `pytest` | `< 5s` |
| `tokenizer-nrtf-020` | `phase7` | `PYTHONPATH=../RTF-NRTF-Tokenizer/experimental/nrtf-aww-cleanroom-v0_2_0/src python -m pytest ../RTF-NRTF-Tokenizer/experimental/nrtf-aww-cleanroom-v0_2_0/tests -q` | Python `>= 3.10`, `pytest` | `< 5s` |
| `tokenizer-rtf-040-041` | `phase8` | `python reproduce.py --task tokenizer-rtf-040-041` | Python `>= 3.10`, `pytest` | `< 10s` |
| `tokenizer-nrtf-030-031` | `phase8` | `python reproduce.py --task tokenizer-nrtf-030-031` | Python `>= 3.10`, `pytest` | `< 10s` |

*(PowerShell note: replace `PYTHONPATH=...` prefix with `$env:PYTHONPATH="..."; ` before running `python -m pytest`.)*

## B. Downloadable Scripts With External Blockers (Inspectable Standalone)

- **`python-bpe-bench`:** [`python_harnesses/rtf_nrtf_python_bpe_benchmark_001/run_python_benchmark.py`](python_harnesses/rtf_nrtf_python_bpe_benchmark_001/run_python_benchmark.py) — requires editing hardcoded `WS` path, `tokenizers==0.23.3`, `datasets_prepared/`, and `cache/`.
- **`rust-bpe-bench`:** [`rust_harnesses/bpe_comparison_001/`](rust_harnesses/bpe_comparison_001/) — self-contained `Cargo.lock`; requires Rust `1.100.1` + `datasets_prepared/`.
- **`rust-rtf-nrtf-bench`:** [`rust_harnesses/bench_cli/`](rust_harnesses/bench_cli/) — see [`rust_harnesses/CROSS_REPO_BUILD.md`](rust_harnesses/CROSS_REPO_BUILD.md).
- **`tbaf-framework`:** [`tbaf/run_all.py`](tbaf/run_all.py) — requires `3` unpublished local `.whl` files referenced in `tbaf/configs/tbaf_config.json`.
- **`phase10-charts-validate`:** [`phase10_comprehensive_comparison/Scripts/validate_phase10.py`](phase10_comprehensive_comparison/Scripts/validate_phase10.py) — redacted `WS = Path(r"<workspace>")` + `pandas`.
- **Historical & Goose scripts:** [`historical_scripts/README.md`](historical_scripts/README.md) (`phase5_execution/`, `phase5b_execution/`, `phase6_confirmatory_validation/`, `phase7_rtf_nrtf_improvement/`, `phase8_final_closure/`, `goose_track/`).

## C. Refused / Separate Track / Absent

- **`tbaf-phase9`:** Unauthorized (`0` files; refused with exit code `3`).
- **`goose-phase9-archive` & `goose-phase10-archive`:** Separate Goose Compiler track (`DOCUMENTATION ONLY`; refused with exit code `3`; `ODR-D-010 NOT_GRANTED`).
- **Phase 11:** Does not exist (`0` files).
