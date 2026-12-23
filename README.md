# TBAF-Benchmarking-Tools — Repository C (Benchmarking Infrastructure & Tooling)

**Role:** Executable benchmarking harnesses, validation scripts, schemas, dependency manifests, and tool configurations.  
**Three-Repository Architecture:**
- **Repository A:** `Done-2005/RTF-NRTF-Tokenizer` — actual RTF & NRTF tokenizer implementations (Python & Rust).
- **Repository B:** `Done-2005/TBAF-Evidence-Archive` *(pending GitHub rename from `Done-2005/TBAF-Evidence`)* — complete frozen historical evidence archive.
- **Repository C (this repo):** `Done-2005/TBAF-Benchmarking-Tools` *(pending GitHub rename from `Done-2005/TBAF-Benchmarking`)* — executable benchmarking tooling and infrastructure.

---

## What Belongs Here
- `tbaf/` — TBAF benchmarking framework source code, tokenizer adapters, schemas, common utilities, configs, and tests.
- `rust_harnesses/` — `bench_cli/`, `bpe_comparison_001/` (`bpe_2k_rs` + `bpe_bench_cli`), `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml` (copied from local `RTF_NRTF_RUST_ACCEL_001/` without duplicating `rtf_v4_rs` or `nrtf_v3_rs`).
- `python_harnesses/rtf_nrtf_python_bpe_benchmark_001/run_python_benchmark.py` — Executable Python benchmark runner copy (frozen evidence copy lives in Repository B).
- `*/scripts/` & `*/tests/` — Phase 6–10 benchmark, chart, and validation scripts.
- `DEPENDENCY_AND_TOOL_INVENTORY.md`, `MIGRATION_PROVENANCE_REGISTER.csv`, `REPOSITORY_NAVIGATION.md`.

## What Explicitly Does NOT Belong Here
- Canonical or competing copies of RTF/NRTF tokenizer implementations → **Repository A (`RTF-NRTF-Tokenizer`)**.
- Historical benchmark outputs, frozen CSV/JSON results, diagnostic reports, or final figure exports → **Repository B (`TBAF-Evidence-Archive`)**.

> **Migration Status (Copy-First Stage Complete):** All historical phase outputs (`phase6..10`, `publication_figures_redesign`, and the `20` files in `tbaf/{reports,charts}/`) have been **copied and SHA-256 verified** in Repository B. Original copies remain here temporarily pending approved Stage G source cleanup.
