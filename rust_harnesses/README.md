# Rust Benchmarking Harnesses (Repository C)

These crates are the **benchmarking harnesses** copied verbatim from local `RTF_NRTF_RUST_ACCEL_001/` (`0` competing copies of `rtf_v4_rs` or `nrtf_v3_rs` are stored here).

- `bench_cli/` — Standalone Rust benchmark CLI (`RTF 0.4.1` strict=`false` run; outputs archived in Repo B under `RTF_NRTF_RUST_ACCEL_001_RESULTS/`).
- `bpe_comparison_001/` — Unified 3-tokenizer Rust release benchmark (`bpe_2k_rs` wrapping `tokenizers = "=0.23.2"` with `fancy-regex` + `bpe_bench_cli`; frozen outputs archived in Repo B under `RTF_NRTF_RUST_BPE_BENCHMARK_001/`).
- `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml` — Exact workspace configuration (`opt-level=3`, `lto="thin"`, `codegen-units=1`, `-C link-self-contained=yes`).

## Tokenizer Implementation Dependency (Repository A)
To build these harnesses without duplicating canonical/engineering tokenizer implementations, check out **`Done-2005/RTF-NRTF-Tokenizer`** and supply its `rust/rtf_v4_rs` and `rust/nrtf_v3_rs` crates at the relative `path` locations referenced by `Cargo.toml` (no original `Cargo.toml` lines were altered during migration).
