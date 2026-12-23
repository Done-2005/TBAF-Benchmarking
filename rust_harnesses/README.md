# Rust Benchmarking Harnesses (`rust_harnesses/`)

> **Status:** **Frozen harness / cross-repo build required** — not compiled or executed in this documentation pass.

These crates are the **benchmarking harnesses** copied verbatim from local `RTF_NRTF_RUST_ACCEL_001/` (`0` competing copies of `rtf_v4_rs` or `nrtf_v3_rs` are stored here).

- `bench_cli/` — Standalone Rust benchmark CLI (`RTF 0.4.1` strict=`false` run; outputs archived in **Repository B** [`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence) under `RTF_NRTF_RUST_ACCEL_001_RESULTS/`).
- `bpe_comparison_001/` — Standalone 3-tokenizer Rust release benchmark (`bpe_2k_rs` wrapping `tokenizers = "=0.23.2"` with `fancy-regex` + `bpe_bench_cli`; frozen outputs archived in **Repository B** under `RTF_NRTF_RUST_BPE_BENCHMARK_001/`).
- `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml` — Exact workspace configuration (`opt-level=3`, `lto="thin"`, `codegen-units=1`, `-C link-self-contained=yes`).

## Tokenizer Implementation Dependency (Repository A — Pinned Commit)

To assemble the build layout without duplicating canonical/engineering tokenizer implementations, check out **`Done-2005/RTF-NRTF-Tokenizer`** at exact commit `3ac8b213c170e3e5c92d7411bfc7636ada9b9438` and supply its `rust/rtf_v4_rs` (`0.4.1`, engineering) and `rust/nrtf_v3_rs` (`0.3.1*`, non-canonical prototype) crates at the relative `path` locations referenced by `Cargo.toml`. No original `Cargo.toml` lines were altered.

See [`CROSS_REPO_BUILD.md`](CROSS_REPO_BUILD.md) for the reference temporary-workspace assembly steps *(documentation only; not compiled during this polish pass)*.
