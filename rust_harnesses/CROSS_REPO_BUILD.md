# Cross-Repository Build Instructions for Rust Benchmarking Harnesses

**Status:** Documentation only — original `Cargo.toml`, `Cargo.lock`, and source files were **not** modified.

## Why `cargo build` Fails Standalone Here

`rust_harnesses/Cargo.toml` defines a Cargo workspace with members:

- `rtf_v4_rs` (canonical/engineering crate stored in **`Done-2005/RTF-NRTF-Tokenizer`** at `rust/rtf_v4_rs/`)
- `nrtf_v3_rs` (experimental non-canonical crate stored in **`Done-2005/RTF-NRTF-Tokenizer`** at `rust/nrtf_v3_rs/`)
- `bench_cli` (benchmark harness stored here in **`Done-2005/TBAF-Benchmarking`** at `rust_harnesses/bench_cli/`)

Per the three-repository separation policy, canonical/engineering tokenizer
implementations are **not duplicated** in this repository.

## Reproducing the Original Build Layout

To assemble the exact workspace layout without editing any original file:

```powershell
# 1. Clone both repositories into a common parent directory
git clone https://github.com/Done-2005/RTF-NRTF-Tokenizer.git
git clone https://github.com/Done-2005/TBAF-Benchmarking.git

# 2. Create a temporary build workspace combining the original directory layout
New-Item -ItemType Directory -Force -Path build_ws | Out-Null
Copy-Item -Recurse TBAF-Benchmarking/rust_harnesses/* build_ws/
Copy-Item -Recurse RTF-NRTF-Tokenizer/rust/rtf_v4_rs build_ws/rtf_v4_rs
Copy-Item -Recurse RTF-NRTF-Tokenizer/rust/nrtf_v3_rs build_ws/nrtf_v3_rs

# 3. Build inside build_ws/ (requires Rust toolchain)
cd build_ws
cargo build --release
```

Do not commit the copied `rtf_v4_rs` or `nrtf_v3_rs` directories into `TBAF-Benchmarking`.

## Standalone BPE Comparison Workspace

`rust_harnesses/bpe_comparison_001/` is self-contained with its own `Cargo.toml`
and `Cargo.lock` (`bpe_2k_rs` and `bpe_bench_cli`).
