# Benchmarking Tools & Dependency Inventory (Target: Repository C — `TBAF-Benchmarking-Tools`)

**Date:** 2026-12-22  
**Note:** Only versions directly verified from existing evidence files are recorded; unavailable items are marked `NOT_VERIFIED`.

---

## 1. Runtimes, Compilers & Host Environment

| Component | Verified Version / Spec | Evidence Source |
|---|---|---|
| OS | Windows 11 Home Single Language `10.0.26300` (Build `26300`, 64-bit) | `RTF_NRTF_RUST_BPE_BENCHMARK_001/implementation_and_configuration_manifest.md` |
| CPU | 13th Gen Intel Core `i5-13420H` (8 cores / 12 logical processors) | Same |
| RAM | `16,869,146,624` bytes (`15.71 GiB`) | Same |
| Python | `3.12.10 (tags/v3.12.10:0cc8128, Apr 8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]` | `RTF_NRTF_PYTHON_BPE_BENCHMARK_001/environment_manifest.md` |
| Rust (`rustc`) | `rustc 1.100.1 (20ddd0171 2026-11-25)` (`stable-x86_64-pc-windows-gnu`) | `RTF_NRTF_RUST_BPE_BENCHMARK_001/implementation_and_configuration_manifest.md` |
| Cargo | `cargo 1.100.1 (3acc79c0c 2026-11-05)` | Same |
| WinLibs (`dlltool.exe`) | `BrechtSanders.WinLibs.POSIX.UCRT` `16.2.0-14.0.0-r3` | Same |
| Release profile | `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `-C link-self-contained=yes` | `RTF_NRTF_RUST_ACCEL_001/bpe_comparison_001/Cargo.toml` |

---

## 2. Libraries & Dependencies

| Stack | Package / Crate | Verified Version | Status / Note |
|---|---|---|---|
| Python (BPE_2K Phase 6 / Py bench) | `tokenizers` | `0.23.3` | Used in isolated `venv_py_bpe0233` (host Python has unreleased `1.0.0` incompatible wheel) |
| Python (charts) | `matplotlib` | `3.11.2` | Used for benchmark comparison charts |
| Python (RTF 0.4.1 / NRTF 0.3.1\*) | stdlib only (`re`, `json`, `hashlib`, `unicodedata`, `collections`) | Python `3.12.10` | `dependencies = []` |
| Python (`tbaf/` / Phase 6 LM) | `torch`, `numpy`, etc. | `NOT_VERIFIED` | Inspect/lock separately inside Repository C if required |
| Rust (`bpe_2k_rs`) | `tokenizers` | `=0.23.2` (`fancy-regex`, `default-features = false`) | Locked in `bpe_comparison_001/Cargo.lock` |
| Rust | `fancy-regex` | `0.17.0` | Locked |
| Rust | `regex` | `1.13.2` | Locked |
| Rust | `daachorse` | `3.0.3` | Locked |
| Rust | `ahash` | `0.8.17` | Locked |
| Rust | `serde` | `1.0.230` | Locked |
| Rust | `serde_json` | `1.0.157` | Locked |
| Rust | `sha2` | `0.10.9` | Locked |

---

## 3. Executable Tooling Locations (To Consolidate into Repository C)

- `TBAF-Benchmarking/tbaf/` (`73` core framework files, adapters, schemas, configs, common, tests)
- `TBAF-Benchmarking/phase6_remediation_benchmark/scripts/` (`5` scripts)
- `TBAF-Benchmarking/phase7_tokenizer_validation/scripts/` (`1` script) & `tests/` (`2`)
- `TBAF-Benchmarking/phase8_comparative_charts/scripts/` (`1` script)
- `TBAF-Benchmarking/phase8_paper_style_comparative_charts/scripts/` (`1` script)
- `TBAF-Benchmarking/phase8_final_benchmark/scripts/` (`3` scripts) & `tests/` (`2`)
- `TBAF-Benchmarking/phase10_comprehensive_comparison/Scripts/` (`8` scripts)
- `RTF_NRTF_PYTHON_BPE_BENCHMARK_001/run_python_benchmark.py` (keep frozen original in Repo B; place executable tool copy in Repo C with SHA-256 link back to B)
- Local `RTF_NRTF_RUST_ACCEL_001/bench_cli/` & `bpe_comparison_001/` (`bpe_2k_rs`, `bpe_bench_cli`, `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`)
