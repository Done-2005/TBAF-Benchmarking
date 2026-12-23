# TBAF-Benchmarking

**Developer-facing home for benchmarking harnesses, validation scripts, training/evaluation utilities, dataset manifests, locked configurations, and reproducibility documentation for the RTF, NRTF, TBAF, and separately tracked Goose Compiler research.**

| Repository | Primary Purpose | Live GitHub Repository | Verified Base Commit (before Option 1 documentation update) |
|---|---|---|---|
| **A: RTF-NRTF-Tokenizer** | **Download and use the approved tokenizer** | [Done-2005/RTF-NRTF-Tokenizer](https://github.com/Done-2005/RTF-NRTF-Tokenizer) | `3ac8b213c170e3e5c92d7411bfc7636ada9b9438` |
| **B: TBAF-Evidence** *(planned future name: `TBAF-Evidence-Archive`)* | **Inspect the research evidence** | [Done-2005/TBAF-Evidence](https://github.com/Done-2005/TBAF-Evidence) | `8cb875a18b4b2be325b410cd87239dcf97e5395f` |
| **C: TBAF-Benchmarking** *(this repo; planned future name: `TBAF-Benchmarking-Tools`)* | **Develop and run the benchmarking tools** | [Done-2005/TBAF-Benchmarking](https://github.com/Done-2005/TBAF-Benchmarking) | `4fe41c8ecfbb13104f733215a960519795d399a1` |

## Reproduce the Research

Run eligible read-only evidence checks and tokenizer unit tests across all three repositories via **[`reproduce.py`](reproduce.py)** *(stdlib-only Python `>= 3.10`; **`7 / 23`** catalogued tasks are `FULLY REPRODUCIBLE` from the three public repositories alone — see [`REPRODUCIBILITY_MATRIX.md`](REPRODUCIBILITY_MATRIX.md))*:

```powershell
python reproduce.py --preflight                    # Check OS, Python, disk, packages & repos (read-only)
python reproduce.py --all --dry-run                # Preview every command (no execution)
python reproduce.py --all                          # Run all 7 FULLY REPRODUCIBLE tasks
python reproduce.py --phases                       # List all 9 phases & authorization status (no Phase 11)
python reproduce.py --phase phase10                # Run Phase 10 read-only checks
python reproduce.py --phase phase7 --task tokenizer-rtf-030   # Narrow to one task inside a phase
python reproduce.py --task tokenizer-rtf-021       # Run canonical RTF 0.2.1 unit tests
python reproduce.py --verify-evidence              # Verify 7 core Repo B manifests & Phase 10 CSVs
```

- **Plain-English Guide:** [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)
- **Full Reproducibility Matrix (`9` phases / `23` tasks):** [`REPRODUCIBILITY_MATRIX.md`](REPRODUCIBILITY_MATRIX.md)
- **Standalone Script Catalogue:** [`TASK_SCRIPT_CATALOGUE.md`](TASK_SCRIPT_CATALOGUE.md)
- **Tokenizer Source / Evidence Archive:** [Done-2005/RTF-NRTF-Tokenizer](https://github.com/Done-2005/RTF-NRTF-Tokenizer) · [Done-2005/TBAF-Evidence](https://github.com/Done-2005/TBAF-Evidence)

> **Pinned Tokenizer Dependency (Repository A — No Duplication):** This repository contains **zero** competing copies of canonical `RTF 0.2.1` or `NRTF` tokenizer implementations. Reference **Repository A** at exact commit:
> ```text
> https://github.com/Done-2005/RTF-NRTF-Tokenizer @ 3ac8b213c170e3e5c92d7411bfc7636ada9b9438
> ```
> Canonical approved baseline: **`RTF 0.2.1`** (`relational-token-framework==0.2.1`, import `rtf`). Engineering (`0.3.0`, `0.4.0`, `0.4.1`, `rtf_v4_rs`) and experimental NRTF (`0.1.0*–0.3.1*`, `nrtf_v3_rs`) remain unpromoted.

---

## Recent / Primary Tools & Harnesses *(Start Here)*

> [!NOTE]
> **Maintenance & Re-Execution Status:** No active CI, ongoing maintenance guarantee, or fresh cross-platform re-execution is claimed for these archived harnesses and scripts. This section separates **primary / recent tools & harnesses** from **past / historical scripts** so visitors do not have to sort through thousands of files. Main display research evidence lives in **[`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence)** ([`EVIDENCE_INDEX.md`](https://github.com/Done-2005/TBAF-Evidence/blob/main/EVIDENCE_INDEX.md)).

### 10-Section Tooling Map

| Section | Location | Maintenance / Validation Status | Purpose |
|---|---|---|---|
| **1. Python benchmark harness** | [`python_harnesses/rtf_nrtf_python_bpe_benchmark_001/`](python_harnesses/rtf_nrtf_python_bpe_benchmark_001/) | **Frozen harness copy** *(single-host historical run; not re-executed here)* | Copy of Python `RTF 0.4.1 / NRTF 0.3.1* / BPE_2K` benchmark runner *(frozen evidence in Repo B)* |
| **2. Rust benchmark harnesses** | [`rust_harnesses/`](rust_harnesses/) | **Frozen harness / cross-repo build required** *(not compiled in this polish pass)* | `bench_cli/`, `bpe_comparison_001/` (`bpe_2k_rs` + `bpe_bench_cli`), `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`; see [`CROSS_REPO_BUILD.md`](rust_harnesses/CROSS_REPO_BUILD.md) |
| **3. Core TBAF framework** | [`tbaf/`](tbaf/) | **Preserved framework code** *(no active CI; not re-executed here)* | Adapters, schemas, common utilities, intrinsic/robustness/performance/model-behavior modules, configs, and tests (`93` files) |
| **4. Training & eval utilities** | [`historical_scripts/`](historical_scripts/) | **Historical / unvalidated for current reuse** *(see table below)* | Recovered original Phase 5–8 training, eval, and test scripts |
| **5. Comparison & chart scripts** | `phase6_remediation_benchmark/scripts/`, `phase7_tokenizer_validation/scripts/`, `phase8_final_benchmark/scripts/`, `phase8_comparative_charts/scripts/`, `phase8_paper_style_comparative_charts/scripts/`, `phase10_comprehensive_comparison/Scripts/` | **Historical / frozen phase scripts** *(not re-executed here)* | Phase 6–10 benchmark, validation, and publication-chart scripts *(frozen outputs archived in Repo B `tbaf_historical_benchmarks/`)* |
| **6. Dataset manifests & configs** | [`historical_scripts/phase6_confirmatory_validation/configs/`](historical_scripts/phase6_confirmatory_validation/configs/), [`manifests/`](historical_scripts/phase6_confirmatory_validation/manifests/), `tbaf/configs/`, `tbaf/schemas/` | **Preserved original records** | Locked Phase 6 configs (`phase6_prereg_locked.json`, `.sha256`, `phase6_run_matrix.json`), dataset manifests (`cpython_stdlib`, `gsm8k`, `mbpp`), and TBAF schemas |
| **7. Dependencies & lockfiles** | [`DEPENDENCY_AND_TOOL_INVENTORY.md`](DEPENDENCY_AND_TOOL_INVENTORY.md), `rust_harnesses/Cargo.lock`, `rust_harnesses/bpe_comparison_001/Cargo.lock` | **Recorded from historical manifests** *(some Python deps `NOT_VERIFIED`)* | Recorded Python, Rust, compiler, and crate versions |
| **8. Environment & repro guide** | [`REPRODUCIBILITY_AND_ENV_SETUP.md`](REPRODUCIBILITY_AND_ENV_SETUP.md) | **Documentation only** *(commands not executed in this polish pass)* | Reference Python & Rust setup instructions distinguishing historical evidence from untested commands |
| **9. Historical scripts index** | [`historical_scripts/README.md`](historical_scripts/README.md) | **Historical / clearly labeled** | Complete index of Phase 5, 5B, 6 Confirmatory, 7, 8, and separate Goose Phase 9/10 scripts |
| **10. Navigation & provenance** | [`REPOSITORY_NAVIGATION.md`](REPOSITORY_NAVIGATION.md), [`MIGRATION_PROVENANCE_REGISTER.csv`](MIGRATION_PROVENANCE_REGISTER.csv) | **Provenance metadata** | Cross-repo traceability and source SHA-256 register (prior `238` rows + `7` newly appended rows for commit `C1`) |

---

## Past / Historical Scripts *(Preserved — Not Re-Executed or Currently Validated)*

| Directory | Files | Track | Status Label |
|---|---:|---|---|
| `historical_scripts/phase5_execution/` | `8` | TBAF | **Historical / Superseded** *(init defect later identified in Phase 5 audit)* |
| `historical_scripts/phase5b_execution/` | `31` | TBAF | **Historical / Superseded** *(superseded by Phase 6)* |
| `historical_scripts/phase6_confirmatory_validation/` | `16` | TBAF | **Historical / Unredacted Originals** (`10` `.py` + `3` configs + `3` dataset manifests; not re-executed here) |
| `historical_scripts/phase7_rtf_nrtf_improvement/` | `5` | TBAF | **Historical / Phase 7** (`3` `.py` + `2` tests; note `DEF-P7-01` & `split_subwords=False` LM fit) |
| `historical_scripts/phase8_final_closure/` | `7` | TBAF | **Historical / Phase 8** (`5` `.py` + `2` tests; single-host historical runs) |
| `historical_scripts/goose_track/phase9/` | `13` | **Goose *(separate)*** | **Separate Research Track / Unvalidated for TBAF** *(NOT TBAF Phase 9 — TBAF Phase 9 was unauthorized)* |
| `historical_scripts/goose_track/phase10/` | `151` | **Goose *(separate)*** | **Separate Research Track / Unvalidated for TBAF** *(NOT TBAF Phase 10)* |

> **Governance:** **TBAF Phase 9** was unauthorized and not executed (`0` files). **Phase 11** does not exist (`0` files). Do **not** conflate Goose Phase 9/10 scripts with the TBAF benchmark track.

---

## Quick Start *(Reference Steps Only — Not Executed During Documentation Polish)*

See [`REPRODUCIBILITY_AND_ENV_SETUP.md`](REPRODUCIBILITY_AND_ENV_SETUP.md) for the distinction between historically recorded versions and untested setup commands:

```powershell
# 1. Clone repositories into a common parent directory
git clone https://github.com/Done-2005/RTF-NRTF-Tokenizer.git
git -C RTF-NRTF-Tokenizer checkout 3ac8b213c170e3e5c92d7411bfc7636ada9b9438
git clone https://github.com/Done-2005/TBAF-Benchmarking.git

# 2. For Rust harnesses (bench_cli requires Repo A crates without duplicating them here)
#    Follow reference steps in rust_harnesses/CROSS_REPO_BUILD.md
```

Where corresponding benchmark results, CSVs, diagnostic reports, figures, and manifests live: **[`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence)** (`EVIDENCE_INDEX.md`).

## What Does NOT Belong Here

- Canonical or competing copies of RTF/NRTF tokenizer implementations → **Repository A (`RTF-NRTF-Tokenizer`)**.
- Historical benchmark outputs, frozen CSV/JSON results, diagnostic reports, or final figure exports → **Repository B (`TBAF-Evidence`)**.

> **Copy-First Archive Status:** All historical phase outputs (`phase6..10`, `publication_figures_redesign`, and the `20` files in `tbaf/{reports,charts}/`) have been **copied and SHA-256 verified** in Repository B (`tbaf_historical_benchmarks/`). Original copies remain here untouched pending explicit separate cleanup approval.
