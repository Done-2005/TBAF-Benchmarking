# Reproduction Guide (`reproduce.py`) — Plain-English Researcher Handbook

This guide is for **independent researchers, students, and technical reviewers**. You do not need to learn the internal layout of these repositories to inspect what can be reproduced, run an eligible phase or task, and verify outputs against the published evidence.

---

## 1. What Is This System?

[`reproduce.py`](reproduce.py) is a single pure-Python (stdlib-only) command-line tool that coordinates **existing verified evidence checks and tokenizer unit tests** across all three public repositories — **without** duplicating implementations, inventing data, or running unauthorized experiments.

## 2. What Research Can I Reproduce?

Out of **`23` catalogued tasks** across **`9` defined phases/tracks** *(Phase 11 does not exist)*:
- **`7` tasks are `FULLY REPRODUCIBLE`** purely from the three public GitHub repositories (`evidence-manifests`, `phase10-table-checks`, `tokenizer-rtf-021`, `tokenizer-rtf-030`, `tokenizer-nrtf-020`, `tokenizer-rtf-040-041`, `tokenizer-nrtf-030-031`).
- **`4` tasks are `REPRODUCIBLE WITH LIMITATIONS`** (external wheels, redacted `<workspace>` path, or unpublished datasets).
- **`2` tasks are `EXECUTION AVAILABLE, RESULT NOT FULLY VERIFIABLE`** (`reconstruction`, `python-bpe-bench`).
- **`7` tasks are `NOT REPRODUCIBLE`** (unpublished corpora, missing logits, `119` local-only checkpoints, unverified `torch`).
- **`2` separate-track Goose tasks are `DOCUMENTATION ONLY`** (`goose-phase9-archive`, `goose-phase10-archive`).
- **`1` task (`tbaf-phase9`) is `NOT AUTHORIZED`** (refused with exit code `3`).

Full tables: **[`REPRODUCIBILITY_MATRIX.md`](REPRODUCIBILITY_MATRIX.md)** · **[`TASK_SCRIPT_CATALOGUE.md`](TASK_SCRIPT_CATALOGUE.md)**.

## 3. What Do I Need to Download?

Clone all three repositories side-by-side:

```powershell
mkdir rtf-research
cd rtf-research
git clone https://github.com/Done-2005/RTF-NRTF-Tokenizer.git
git clone https://github.com/Done-2005/TBAF-Evidence.git
git clone https://github.com/Done-2005/TBAF-Benchmarking.git
cd TBAF-Benchmarking
```

*(Pinned base commits: A `65ce796e5612b88cbf598429a503f42a6dbaaf30`, B `8a981c7749f1096d94f7051e76b590401c0e6bcc`, C `30c616c2b67fe4211636c6785b93fd8a86506e42`.)*

If cloned elsewhere, pass `--repo-a <path>` and `--repo-b <path>`.

## 4. What Do I Need to Install?

- **For `--list`, `--phases`, `--info`, `--phase-info`, `--preflight`, `--dry-run`, and `--verify-evidence`:** **Python `>= 3.10` only** (zero external packages).
- **For tokenizer unit tests:** `pytest` in your virtual environment (`reproduce.py` never installs packages automatically).
- **For blocked/limited tasks:** See [`REPRODUCIBILITY_MATRIX.md`](REPRODUCIBILITY_MATRIX.md) (`datasets_prepared/`, `rustc`/`cargo`, `tokenizers==0.23.3`, `torch`).

## 5. How Do I Check Whether My Environment Is Ready?

```powershell
python reproduce.py --preflight
```

Checks OS, Python version, free disk space, `git`/`rustc`/`cargo`, installed Python packages, sibling repository paths, pinned commit hashes, and per-task readiness — **strictly read-only**.

## 6. How Do I Reproduce Everything Eligible?

```powershell
python reproduce.py --all --dry-run    # Preview every command (no execution, no files written)
python reproduce.py --all              # Run all 7 FULLY REPRODUCIBLE tasks; report blocked/unauth
```

*(Resume a partial run with `--out-dir reproduction_results/<run_id> --resume`.)*

## 7. How Do I Reproduce One Particular Phase?

```powershell
python reproduce.py --phases                                  # List all phases & auth status
python reproduce.py --phase-info phase10                      # 12-point metadata card
python reproduce.py --phase phase10 --dry-run                 # Preview Phase 10 checks
python reproduce.py --phase phase10                           # Run Phase 10 read-only checks
python reproduce.py --phase phase7 --task tokenizer-rtf-030   # Narrow to one task inside Phase 7
python reproduce.py --phase phase8 --dry-run                  # Phase 8 unit tests (+ blocked items)
python reproduce.py --phase phase9                            # Refused (exit code 3 — UNAUTHORIZED)
```

> **Note:** **TBAF Phase 9** is unauthorized and returns exit code `3`. **Goose Phase 9/10** (`goose-phase9`, `goose-phase10`) are `DOCUMENTATION ONLY` and also refuse execution with exit code `3`. **Phase 11** does not exist (exit code `2`).

## 8. How Do I Reproduce One Particular Task?

```powershell
python reproduce.py --list
python reproduce.py --info tokenizer-rtf-021
python reproduce.py --verify-evidence            # Shortcut: manifests + Phase 10 table checks
python reproduce.py --task tokenizer-rtf-021     # Canonical RTF 0.2.1 unit tests
python reproduce.py --task evidence-manifests    # Verify 7 core Repo B SHA-256 manifests
python reproduce.py --task phase10-table-checks  # Verify Phase 10 CSV invariants & 72/72 boundaries
```

## 9. How Do I Run an Individual Script Without the Orchestrator?

See **[`TASK_SCRIPT_CATALOGUE.md`](TASK_SCRIPT_CATALOGUE.md)** for standalone commands (copy-pasteable from repository root) and exact requirements for every script.

## 10. Where Are Results Saved?

Every non-dry run writes an isolated folder:

```text
reproduction_results/run_YYYYMMDD_HHMMSSZ/
├── manifest.json     # Run ID, scope, script/catalogue versions, OS/Python/repo HEADs
├── summary.json      # Machine-readable results, input SHA-256 hashes, seeds, durations
├── summary.csv       # Spreadsheet-ready summary table
├── REPORT.md         # Human-readable Markdown report
├── REPORT.html       # Browser-friendly HTML report
└── logs/             # Full stdout/stderr logs & per-check JSON details
```

Original evidence and published results are **never** overwritten.

## 11. How Do I Compare My Results With the Original Research?

Each run records **two separate columns** so running a script is never confused with reproducing a result:
- **Execution status:** `SUCCESS`, `FAILED`, `BLOCKED`, `NOT RUN`, `NOT AUTHORIZED`
- **Scientific comparison status:** `MATCH`, `MATCH WITHIN DOCUMENTED TOLERANCE`, `MISMATCH`, `NOT COMPARABLE`, `NOT VERIFIED`

Published comparison sources live in sibling `TBAF-Evidence/` (`campaigns/PHASE10_INDEPENDENT_EVIDENCE_VERIFICATION_001/FINAL_DECISION.md`, `PHASE10_MASTER_COMPARISON.csv`, `PHASE10_BPB_COMPARISON.csv`, `BOUNDARY_INTEGRITY_RESULTS.csv`, `RTF_NRTF_*_BENCHMARK_001/`).

## 12. What Does Each Reproducibility Status Mean?

- `FULLY REPRODUCIBLE` — All required inputs, scripts, config, procedure, and comparison materials are publicly available.
- `REPRODUCIBLE WITH LIMITATIONS` — Some original conditions/wheels/paths are missing or redacted.
- `EXECUTION AVAILABLE, RESULT NOT FULLY VERIFIABLE` — Code exists, but direct comparison evidence is absent.
- `NOT REPRODUCIBLE` — Required datasets, checkpoints, logits, or dependencies are unavailable.
- `DOCUMENTATION ONLY` — Archived for inspection; execution not authorized/supported here.
- `NOT AUTHORIZED` — Outside authorized scope (refused with exit code `3`).

## 13. What Should I Do If Execution Fails?

Inspect `logs/<task_id>.stderr.log`, re-run `python reproduce.py --preflight`, check missing sibling repos or `pytest`, and verify whether the failure is `FAILED` (execution error) or `BLOCKED` (missing input/authorization).

## 14. What Should I Do If My Results Differ?

If `comparison_status` is `MISMATCH`, inspect `logs/<task_id>.details.json` and open an issue on [`Done-2005/TBAF-Benchmarking`](https://github.com/Done-2005/TBAF-Benchmarking) attaching `manifest.json`, `summary.json`, and the log file. **Never modify historical evidence files.**
