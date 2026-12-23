# Historical & Recovered Research Scripts (Repository C)

> **Status:** **Historical / Preserved — Not re-executed or currently validated for reuse.** This directory consolidates recovered original scripts and locked configs/manifests from local `RTF-V5/` without competing copies of canonical `RTF 0.2.1` or `NRTF` tokenizer implementations (reference **Repository A** at exact commit `3ac8b213c170e3e5c92d7411bfc7636ada9b9438`).

| Directory | Files | Track | Status Label | Contents |
|---|---:|---|---|---|
| `phase5_execution/` | `8` | TBAF | **Historical / Superseded** | `5` `.py` + `3` configs — Phase 5 LM training & campaign runner (`run_phase5.py`); init defect noted in later audits |
| `phase5b_execution/` | `31` | TBAF | **Historical / Superseded** | `28` `.py` + `2` configs + `1` supporting file — Phase 5B LM training & BPE scripts (`run_phase5b.py`) |
| `phase6_confirmatory_validation/` | `16` | TBAF | **Historical / Unredacted Originals** | `10` unique `.py` scripts (`run_phase6.py`, `benchmark_tokenizers.py`, `prepare_phase6_datasets.py`, `analyze_phase6.py`, `make_figures.py`, etc.) + `3` locked configs (`configs/`) + `3` dataset manifests (`manifests/`) |
| `phase7_rtf_nrtf_improvement/` | `5` | TBAF | **Historical / Phase 7** | `3` `.py` + `2` tests — includes `run_phase7_lm_check.py` (note `DEF-P7-01` & `split_subwords=False` LM fit) |
| `phase8_final_closure/` | `7` | TBAF | **Historical / Phase 8** | `5` `.py` + `2` tests — includes `run_phase8_lm_bounded.py` and `benchmark_phase8.py` |
| `goose_track/phase9/` | `13` | **Goose *(separate)*** | **Separate Track / Unvalidated for TBAF** | `13` `.py` — `NRTF_GOOSE_MODEL_RESEARCH_001` Phase 9 scripts (**NOT** TBAF Phase 9, which was unauthorized) |
| `goose_track/phase10/` | `151` | **Goose *(separate)*** | **Separate Track / Unvalidated for TBAF** | `151` `.py` — `NRTF_GOOSE_MODEL_RESEARCH_001` Phase 10 scripts (**NOT** TBAF Phase 10) |

- **Frozen companion archives:** Live in **Repository B** ([`Done-2005/TBAF-Evidence`](https://github.com/Done-2005/TBAF-Evidence); `goose_track_archive/` for Goose Phase 9/10).
- **Phase 11:** `0` pre-existing Phase 11 files exist; nothing was created or fabricated.
- **Provenance:** Exact source paths and SHA-256 hashes are recorded in [`../MIGRATION_PROVENANCE_REGISTER.csv`](../MIGRATION_PROVENANCE_REGISTER.csv).
