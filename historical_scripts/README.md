# Historical & Recovered Research Scripts (Repository C)

This directory consolidates recovered executable scripts and locked script configs from local `RTF-V5/` without competing copies of canonical `RTF 0.2.1` or `NRTF` tokenizer implementations:

- `phase5_execution/` (`5` `.py` + `3` configs) — Phase 5 LM training & campaign runner (`run_phase5.py`).
- `phase5b_execution/` (`28` `.py` + `2` configs + `1` supporting file) — Phase 5B LM training & BPE scripts (`run_phase5b.py`).
- `phase6_confirmatory_validation/scripts/` (`10` unique `.py`) — Original unredacted Phase 6 Confirmatory scripts including `run_phase6.py` (`GPTSmall` line 101, `FactoredGPTSmall` line 124), `benchmark_tokenizers.py`, `prepare_phase6_datasets.py`, `analyze_phase6.py`, and `make_figures.py`.
- `phase7_rtf_nrtf_improvement/` (`3` `.py` + `2` tests) — Includes `run_phase7_lm_check.py`.
- `phase8_final_closure/` (`5` `.py` + `2` tests) — Includes `run_phase8_lm_bounded.py` and `benchmark_phase8.py`.
- `goose_track/phase9/` (`13` `.py`) & `goose_track/phase10/` (`151` `.py`) — Separate `NRTF_GOOSE_MODEL_RESEARCH_001` Goose compiler track scripts (NOT TBAF Phase 9; frozen archives live in Repository B under `goose_track_archive/`).

**Phase 11:** `0` pre-existing Phase 11 files exist; nothing was created or fabricated.  
**Provenance:** Exact source paths and SHA-256 hashes are recorded in `../MIGRATION_PROVENANCE_REGISTER.csv`.
