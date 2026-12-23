import json, os, hashlib, datetime
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
# update status
status = f"""# PHASE 5B EXECUTION STATUS

Generated: {now}
Status: IN PROGRESS (bounded execution running)

## Current stage
- Stage A (complete): Delegated D1-D22 decisions recorded; preregistration frozen; N0/N1 NRTF gate/feasibility completed.
- Stage B (running): Bounded Phase 5B matrix executing (21 runs: A0/A1/A2 x 2 datasets x 3 seeds + N2 x gsm8k x 3 seeds).
- Stage C (pending): aggregate analysis, figures, reports, audit, manifests, GitHub publication.

## Completed
- Phase 5B workspace created: `TBAF_PHASE5B_EXECUTION_001/`
- Owner authorization recorded (delegated D1-D22). Decision register + rationale + amendments 001-003.
- Preregistration final frozen: `preregistration/PHASE5B_PREREGISTRATION_FINAL.md` (SHA256 recorded).
- Dataset prep: GSM8K/MBPP copied from verified Phase 5 prepared artifacts; python_stdlib corpus built (12000/1500/1500) with manifests.
- NRTF N0 identity/gate/feasibility: `evidence/nrtf_n0_n1/` (pytest 60 pass, contract/fresh-process checks, OOV/roundtrip characterization). Gates G1/G4 unresolved => N3 blocked; N2 allowed as NON-CANONICAL feasibility only.
- Smoke tests passed: A0 byte baseline, A1 Flat RTF, N2 NRTF prototype (bounded).

## Running
- `scripts/batch_run.py` executing bounded matrix (background). Output: `results/batch_runs.jsonl`.

## Bounded-execution note (delegated, documented)
- A0 baseline implemented as UTF-8 byte-level baseline (valid BPB) because pure-Python BPE was infeasible in-session (no tokenizers/sentencepiece). Amendment 003.
- Training capped to <=4000 train docs for runtime; eval capped to <=1000 docs/split; tokenizer metrics sampled <=1000 docs. Small n=3 seeds/cell (limited power, descriptive).

## Blocking issues / limitations
- No `gh` CLI found; git present. Publication requires authenticated push method or will be reported as blocker.
- NRTF G1/G4/G7/G8 unresolved; N3 comparative claims blocked.
- RTF BPB NOT COMPARABLE (no proven byte-likelihood mapping). NRTF BPB NOT COMPARABLE.
- N2 is NON-CANONICAL prototype feasibility only.

## Evidence locations
- Decisions/prereg: `TBAF_PHASE5B_EXECUTION_001/decisions/`, `preregistration/`
- Datasets/manifests: `TBAF_PHASE5B_EXECUTION_001/datasets_prepared/`, `manifests/`
- Runs/checkpoints: `TBAF_PHASE5B_EXECUTION_001/runs/`
- Results: `TBAF_PHASE5B_EXECUTION_001/results/`
- NRTF N0/N1: `TBAF_PHASE5B_EXECUTION_001/evidence/nrtf_n0_n1/`
- Scripts: `TBAF_PHASE5B_EXECUTION_001/scripts/`
"""
(base/'PHASE5B_EXECUTION_STATUS.md').write_text(status, encoding='utf-8')
print('ok')
