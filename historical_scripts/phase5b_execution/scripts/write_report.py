import json, datetime, hashlib
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
# claim evidence matrix skeleton
rows=[
["claim","track","status","evidence_path","notes"],
["Phase 5 preserved; not modified","PHASE5","SUPPORTED","TBAF_PHASE5_EXECUTION_001/results/run_completion_matrix.json","30/30 complete; Phase 5B uses separate directory"],
["Owner authorized delegated technical decisions D1-D22","PHASE5B","RECORDED","TBAF_PHASE5B_EXECUTION_001/decisions/OWNER_DECISION_REGISTER_FINAL.md","Delegated technical decisions; not owner-selected individual technical params"],
["Phase 5B preregistration frozen (delegated)","PHASE5B","SUPPORTED","TBAF_PHASE5B_EXECUTION_001/preregistration/PHASE5B_PREREGISTRATION_FINAL.md","SHA256 manifest present"],
["NRTF candidate identified as non-canonical prototype","NRTF","SUPPORTED_LIMITED","TBAF_PHASE5B_EXECUTION_001/decisions/NRTF_CANDIDATE_IDENTITY.md; evidence/nrtf_n0_n1/nrtf_candidate_identity.json","nrtf-aww-cleanroom-prototype 0.1.0; NON-CANONICAL"],
["NRTF G1 canonical identity","NRTF","NOT_SUPPORTED","decisions/NRTF_ACCEPTANCE_GATE_REGISTER.md","UNRESOLVED/NOT ACCEPTED"],
["NRTF G4 rights/ownership clearance","NRTF","UNRESOLVED","decisions/NRTF_ACCEPTANCE_GATE_REGISTER.md","No distribution/ownership claim"],
["NRTF local prototype correctness (pytest/contract)","NRTF","SUPPORTED_LOCAL_PROTOTYPE","evidence/nrtf_n0_n1/nrtf_pytest_result.json; nrtf_n0_n1_report.json","60 tests pass; fresh-process/save-load/contract checks pass"],
["NRTF OOV/roundtrip characterization (local corpora)","NRTF","SUPPORTED_LIMITED","evidence/nrtf_n0_n1/nrtf_n0_n1_report.json","Contract-level roundtrip; not original-byte guarantee; OOV measured on GSM8K/MBPP"],
["NRTF comparative LM superiority","NRTF","NOT_SUPPORTED_BLOCKED","decisions/NRTF_ACCEPTANCE_GATE_REGISTER.md","N3 blocked by unresolved G1/G4/G7/G8"],
["RTF vs BPE comparative claim (Phase 5B)","RTF/BPE","PENDING_RUNS","results/batch_runs.jsonl; runs/","Bounded n<=3 seeds/cell; descriptive only until complete+audited"],
["RTF BPB comparable to BPE","RTF","NOT_SUPPORTED","preregistration/PHASE5B_PREREGISTRATION_FINAL.md","No proven lossless original-byte likelihood mapping"],
["A0 byte baseline BPB measured","A0","PENDING_RUNS","runs/ (B00x result.json)","Byte baseline gives valid BPB; bounded execution"],
["GitHub publication completed with download+SHA256 verification","PUBLICATION","NOT_SUPPORTED","evidence/GITHUB_PUBLICATION_BLOCKER.md","No gh/auth/remote; not published"]
]
import csv
with (base/'evidence'/'PHASE5B_CLAIM_EVIDENCE_MATRIX.csv').open('w',newline='',encoding='utf-8') as f:
    csv.writer(f).writerows(rows)
# short final report
(base/'reports'/'PHASE5B_EXECUTION_REPORT.md').write_text(f"""# PHASE 5B Execution Report (Bounded, Delegated)

Generated: {now}
Status: IN PROGRESS (bounded matrix running). No unsupported claims.

## Owner authorization
Owner authorized Phase 5B and delegated technical decisions D1-D22 (2026-12-17). Decisions recorded as DELEGATED/EVIDENCE-DEFAULT/CONSTRAINT (not fabricated owner selections).

## What was completed
- Phase 5 preserved untouched (`TBAF_PHASE5_EXECUTION_001/`).
- Phase 5B workspace created: `TBAF_PHASE5B_EXECUTION_001/`.
- Delegated decision register + rationale + amendments 001-003: `decisions/`.
- Frozen preregistration: `preregistration/PHASE5B_PREREGISTRATION_FINAL.md` (manifest hashed).
- Datasets prepared with manifests:
  - GSM8K main (copied from verified Phase 5 prepared artifacts) `datasets_prepared/gsm8k/`
  - Python stdlib programming corpus (CPython 3.12.10 Lib) deterministic split 12000/1500/1500 `datasets_prepared/python_stdlib/`
  - MBPP diagnostic copied `datasets_prepared/mbpp/`
- NRTF N0/N1 completed (NON-CANONICAL): `evidence/nrtf_n0_n1/` (60 pytest pass, contract/fresh-process checks, OOV/roundtrip characterization). Gate register: G1/G4 unresolved => N3 blocked.
- Bounded execution running: 21 runs total (`configs/EXPERIMENT_MATRIX_FINAL.json` amendment_002). Smoke tests passed for A0/A1/N2.

## Bounded execution design (delegated, disclosed)
- A0 = UTF-8 byte-level baseline (valid BPB), due to in-session infeasibility of pure-Python BPE (no tokenizers/sentencepiece). Amendment 003.
- Core: A0/A1/A2 x (gsm8k_main, python_stdlib) x 3 seeds = 18 runs.
- N2: NON-CANONICAL NRTF prototype LM feasibility x gsm8k_main x 3 seeds = 3 runs.
- Train capped <=4000 docs/loop; eval <=1000 docs/split; metrics sampled <=1000 docs. Max steps 400 (GSM8K) / 600 (python_stdlib).
- Results are LIMITED POWER / DESCRIPTIVE. No confirmatory superiority claim.

## NRTF gate outcome
- G1 FAIL/UNRESOLVED, G4 FAIL/UNRESOLVED, others partial/pass-local-prototype (see `decisions/NRTF_ACCEPTANCE_GATE_REGISTER.md`).
- Therefore: NRTF comparative claims BLOCKED. N2 runs (if completed) are NON-CANONICAL FEASIBILITY ONLY.

## Comparability rules enforced
- RTF BPB: NOT COMPARABLE.
- NRTF BPB: NOT COMPARABLE.
- Tokenizer-stream BPT: descriptive only, not byte-comparable across tokenizers.
- RTF source-text reconstruction: NOT SUPPORTED (structured atom reconstruction reported separately).
- BPE/byte baseline: exact decode equality.

## Pending / next
- Wait for batch completion (`results/batch_runs.jsonl`).
- Run `scripts/finalize_phase5b.py` to aggregate + figures + manifest.
- Complete scientific/statistical audit and RTF/NRTF separated final reports.
- GitHub publication blocked (no gh/auth/remote). See `evidence/GITHUB_PUBLICATION_BLOCKER.md`.

## Artifacts
- Decisions: `decisions/`
- Prereg: `preregistration/`
- Scripts: `scripts/`
- Datasets/manifests: `datasets_prepared/`, `manifests/`
- Runs/checkpoints: `runs/`
- Raw batch log: `results/batch_runs.jsonl`
- NRTF N0/N1: `evidence/nrtf_n0_n1/`
- Status: `PHASE5B_EXECUTION_STATUS.md`
""", encoding='utf-8')
print('ok')
