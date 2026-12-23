import json, hashlib, datetime
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
# update gate register with N0/N1 evidence
gate = {
 "generated": now,
 "candidate": {"name":"nrtf-aww-cleanroom-prototype","version":"0.1.0","import":"nrtf_aww_cleanroom","source_path":"NRTF_AWW_CLEANROOM_IMPLEMENTATION_001","status":"NON_CANONICAL_INTERNAL_PROTOTYPE"},
 "gates": {
   "G1":{"status":"FAIL_UNRESOLVED","evidence":"No owner-accepted canonical NRTF spec; prototype contract exists only. Existing NRTF research report marks canonical identity UNRESOLVED/NOT ACCEPTED."},
   "G2":{"status":"PARTIAL","evidence":"Prototype identity/version/hash recorded (NRTF_CANDIDATE_SOURCE_HASHES.sha256, candidate identity record). Not canonical acceptance."},
   "G3":{"status":"PASS_LOCAL_PROTOTYPE","evidence":"Pytest 60 passed in cleanroom source (nrtf_n0_n1_report.json). Local build/install reproducibility partially evidenced; no external clean-room install rerun in this session."},
   "G4":{"status":"FAIL_UNRESOLVED","evidence":"Rights/distribution review pending; cannot infer ownership. Local research-only."},
   "G5":{"status":"PASS_LOCAL_PROTOTYPE","evidence":"60 pytest tests passed; contract checks pass (NFC, unk/error, save/load, fresh-process). Scope limited to prototype."},
   "G6":{"status":"PARTIAL","evidence":"Contract round-trip exact on whitespace-joined NFC-normalized inputs (gsm8k train 0/500 mismatches, mbpp train 0/120). Val/test mismatch counts reflect OOV/normalization per contract (not original-byte guarantee). Historical 25.12% OOV remains HISTORICAL_UNVALIDATED."},
   "G7":{"status":"PARTIAL_LOCAL","evidence":"Measured on local GSM8K/MBPP manifests and attempted CodeSearchNet stream (CodeSearchNet load failed in env); python_stdlib corpus prepared. Not full external-corpus validation."},
   "G8":{"status":"PARTIAL","evidence":"Phase5B scripts/configs/manifests created; independent reproduction not performed."}
 },
 "comparative_claims_allowed": False,
 "n3_blocked": True,
 "n2_allowed_as_noncanonical_feasibility": True,
 "label":"NON-CANONICAL NRTF PROTOTYPE FEASIBILITY ONLY"
}
(base/"decisions"/"NRTF_ACCEPTANCE_GATE_REGISTER.json").write_text(json.dumps(gate,indent=2),encoding='utf-8')
(base/"decisions"/"NRTF_ACCEPTANCE_GATE_REGISTER.md").write_text(f"""# NRTF Acceptance Gate Register (Updated)

Generated: {now}
Candidate: nrtf-aww-cleanroom-prototype 0.1.0 (`nrtf_aww_cleanroom`, NON-CANONICAL)

| Gate | Status | Evidence |
|---|---|---|
| G1 Canonical architecture/spec | FAIL/UNRESOLVED | No owner-accepted canonical NRTF spec; existing report: UNRESOLVED/NOT ACCEPTED. |
| G2 Stable identity/version | PARTIAL | Prototype identity/version/source hashed; not canonical. |
| G3 Reproducible install/packaging | PASS (local prototype) | pytest 60 passed in source; no full external clean install in-session. |
| G4 License/ownership clearance | FAIL/UNRESOLVED | Rights/distribution review pending; local research only. |
| G5 Tokenization correctness | PASS (local prototype) | 60 pytest + contract/fresh-process checks pass. |
| G6 OOV/reconstruction behavior | PARTIAL | Contract-level roundtrip measured; OOV measured on GSM8K/MBPP; not original-byte guarantee. |
| G7 External-corpus validation | PARTIAL (local) | GSM8K/MBPP/python_stdlib local manifests; CodeSearchNet load failed. |
| G8 Reproducible benchmark implementation | PARTIAL | Scripts/manifests created; independent reproduction not performed. |

**Comparative claims allowed:** NO. **N3 blocked:** YES (G1/G4 unresolved). **N2 non-canonical feasibility:** allowed as bounded feasibility only.
""", encoding='utf-8')
print('ok')
