import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
# mark status
s = (base/"PHASE5B_EXECUTION_STATUS.md").read_text(encoding='utf-8')
old="## Current stage\n- Stage A: Finalizing delegated decision register + preregistration (in progress)"
new="""## Current stage
- Stage A complete: delegated decisions D1-D22 recorded, preregistration final frozen (hash recorded), N0/N1 completed.
- Stage B in progress: dataset prep complete (GSM8K+MBPP copied from verified Phase 5; python_stdlib corpus built 12000/1500/1500), implementing/running bounded Phase 5B core matrix (21 runs) + NRTF N2 feasibility."""
if old in s:
    (base/"PHASE5B_EXECUTION_STATUS.md").write_text(s.replace(old,new),encoding='utf-8')
    print('updated')
else:
    print('not found')
