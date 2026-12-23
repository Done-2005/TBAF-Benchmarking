# Finalize Phase 5B after batch completes
# Usage: py -3 TBAF_PHASE5B_EXECUTION_001/scripts/finalize_phase5b.py
import json, subprocess, sys, hashlib, datetime
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
py=sys.executable
for cmd in [ [py, str(base/'scripts/aggregate.py')], [py, str(base/'scripts/make_figures.py')] ]:
    print('RUN', cmd)
    r=subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout)
    if r.returncode!=0:
        print(r.stderr)
# write manifest
now=datetime.datetime.now().isoformat(timespec='seconds')
lines=[]
for p in sorted(base.rglob('*')):
    if p.is_file() and '.git' not in p.parts:
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(h+'  '+str(p.relative_to(base)).replace('\\','/'))
(base/'manifests'/'PHASE5B_EVIDENCE_MANIFEST.sha256').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('manifest entries', len(lines))
