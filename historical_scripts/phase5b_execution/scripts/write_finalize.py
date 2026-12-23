import json, hashlib, datetime, os
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
s = r"""# Finalize Phase 5B after batch completes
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
"""
(base/'scripts'/'finalize_phase5b.py').write_text(s,encoding='utf-8')
# publication blocker
(base/'evidence'/'GITHUB_PUBLICATION_BLOCKER.md').write_text(f"""# GitHub Publication Blocker (Phase 5B)

Generated: {now}

## Status
NOT PUBLISHED.

## Blockers / checks
- `gh` CLI: NOT FOUND on PATH.
- `git`: present (`git version 2.56.1.windows.2`) but `C:\\Users\\Done m s\\RTF-V5` is NOT a git repository (no `.git`).
- No remotes inspected (no repo).
- No authenticated push method established in this session.
- Publication also gated by scientific audit and by rights restrictions (do not publish restricted datasets/rights-uncleared NRTF package).

## Required before claiming publication
1. Identify existing target repos/remotes (TBAF-Benchmarking, TBAF-Evidence, RTF-NRTF-Tokenizer) and confirm auth.
2. Publish only permitted artifacts (no restricted datasets, no secrets, no rights-uncleared packages).
3. For any uploaded checkpoint/release asset: record original SHA-256, upload, download, recalculate SHA-256, verify equality, record result.
4. Do not force-push / rewrite history.
5. Maintain separate Phase 5 / Phase 5B directories.
""", encoding='utf-8')
print('ok')
