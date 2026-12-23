import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""    bpe_fit_cap = 2000 if arm=='A0' else None
    if bpe_fit_cap and len(train_docs) > bpe_fit_cap:
        fit_docs_for_tok = train_docs[:bpe_fit_cap]"""
new="""    bpe_fit_cap = 1000 if arm=='A0' else None
    if bpe_fit_cap and len(train_docs) > bpe_fit_cap:
        fit_docs_for_tok = train_docs[:bpe_fit_cap]"""
if old not in s:
    print('NOT FOUND')
else:
    p.write_text(s.replace(old,new),encoding='utf-8'); print('ok')
