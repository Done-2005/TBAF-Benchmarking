import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
# We'll reuse Phase 5 run logic by importing/adapting via a wrapper script; simpler to copy run_phase5.py and patch.
src=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5_EXECUTION_001\scripts\run_phase5.py").read_text(encoding='utf-8')
patches=[]
# add python_stdlib dataset root resolution
old = "def load_docs(ds_root, split):"
new = """def load_docs(ds_root, split):
    p = ds_root/f"{split}.jsonl"
    docs=[]
    for line in p.read_text(encoding='utf-8').splitlines():
        if line.strip(): docs.append(json.loads(line)['text'])
    return docs

def _load_docs_old(ds_root, split):"""
if old not in src:
    print('NOTFOUND')
else:
    src2=src.replace(old, new,1)
    # but wait - original had body; easier to just replace the function by regex-like manual approach
    pass
print('len',len(src))
