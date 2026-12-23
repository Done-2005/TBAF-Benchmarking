import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""class BPEArm:
    name='A0_bpe_baseline'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        self.tok = ByteBpeTokenizer(target_vocab_size=2048); self.tok.fit(texts)
        self.vocab_size = len(self.tok.vocab)"""
new="""class BPEArm:
    name='A0_bpe_baseline'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        # bounded for pure-python BPE: cap fit corpus and vocab for feasibility
        fit_texts = texts[:500] if len(texts)>500 else texts
        self.tok = ByteBpeTokenizer(target_vocab_size=1024); self.tok.fit(fit_texts)
        self.vocab_size = len(self.tok.vocab)"""
if old not in s:
    print('NOT FOUND')
else:
    p.write_text(s.replace(old,new),encoding='utf-8'); print('ok')
