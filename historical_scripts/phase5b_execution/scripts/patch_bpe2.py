import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""    def fit(self, texts):
        # bounded for pure-python BPE: cap fit corpus and vocab for feasibility
        fit_texts = texts[:500] if len(texts)>500 else texts
        self.tok = ByteBpeTokenizer(target_vocab_size=1024); self.tok.fit(fit_texts)
        self.vocab_size = len(self.tok.vocab)"""
new="""    def fit(self, texts):
        # bounded for pure-python BPE: cap fit corpus and vocab for 6GB/CPU feasibility
        # (delegated; documented in amendment 003)
        fit_texts = texts[:100] if len(texts)>100 else texts
        self.tok = ByteBpeTokenizer(target_vocab_size=512); self.tok.fit(fit_texts)
        self.vocab_size = len(self.tok.vocab)"""
if old not in s:
    print('NOT FOUND')
else:
    p.write_text(s.replace(old,new),encoding='utf-8'); print('ok')
# also fix cache cap
p2=base/"scripts"/"run_phase5b.py"
s=p2.read_text(encoding='utf-8')
s=s.replace("bpe_fit_cap = 1000 if arm=='A0' else None","bpe_fit_cap = 100 if arm=='A0' else None")
p2.write_text(s,encoding='utf-8')
print('cap patched')
