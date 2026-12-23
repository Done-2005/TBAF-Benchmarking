import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""class BPEArm:
    name='A0_bpe_baseline'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        # bounded for pure-python BPE: cap fit corpus and vocab for 6GB/CPU feasibility
        # (delegated; documented in amendment 003)
        fit_texts = texts[:100] if len(texts)>100 else texts
        self.tok = ByteBpeTokenizer(target_vocab_size=512); self.tok.fit(fit_texts)
        self.vocab_size = len(self.tok.vocab)
    def encode(self, text): return self.tok.encode(text)
    def decode(self, ids): return self.tok.decode(ids)
    def source_roundtrip_status(self, text):
        try: return ('EXACT' if self.decode(self.encode(text))==text else 'LOSSY')
        except Exception: return 'NOT MEASURED'
    def structured_roundtrip_status(self, text): return 'NOT APPLICABLE'
    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        total=sum(len(self.encode(d)) for d in sample)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'byte-level BPE; bytes covered','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}"""
new="""class BPEArm:
    name='A0_byte_baseline'
    # Byte-level baseline (UTF-8 bytes). Delegated amendment 003: pure-python BPE was infeasible
    # in-session (no tokenizers/sentencepiece libs; pure-python fit/encode too slow on corpus).
    # Byte baseline preserves valid byte-level likelihood/BPB and exact decode.
    def __init__(self): self.vocab_size=260  # 4 specials + 256 bytes
    def fit(self, texts):
        self.vocab_size=260
    def encode(self, text):
        b=text.encode('utf-8')
        return [BOS] + [x+4 for x in b] + [EOS]
    def decode(self, ids):
        b=bytes([i-4 for i in ids if i>=4 and i<260])
        return b.decode('utf-8', errors='strict')
    def source_roundtrip_status(self, text):
        try: return ('EXACT' if self.decode(self.encode(text))==text else 'LOSSY')
        except Exception: return 'NOT MEASURED'
    def structured_roundtrip_status(self, text): return 'NOT APPLICABLE'
    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        total=sum(len(self.encode(d)) for d in sample)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'UTF-8 byte baseline; all bytes covered','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}"""
if old not in s:
    print('NOT FOUND')
    # debug
    import re
    idx=s.find('class BPEArm')
    print(repr(s[idx:idx+80]))
else:
    p.write_text(s.replace(old,new),encoding='utf-8'); print('ok')
