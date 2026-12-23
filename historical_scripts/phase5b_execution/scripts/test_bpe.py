import time, json, sys
from pathlib import Path
WS=Path(r"C:\Users\Done m s\RTF-V5")
sys.path.insert(0, str(WS/"RTF_NRTF_PHASE5_DEFECT_RESOLUTION_001"/"TBAF"/"tokenizer_adapters"/"vendor"))
from bpe_tokenizer import ByteBpeTokenizer
# load small sample
docs=[]
for i,line in enumerate(open(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001\datasets_prepared\gsm8k\train.jsonl",'r',encoding='utf-8')):
    if i>=500: break
    docs.append(json.loads(line)['text'])
print('docs',len(docs))
t0=time.time(); tok=ByteBpeTokenizer(target_vocab_size=2048); tok.fit(docs); print('fit',time.time()-t0, 'vocab',len(tok.vocab))
ids=tok.encode(docs[0]); print('ids',len(ids))
