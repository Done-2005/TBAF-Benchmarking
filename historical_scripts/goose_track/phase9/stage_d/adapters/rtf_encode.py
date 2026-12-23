
import json,sys,hashlib,time,re
from pathlib import Path
from rtf import CanonicalTokenizer
inp=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
outp=Path(sys.argv[2])
corpus=inp['corpus']
train_ids=set(inp['train_ids'])
train_texts=[d['text'] for d in corpus if d['id'] in train_ids]
tok=CanonicalTokenizer()
tok.fit_texts(train_texts)
enc=[]
t0=time.perf_counter()
for d in corpus:
    ids=tok.encode_text(d['text'])
    enc.append({"id":d['id'],"text_hash":hashlib.sha256(d['text'].encode('utf-8')).hexdigest(),"ids":ids})
t1=time.perf_counter()
t2=time.perf_counter()
dec_ok=0
for e in enc:
    dec=tok.decode(e['ids']) # returns list[str] tokens
    e['decoded_tokens']=dec
    # roundtrip: join tokens as best-effort; RTF canonical decode is token-stream representation
    dec_str=' '.join(dec)
    e['decoded_str']=dec_str
    # exact match to normalized token stream not same as original text; record both
    orig=next(d['text'] for d in corpus if d['id']==e['id'])
    e['roundtrip_exact_original']=(dec_str==orig)
    # also check re-encode of decoded? not meaningful; just record
    if e['roundtrip_exact_original']: dec_ok+=1
t3=time.perf_counter()
vocab=tok.vocab()
res={"tokenizer":"relational_token_framework_canonical","package":"relational_token_framework","version":"0.2.2rc1","vocab_size":tok.vocab_size,
     "vocab_sample":list(vocab.items())[:30],
     "encode_seconds":t1-t0,"decode_seconds":t3-t2,"roundtrip_exact_original_rate":dec_ok/len(enc),
     "encoded":enc,"note":"CanonicalTokenizer fit_texts/encode_text/decode used. decode returns token strings (atom/stream representation), not original raw text; roundtrip_exact_original is therefore not the primary NRTF-equivalent metric. See D1 report."}
outp.write_text(json.dumps(res,ensure_ascii=False),encoding='utf-8',newline='\n')
print(json.dumps({"ok":True,"vocab":tok.vocab_size,"n":len(enc),"enc_s":t1-t0,"dec_s":t3-t2,"rt_orig":dec_ok/len(enc)}))
