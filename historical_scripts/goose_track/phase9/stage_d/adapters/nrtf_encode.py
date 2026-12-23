
import json,sys,hashlib,time,statistics
from pathlib import Path
from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
inp=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
outp=Path(sys.argv[2])
corpus=inp['corpus']
train_ids=set(inp['train_ids'])
train_texts=[d['text'] for d in corpus if d['id'] in train_ids]
tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
tok.fit(train_texts)
# encode all
enc=[]
t0=time.perf_counter()
for d in corpus:
    ids=tok.encode(d['text'], add_eos=True)
    enc.append({"id":d['id'],"text_hash":hashlib.sha256(d['text'].encode('utf-8')).hexdigest(),"ids":ids})
t1=time.perf_counter()
# decode timing
t2=time.perf_counter()
dec_ok=0
for e in enc:
    dec=tok.decode(e['ids'], skip_special=True, stop_at_eos=True)
    # NRTF decode returns normalized whitespace-joined tokens; roundtrip exact to normalized form
    e['decoded']=dec
    # exact match against normalized input
    norm=tok.normalize(next(d['text'] for d in corpus if d['id']==e['id']))
    # whitespace normalize
    import re
    norm2=' '.join(norm.split())
    dec2=' '.join(dec.split())
    e['roundtrip_exact_normalized']= (norm2==dec2)
    if e['roundtrip_exact_normalized']: dec_ok+=1
t3=time.perf_counter()
res={"tokenizer":"nrtf_aww_cleanroom","version":"0.1.0","vocab_size":tok.vocab_size,
     "special_ids":{"PAD":0,"UNK":1,"EOS":2},"unknown_policy":"unk","normalization":"NFC",
     "encode_seconds":t1-t0,"decode_seconds":t3-t2,"roundtrip_exact_normalized_rate":dec_ok/len(enc),
     "encoded":enc}
outp.write_text(json.dumps(res,ensure_ascii=False),encoding='utf-8',newline='\n')
print(json.dumps({"ok":True,"vocab":tok.vocab_size,"n":len(enc),"enc_s":t1-t0,"dec_s":t3-t2,"rt":dec_ok/len(enc)}))
