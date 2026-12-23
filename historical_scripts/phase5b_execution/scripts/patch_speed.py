import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""def tokens_per_byte(arm_obj, docs):
    total_tokens=0; total_bytes=0
    for d in docs:
        b=len(d.encode('utf-8')); total_bytes+=b
        if hasattr(arm_obj,'encode'):
            enc=arm_obj.encode(d)
            total_tokens += len(enc)
    return {'total_tokens':total_tokens,'total_utf8_bytes':total_bytes,'tokens_per_byte':(total_tokens/total_bytes if total_bytes else None)}"""
new="""def tokens_per_byte(arm_obj, docs):
    # cap for runtime (deterministic sample) on pure-python tokenizers
    sample = docs[:1000] if len(docs)>1000 else docs
    total_tokens=0; total_bytes=0
    for d in sample:
        b=len(d.encode('utf-8')); total_bytes+=b
        enc=arm_obj.encode(d)
        total_tokens += len(enc)
    return {'total_tokens':total_tokens,'total_utf8_bytes':total_bytes,'tokens_per_byte':(total_tokens/total_bytes if total_bytes else None),'sample_docs':len(sample),'sampled':len(sample)!=len(docs)}"""
if old not in s:
    print('NOT FOUND')
else:
    s=s.replace(old,new)

old2="""    def oov_stats(self, docs):
        total=sum(len(self.encode(d)) for d in docs)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'byte-level BPE; bytes covered'}"""
new2="""    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        total=sum(len(self.encode(d)) for d in sample)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'byte-level BPE; bytes covered','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}"""
if old2 not in s:
    print('NOT FOUND2')
else:
    s=s.replace(old2,new2)

# also cap NRTF/RTF oov_stats and tokens_per_byte loops by sampling
s=s.replace("""    def oov_stats(self, docs):\n        unk=0; total=0\n        for d in docs:\n            for a in self.atomize(d):""",
"""    def oov_stats(self, docs):\n        sample = docs[:1000] if len(docs)>1000 else docs\n        unk=0; total=0\n        for d in sample:\n            for a in self.atomize(d):""")
s=s.replace("""        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'RTF atom symbols: <unk> or unmapped => UNK'}""",
"""        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'RTF atom symbols: <unk> or unmapped => UNK','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}""")
# Factored
s=s.replace("""    def oov_stats(self, docs):\n        unk=0; total=0\n        for d in docs:\n            for a in self.atomize(d):\n                t,r,v=self._split(a); total+=1""",
"""    def oov_stats(self, docs):\n        sample = docs[:1000] if len(docs)>1000 else docs\n        unk=0; total=0\n        for d in sample:\n            for a in self.atomize(d):\n                t,r,v=self._split(a); total+=1""")
s=s.replace("""        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'factored <unk>/unmapped factor symbol => UNK'}""",
"""        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'factored <unk>/unmapped factor symbol => UNK','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}""")
# NRTF
s=s.replace("""    def oov_stats(self, docs):\n        unk=0; total=0\n        for d in docs:\n            ids=self.encode(d); total+=len(ids); unk+=sum(1 for i in ids if i==UNK)\n        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'NRTF prototype UNK token count (word-level whitespace+NFC contract); NON-CANONICAL'}""",
"""    def oov_stats(self, docs):\n        sample = docs[:1000] if len(docs)>1000 else docs\n        unk=0; total=0\n        for d in sample:\n            ids=self.encode(d); total+=len(ids); unk+=sum(1 for i in ids if i==UNK)\n        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'NRTF prototype UNK token count (word-level whitespace+NFC contract); NON-CANONICAL','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}""")

# also cap train eval/sequence build? train eval already uses train_docs[:2000] in eval call
# but sequence building uses full train docs - that's needed for training but can be capped for bounded run
old3="""    # build train seqs
    if arm in ('A2','A3'):
        train_seqs=[]
        for d in train_docs:
            fac=arm_obj.encode(d); train_seqs.extend(chunk_ids(fac,ctx))
        train_dl=DataLoader(FDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_f)"""
new3="""    # build train seqs (bounded for local 6GB/session feasibility)
    train_docs_for_train = train_docs[:4000] if len(train_docs)>4000 else train_docs
    if arm in ('A2','A3'):
        train_seqs=[]
        for d in train_docs_for_train:
            fac=arm_obj.encode(d); train_seqs.extend(chunk_ids(fac,ctx))
        train_dl=DataLoader(FDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_f)"""
if old3 in s: s=s.replace(old3,new3)
else: print('NOT FOUND3')

old4="""    else:
        train_seqs=[]
        for d in train_docs:
            ids=arm_obj.encode(d); train_seqs.extend(chunk_ids(ids,ctx))
        train_dl=DataLoader(SeqDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_collate)"""
new4="""    else:
        train_seqs=[]
        for d in train_docs_for_train:
            ids=arm_obj.encode(d); train_seqs.extend(chunk_ids(ids,ctx))
        train_dl=DataLoader(SeqDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_collate)"""
if old4 in s: s=s.replace(old4,new4)
else: print('NOT FOUND4')

# also cap train_eval/test/val tokenization for runtime in eval_split? eval_split encodes docs; use subset
old5="""    train_eval=eval_split(model,arm,arm_obj,train_docs[:2000],ctx,device,bs)
    val_eval=eval_split(model,arm,arm_obj,val_docs,ctx,device,bs)
    test_eval=eval_split(model,arm,arm_obj,test_docs,ctx,device,bs)"""
new5="""    train_eval=eval_split(model,arm,arm_obj,train_docs[:1000],ctx,device,bs)
    val_eval=eval_split(model,arm,arm_obj,val_docs[:1000],ctx,device,bs)
    test_eval=eval_split(model,arm,arm_obj,test_docs[:1000],ctx,device,bs)"""
if old5 in s: s=s.replace(old5,new5)
else: print('NOT FOUND5')

p.write_text(s,encoding='utf-8')
print('ok')
