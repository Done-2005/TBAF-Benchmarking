
import argparse, json, math, os, random, time, hashlib, sys, platform, gc
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

WS = Path(r"C:\Users\Done m s\RTF-V5")
sys.path.insert(0, str(WS/"packages"/"relational_token_framework"/"src"))
sys.path.insert(0, str(WS/"RTF_NRTF_PHASE5_DEFECT_RESOLUTION_001"/"TBAF"/"tokenizer_adapters"/"vendor"))
from rtf.tokenizer import RTFTokenizer
from bpe_tokenizer import ByteBpeTokenizer

SPECIALS = ["<pad>","<unk>","<bos>","<eos>"]
PAD,UNK,BOS,EOS = 0,1,2,3

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p): return sha256_bytes(Path(p).read_bytes())
def sha256_text(s): return sha256_bytes(s.encode('utf-8'))
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S')

def set_seed(seed):
    random.seed(seed); os.environ['PYTHONHASHSEED']=str(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    try: torch.use_deterministic_algorithms(True)
    except Exception: pass

def load_docs(ds_root, split):
    docs=[]
    for line in (ds_root/f"{split}.jsonl").read_text(encoding='utf-8').splitlines():
        if line.strip(): docs.append(json.loads(line)['text'])
    return docs

class BPEArm:
    name='bpe_baseline'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        self.tok = ByteBpeTokenizer(target_vocab_size=2048); self.tok.fit(texts)
        self.vocab_size = len(self.tok.vocab)
    def encode(self, text): return self.tok.encode(text)
    def decode(self, ids): return self.tok.decode(ids)
    def source_roundtrip_status(self, text):
        try:
            dec=self.decode(self.encode(text)); return ('EXACT' if dec==text else 'LOSSY')
        except Exception: return 'NOT MEASURED'
    def structured_roundtrip_status(self, text): return 'NOT APPLICABLE'

class FlatRTFArm:
    name='flat_rtf'
    def __init__(self): self.tok=None; self.atom_to_id={}; self.id_to_atom={}; self.vocab_size=None
    def fit(self, texts):
        self.tok = RTFTokenizer(kind='atoms'); self.tok.fit_texts(texts)
        atoms = list(self.tok.stoi.keys())
        # stable order: specials first then sorted rest
        specials=[s for s in SPECIALS if s in atoms]
        rest=sorted([a for a in atoms if a not in SPECIALS])
        ordered=specials + rest
        self.atom_to_id={a:i for i,a in enumerate(ordered)}
        self.id_to_atom={i:a for a,i in self.atom_to_id.items()}
        self.vocab_size=len(self.atom_to_id)
    def atomize(self, text):
        # Canonical RTF atomization as flat symbol stream.
        # RTFTokenizer(kind='atoms').encode_text returns token IDs over the fitted atom symbol vocab (T:/R:/V:/specials).
        # We map IDs back to symbol strings via itos. This is the actual atom stream (same as tokenizer identity).
        ids = self.tok.encode_text(text)
        itos = self.tok.itos
        syms = []
        for i in ids:
            if i < 0 or i >= len(itos):
                syms.append('<unk>')
            else:
                sym = itos[i]
                # keep only non-special atom symbols in the content stream; specials handled separately
                if sym in ('<pad>','<bos>','<eos>'):
                    continue
                syms.append(sym)
        return syms
    def encode(self, text):
        atoms=self.atomize(text)
        ids=[self.atom_to_id.get(a,UNK) for a in atoms]
        ids.append(EOS); return ids
    def decode(self, ids):
        atoms=[self.id_to_atom.get(i,'<unk>') for i in ids if i not in (PAD,BOS,EOS)]
        return ' '.join(atoms)
    def source_roundtrip_status(self, text): return 'NOT SUPPORTED'
    def structured_roundtrip_status(self, text):
        try:
            atoms=self.atomize(text)
            ids=[self.atom_to_id.get(a,UNK) for a in atoms]
            dec=[self.id_to_atom.get(i,'<unk>') for i in ids]
            return 'EXACT' if dec==atoms else 'LOSSY'
        except Exception: return 'NOT MEASURED'

class FactoredRTFArm:
    name='factored_rtf'
    def __init__(self):
        self.flat=FlatRTFArm(); self.type_vocab={}; self.role_vocab={}; self.value_vocab={}; self.vocab_sizes=None
    def _ensure(self,v,s):
        if s not in v: v[s]=len(v)
    def _split(self, atom):
        if atom.startswith('T:'): return atom,'<none>','<none>'
        if atom.startswith('R:'): return '<none>',atom,'<none>'
        return '<none>','<none>',atom
    def fit(self, texts):
        self.flat.fit(texts)
        for s in SPECIALS+['<none>']:
            for v in (self.type_vocab,self.role_vocab,self.value_vocab): self._ensure(v,s)
        for atom in self.flat.atom_to_id.keys():
            if atom in SPECIALS: continue
            t,r,val=self._split(atom)
            self._ensure(self.type_vocab,t); self._ensure(self.role_vocab,r); self._ensure(self.value_vocab,val)
        self.vocab_sizes={'type':len(self.type_vocab),'role':len(self.role_vocab),'value':len(self.value_vocab),'flat_atom':self.flat.vocab_size}
    def atomize(self,text): return self.flat.atomize(text)
    def encode(self,text):
        atoms=self.atomize(text)
        out=[]
        for a in atoms:
            t,r,v=self._split(a)
            out.append((self.type_vocab.get(t,UNK), self.role_vocab.get(r,UNK), self.value_vocab.get(v,UNK)))
        out.append((self.type_vocab.get('<eos>',EOS), self.role_vocab.get('<eos>',EOS), self.value_vocab.get('<eos>',EOS)))
        return out
    def decode(self, factors):
        inv_t={v:k for k,v in self.type_vocab.items()}; inv_r={v:k for k,v in self.role_vocab.items()}; inv_v={v:k for k,v in self.value_vocab.items()}
        atoms=[]
        for t,r,v in factors:
            ts,rs,vs=inv_t.get(t,'<unk>'),inv_r.get(r,'<unk>'),inv_v.get(v,'<unk>')
            if '<eos>' in (ts,rs,vs) or '<pad>' in (ts,rs,vs): continue
            for s in (ts,rs,vs):
                if s not in ('<none>','<unk>','<pad>','<bos>','<eos>'): atoms.append(s); break
            else: atoms.append('<unk>')
        return ' '.join(atoms)
    def source_roundtrip_status(self,text): return 'NOT SUPPORTED'
    def structured_roundtrip_status(self,text):
        try:
            atoms=self.atomize(text)
            factors=self.encode(text)[:-1] # drop eos
            inv_t={v:k for k,v in self.type_vocab.items()}; inv_r={v:k for k,v in self.role_vocab.items()}; inv_v={v:k for k,v in self.value_vocab.items()}
            dec=[]
            for t,r,v in factors:
                ts,rs,vs=inv_t.get(t,'<unk>'),inv_r.get(r,'<unk>'),inv_v.get(v,'<unk>')
                for s in (ts,rs,vs):
                    if s not in ('<none>','<unk>','<pad>','<bos>','<eos>'): dec.append(s); break
                else: dec.append('<unk>')
            return 'EXACT' if dec==atoms else 'LOSSY'
        except Exception: return 'NOT MEASURED'

# models
class CausalBlock(nn.Module):
    def __init__(self,d,heads,ffn,dropout=0.0):
        super().__init__(); self.ln1=nn.LayerNorm(d); self.attn=nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.ln2=nn.LayerNorm(d); self.fc1=nn.Linear(d,ffn); self.gelu=nn.GELU(); self.fc2=nn.Linear(ffn,d)
    def forward(self,x,mask):
        h=self.ln1(x); a,_=self.attn(h,h,h,attn_mask=mask,need_weights=False); x=x+a
        h=self.ln2(x); x=x+self.fc2(self.gelu(self.fc1(h))); return x

class GPTSmall(nn.Module):
    def __init__(self,vocab_size,d_model=256,n_layers=6,n_heads=8,ffn=1024,ctx=256,dropout=0.0):
        super().__init__(); self.ctx=ctx
        self.tok_emb=nn.Embedding(vocab_size,d_model,padding_idx=PAD)
        self.pos_emb=nn.Embedding(ctx,d_model)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,ffn,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        self.lm_head.weight=self.tok_emb.weight
        self.register_buffer('causal_mask', torch.triu(torch.ones(ctx,ctx,dtype=torch.bool), diagonal=1))
    def forward(self,idx):
        b,t=idx.shape; pos=torch.arange(t,device=idx.device).unsqueeze(0)
        x=self.drop(self.tok_emb(idx)+self.pos_emb(pos))
        mask=self.causal_mask[:t,:t]
        for blk in self.blocks: x=blk(x,mask)
        return self.lm_head(self.ln_f(x))

class FactoredGPTSmall(nn.Module):
    def __init__(self,type_vocab,role_vocab,value_vocab,d_model=224,n_layers=8,n_heads=8,ffn=768,ctx=256,dropout=0.0):
        super().__init__(); self.ctx=ctx
        self.type_emb=nn.Embedding(type_vocab,d_model,padding_idx=PAD)
        self.role_emb=nn.Embedding(role_vocab,d_model,padding_idx=PAD)
        self.value_emb=nn.Embedding(value_vocab,d_model,padding_idx=PAD)
        self.pos_emb=nn.Embedding(ctx,d_model)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,ffn,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.value_head=nn.Linear(d_model,value_vocab,bias=False); self.value_head.weight=self.value_emb.weight
        self.type_head=nn.Linear(d_model,type_vocab,bias=False)
        self.role_head=nn.Linear(d_model,role_vocab,bias=False)
        self.register_buffer('causal_mask', torch.triu(torch.ones(ctx,ctx,dtype=torch.bool), diagonal=1))
    def forward(self,type_ids,role_ids,value_ids):
        b,t=type_ids.shape; pos=torch.arange(t,device=type_ids.device).unsqueeze(0)
        x=self.drop(self.type_emb(type_ids)+self.role_emb(role_ids)+self.value_emb(value_ids)+self.pos_emb(pos))
        mask=self.causal_mask[:t,:t]
        for blk in self.blocks: x=blk(x,mask)
        x=self.ln_f(x)
        return self.type_head(x), self.role_head(x), self.value_head(x)

def count_params(model):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers=sum(p.numel() for p in model.buffers())
    emb=0
    for n,p in model.named_parameters():
        if 'emb' in n or 'head' in n and 'weight' in n and p.data_ptr()==model.tok_emb.weight.data_ptr() if hasattr(model,'tok_emb') else False:
            pass
    # rough breakdown
    emb_names=[n for n,_ in model.named_parameters() if 'emb' in n]
    emb_params=sum(p.numel() for n,p in model.named_parameters() if any(k in n for k in ['emb'] ))
    return {'total_params':total,'trainable_params':trainable,'non_trainable_params':total-trainable,'buffer_params':buffers,'embedding_params':emb_params,'non_embedding_params':trainable-emb_params}

def chunk_ids(ids, ctx):
    out=[]
    for i in range(0, max(1,len(ids)-1), ctx):
        c=ids[i:i+ctx]
        if len(c)>=2: out.append(c)
    return out

class SeqDataset(Dataset):
    def __init__(self,seqs): self.seqs=seqs
    def __len__(self): return len(self.seqs)
    def __getitem__(self,i): return torch.tensor(self.seqs[i],dtype=torch.long)

def pad_collate(batch,pad_id=PAD):
    m=max(len(x) for x in batch); out=torch.full((len(batch),m),pad_id,dtype=torch.long)
    for i,x in enumerate(batch): out[i,:len(x)]=x
    return out

class FactoredSeqDataset(Dataset):
    def __init__(self,seqs): self.seqs=seqs
    def __len__(self): return len(self.seqs)
    def __getitem__(self,i):
        s=self.seqs[i]; return (torch.tensor([x[0] for x in s],dtype=torch.long),torch.tensor([x[1] for x in s],dtype=torch.long),torch.tensor([x[2] for x in s],dtype=torch.long))

def pad_collate_factored(batch,pad_id=PAD):
    m=max(len(x[0]) for x in batch)
    T=torch.full((len(batch),m),pad_id,dtype=torch.long); R=torch.full((len(batch),m),pad_id,dtype=torch.long); V=torch.full((len(batch),m),pad_id,dtype=torch.long)
    for i,(t,r,v) in enumerate(batch): T[i,:len(t)]=t; R[i,:len(r)]=r; V[i,:len(v)]=v
    return T,R,V

@torch.no_grad()
def eval_flat(model, loader, device):
    model.eval(); total_nll=0.0; total_tok=0
    for xb in loader:
        xb=xb.to(device); inp=xb[:,:-1]; tgt=xb[:,1:]
        logits=model(inp)
        loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)), tgt.reshape(-1), ignore_index=PAD, reduction='sum')
        total_nll += loss.item(); total_tok += (tgt!=PAD).sum().item()
    bpt=(total_nll/math.log(2)/total_tok) if total_tok else None
    return {'nll_nats':total_nll,'nll_bits':total_nll/math.log(2),'scored_tokens':total_tok,'bpt':bpt,'avg_loss_nats_per_token':(total_nll/total_tok) if total_tok else None}

@torch.no_grad()
def eval_factored(model, loader, device):
    model.eval(); total_nll=0.0; total_tok=0
    for T,R,V in loader:
        T,R,V=T.to(device),R.to(device),V.to(device)
        inpT,inpR,inpV=T[:,:-1],R[:,:-1],V[:,:-1]
        tgtT,tgtR,tgtV=T[:,1:],R[:,1:],V[:,1:]
        lt,lr,lv=model(inpT,inpR,inpV)
        mask=(tgtV!=PAD)
        n=mask.sum().item();
        if n==0: continue
        loss_t=nn.functional.cross_entropy(lt.reshape(-1,lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD, reduction='sum')
        loss_r=nn.functional.cross_entropy(lr.reshape(-1,lr.size(-1)), tgtR.reshape(-1), ignore_index=PAD, reduction='sum')
        loss_v=nn.functional.cross_entropy(lv.reshape(-1,lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD, reduction='sum')
        total_nll += (loss_t+loss_r+loss_v).item(); total_tok += n
    bpt=(total_nll/math.log(2)/total_tok) if total_tok else None
    return {'nll_nats':total_nll,'nll_bits':total_nll/math.log(2),'scored_tokens':total_tok,'bpt':bpt,'avg_loss_nats_per_token':(total_nll/total_tok) if total_tok else None, 'note':'BPT computed over factor-token positions (type+role+value joint NLL / value positions); tokenizer-stream dependent; reported transparently'}

def get_model_config(arm, vocab_size_or_sizes, dataset_name):
    # Tuned per arm x dataset to land within ~5M trainable params (+/-1%) given actual fitted vocab sizes.
    # Documented tradeoff: vocab size differs by tokenizer/dataset, so depth/width is adjusted.
    if dataset_name == 'mbpp_sanitized':
        if arm=='bpe_baseline':
            return {'d_model':320,'n_layers':4,'n_heads':8,'ffn':1024,'ctx':256} # 5,013,376 (vocab 2048)
        if arm=='flat_rtf':
            return {'d_model':256,'n_layers':7,'n_heads':8,'ffn':768,'ctx':256}  # 5,008,640 (vocab 1303)
        if arm=='factored_rtf':
            return {'d_model':256,'n_layers':7,'n_heads':8,'ffn':768,'ctx':256}  # ~5,018,624 (mbpp factors 6/21/1288)
    elif dataset_name == 'gsm8k_main':
        if arm=='bpe_baseline':
            return {'d_model':320,'n_layers':4,'n_heads':8,'ffn':1024,'ctx':256} # 5,013,376 (vocab 2048)
        if arm=='flat_rtf':
            # GSM8K induces large RTF atom value vocab (many numeric/string values); shrink d_model to keep ~5M.
            return {'d_model':192,'n_layers':6,'n_heads':8,'ffn':512,'ctx':256}  # 5,027,904 (vocab 15107)
        if arm=='factored_rtf':
            return {'d_model':192,'n_layers':6,'n_heads':8,'ffn':512,'ctx':256}  # 5,036,736 (factors 8/26/15085)
    # fallback
    return {'d_model':256,'n_layers':6,'n_heads':8,'ffn':1024,'ctx':256}

def build_model(arm, arm_obj, cfg):
    if arm=='factored_rtf':
        vs=arm_obj.vocab_sizes
        model=FactoredGPTSmall(vs['type'],vs['role'],vs['value'],d_model=cfg['d_model'],n_layers=cfg['n_layers'],n_heads=cfg['n_heads'],ffn=cfg['ffn'],ctx=cfg['ctx'])
    else:
        model=GPTSmall(arm_obj.vocab_size,d_model=cfg['d_model'],n_layers=cfg['n_layers'],n_heads=cfg['n_heads'],ffn=cfg['ffn'],ctx=cfg['ctx'])
    return model

def measure_roundtrip(arm_obj, docs, max_docs=200):
    n=0; ok_src=0; ok_struct=0; statuses_src={}; statuses_struct={}
    for d in docs[:max_docs]:
        n+=1
        s=arm_obj.source_roundtrip_status(d); statuses_src[s]=statuses_src.get(s,0)+1
        if s=='EXACT': ok_src+=1
        st=arm_obj.structured_roundtrip_status(d); statuses_struct[st]=statuses_struct.get(st,0)+1
        if st=='EXACT': ok_struct+=1
    return {
        'n_docs':n,
        'source_text':{'exact':ok_src,'statuses':statuses_src,'exact_rate': (ok_src/n if n else None), 'note':'EXACT only if byte-identical after decode; NOT SUPPORTED means contract does not support source-text decode'},
        'structured':{'exact':ok_struct,'statuses':statuses_struct,'exact_rate': (ok_struct/n if n else None)}
    }

def measure_efficiency(arm, arm_obj, docs, ctx=256):
    lengths=[]; total_tokens=0; total_bytes=0
    t0=time.perf_counter()
    for d in docs:
        ids=arm_obj.encode(d)
        l=len(ids); lengths.append(l); total_tokens+=l; total_bytes+=len(d.encode('utf-8'))
    enc_s=time.perf_counter()-t0
    # decode sample
    sample=docs[:min(100,len(docs))]
    t1=time.perf_counter()
    for d in sample:
        ids=arm_obj.encode(d); _=arm_obj.decode(ids)
    dec_s=time.perf_counter()-t1
    return {
        'docs':len(docs),'total_tokens':total_tokens,'total_utf8_bytes':total_bytes,
        'tokens_per_utf8_byte': (total_tokens/total_bytes) if total_bytes else None,
        'avg_seq_len_tokens': (sum(lengths)/len(lengths)) if lengths else None,
        'max_seq_len_tokens': max(lengths) if lengths else None,
        'encode_seconds':enc_s,'decode_seconds_sample_100':dec_s,
        'encode_docs_per_sec': (len(docs)/enc_s) if enc_s else None,
        'decode_docs_per_sec': (len(sample)/dec_s) if dec_s else None,
    }



def count_oov_flat(arm, arm_obj, docs):
    # for BPE: no OOV by byte construction; for RTF atom mapping unknowns map to UNK
    unk=0; total=0
    if arm=='bpe_baseline':
        # every byte maps; no UNK token in encoding
        for d in docs:
            ids=arm_obj.encode(d); total+=len(ids)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'byte-level BPE; bytes covered; no UNK expected'}
    else:
        for d in docs:
            atoms=arm_obj.atomize(d)
            for a in atoms:
                total+=1
                # Count both unmapped symbols and explicit <unk> symbols emitted by tokenizer
                if a == '<unk>' or (arm_obj.atom_to_id.get(a,UNK)==UNK and a not in arm_obj.atom_to_id):
                    unk+=1
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'RTF atom symbols: <unk> emitted by tokenizer or unseen symbols mapped to UNK; counted as unknown. Source-text not reconstructed.'}

def count_oov_factored(arm_obj, docs):
    unk=0; total=0
    for d in docs:
        atoms=arm_obj.atomize(d)
        for a in atoms:
            t,r,v=arm_obj._split(a)
            total+=1
            # explicit unk or unmapped
            is_unk = (a == '<unk>') or (arm_obj.type_vocab.get(t,UNK)==UNK and t not in arm_obj.type_vocab) or (arm_obj.role_vocab.get(r,UNK)==UNK and r not in arm_obj.role_vocab) or (arm_obj.value_vocab.get(v,UNK)==UNK and v not in arm_obj.value_vocab)
            if is_unk: unk+=1
    return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'factored type/role/value: <unk> or unseen factor symbol mapped to UNK; counted as unknown.'}

def make_sequences_flat(arm_obj, docs, ctx):
    seqs=[]
    for d in docs:
        ids=arm_obj.encode(d)
        seqs.extend(chunk_ids(ids, ctx))
    return seqs

def make_sequences_factored(arm_obj, docs, ctx):
    seqs=[]
    for d in docs:
        fac=arm_obj.encode(d)
        for i in range(0,max(1,len(fac)-1),ctx):
            c=fac[i:i+ctx]
            if len(c)>=2: seqs.append(c)
    return seqs

def train_one(cfg):
    run_dir=Path(cfg['run_dir']); run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    log_path=run_dir/'train.log'
    def log(msg):
        line=f"[{now()}] {msg}"; print(line, flush=True); 
        with log_path.open('a',encoding='utf-8') as lf: lf.write(line+'\n')
    set_seed(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds_root=Path(cfg['dataset_root'])
    train_docs=load_docs(ds_root,'train'); val_docs=load_docs(ds_root,'validation'); test_docs=load_docs(ds_root,'test')
    # fit tokenizer on train only
    if cfg['arm']=='bpe_baseline': arm_obj=BPEArm()
    elif cfg['arm']=='flat_rtf': arm_obj=FlatRTFArm()
    elif cfg['arm']=='factored_rtf': arm_obj=FactoredRTFArm()
    else: raise ValueError(cfg['arm'])
    t0=time.perf_counter(); arm_obj.fit(train_docs); fit_s=time.perf_counter()-t0
    log(f"fitted tokenizer {cfg['arm']} in {fit_s:.2f}s")

    model_cfg=get_model_config(cfg['arm'], None, cfg['dataset_name'])
    model=build_model(cfg['arm'], arm_obj, model_cfg).to(device)
    params=count_params(model)
    log(f"model params {params}")

    # data
    ctx=model_cfg['ctx']
    if cfg['arm']=='factored_rtf':
        train_seqs=make_sequences_factored(arm_obj, train_docs, ctx)
        val_seqs=make_sequences_factored(arm_obj, val_docs, ctx)
        test_seqs=make_sequences_factored(arm_obj, test_docs, ctx)
        train_loader=DataLoader(FactoredSeqDataset(train_seqs), batch_size=cfg['microbatch'], shuffle=True, collate_fn=pad_collate_factored)
        val_loader=DataLoader(FactoredSeqDataset(val_seqs), batch_size=cfg['microbatch'], shuffle=False, collate_fn=pad_collate_factored)
        test_loader=DataLoader(FactoredSeqDataset(test_seqs), batch_size=cfg['microbatch'], shuffle=False, collate_fn=pad_collate_factored)
    else:
        train_seqs=make_sequences_flat(arm_obj, train_docs, ctx)
        val_seqs=make_sequences_flat(arm_obj, val_docs, ctx)
        test_seqs=make_sequences_flat(arm_obj, test_docs, ctx)
        train_loader=DataLoader(SeqDataset(train_seqs), batch_size=cfg['microbatch'], shuffle=True, collate_fn=pad_collate)
        val_loader=DataLoader(SeqDataset(val_seqs), batch_size=cfg['microbatch'], shuffle=False, collate_fn=pad_collate)
        test_loader=DataLoader(SeqDataset(test_seqs), batch_size=cfg['microbatch'], shuffle=False, collate_fn=pad_collate)

    opt=torch.optim.AdamW(model.parameters(), lr=cfg['lr_peak'], betas=tuple(cfg['betas']), eps=cfg['eps'], weight_decay=cfg['weight_decay'])
    def lr_for(step):
        if step < cfg['warmup_steps']: return cfg['lr_peak'] * (step+1)/max(1,cfg['warmup_steps'])
        progress=(step-cfg['warmup_steps'])/max(1,cfg['max_steps']-cfg['warmup_steps'])
        return cfg['lr_min'] + 0.5*(cfg['lr_peak']-cfg['lr_min'])*(1+math.cos(math.pi*progress))
    scaler=None
    model.train()
    step=0; accum=cfg['grad_accum']; t_train0=time.perf_counter(); losses=[]
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    data_iter=iter(train_loader)
    while step < cfg['max_steps']:
        opt.zero_grad(set_to_none=True)
        batch_loss=0.0
        for _ in range(accum):
            try: batch=next(data_iter)
            except StopIteration: data_iter=iter(train_loader); batch=next(data_iter)
            if cfg['arm']=='factored_rtf':
                T,R,V=batch; T,R,V=T.to(device),R.to(device),V.to(device)
                inpT,inpR,inpV=T[:,:-1],R[:,:-1],V[:,:-1]; tgtT,tgtR,tgtV=T[:,1:],R[:,1:],V[:,1:]
                lt,lr,lv=model(inpT,inpR,inpV)
                loss_t=nn.functional.cross_entropy(lt.reshape(-1,lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD)
                loss_r=nn.functional.cross_entropy(lr.reshape(-1,lr.size(-1)), tgtR.reshape(-1), ignore_index=PAD)
                loss_v=nn.functional.cross_entropy(lv.reshape(-1,lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD)
                loss=(loss_t+loss_r+loss_v)/accum
            else:
                xb=batch.to(device); inp=xb[:,:-1]; tgt=xb[:,1:]
                logits=model(inp)
                loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)/accum
            loss.backward(); batch_loss += loss.item()
        lr=lr_for(step)
        for pg in opt.param_groups: pg['lr']=lr
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); step+=1; losses.append(batch_loss)
        if step % cfg['eval_every']==0 or step==1 or step==cfg['max_steps']:
            log(f"step {step}/{cfg['max_steps']} loss {batch_loss:.4f} lr {lr:.6g}")
    if torch.cuda.is_available(): torch.cuda.synchronize()
    train_s=time.perf_counter()-t_train0
    peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    peak_reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None

    # eval
    if cfg['arm']=='factored_rtf':
        val_metrics=eval_factored(model,val_loader,device)
        test_metrics=eval_factored(model,test_loader,device)
    else:
        val_metrics=eval_flat(model,val_loader,device)
        test_metrics=eval_flat(model,test_loader,device)

    # BPB
    test_utf8_bytes = sum(len(d.encode('utf-8')) for d in test_docs)
    if cfg['arm']=='bpe_baseline':
        bpb = (test_metrics['nll_bits']/test_utf8_bytes) if test_utf8_bytes else None
        bpb_status='MEASURED'
        bpb_note='NLL bits over BPE token sequence / original UTF-8 bytes of held-out test text. Mapping is byte-level BPE over UTF-8 bytes; verify in report.'
    else:
        bpb=None; bpb_status='NOT COMPARABLE'; bpb_note='RTF atom-sequence likelihood has no documented lossless deterministic mapping to original UTF-8 byte likelihood under current contract (source-text round-trip NOT SUPPORTED).'
    test_metrics['bpb']=bpb; test_metrics['bpb_status']=bpb_status; test_metrics['bpb_note']=bpb_note; test_metrics['test_utf8_bytes']=test_utf8_bytes
    val_utf8_bytes=sum(len(d.encode('utf-8')) for d in val_docs)
    if cfg['arm']=='bpe_baseline': val_metrics['bpb']=(val_metrics['nll_bits']/val_utf8_bytes) if val_utf8_bytes else None; val_metrics['bpb_status']='MEASURED'
    else: val_metrics['bpb']=None; val_metrics['bpb_status']='NOT COMPARABLE'
    val_metrics['val_utf8_bytes']=val_utf8_bytes

    # OOV / efficiency / roundtrip
    if cfg['arm']=='factored_rtf': oov=count_oov_factored(arm_obj, test_docs)
    else: oov=count_oov_flat(cfg['arm'], arm_obj, test_docs)
    eff=measure_efficiency(cfg['arm'], arm_obj, test_docs, ctx=model_cfg['ctx'])
    rt=measure_roundtrip(arm_obj, test_docs, max_docs=200)

    # save checkpoint
    ckpt_path=run_dir/'checkpoint.pt'
    torch.save({'model_state':model.state_dict(),'model_cfg':model_cfg,'arm':cfg['arm'],'dataset':cfg['dataset_name'],'seed':cfg['seed'],'params':params}, ckpt_path)
    ckpt_hash=sha256_file(ckpt_path)

    result={
        'run_id':cfg['run_id'],'arm':cfg['arm'],'dataset':cfg['dataset_name'],'seed':cfg['seed'],
        'status':'COMPLETED','device':str(device),'torch_version':torch.__version__,'platform':platform.platform(),
        'model_cfg':model_cfg,'params':params,
        'tokenizer':{'fit_seconds':fit_s,'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None)},
        'train':{'max_steps':cfg['max_steps'],'microbatch':cfg['microbatch'],'grad_accum':cfg['grad_accum'],'train_seconds':train_s,'gpu_hours':(train_s/3600.0),'final_train_loss':losses[-1] if losses else None,'losses_first_last':[losses[0],losses[-1]] if losses else None},
        'val_metrics':val_metrics,'test_metrics':test_metrics,
        'oov':oov,'efficiency':eff,'roundtrip':rt,
        'memory':{'peak_alloc_bytes':peak_alloc,'peak_reserved_bytes':peak_reserved},
        'checkpoint':{'path':str(ckpt_path),'sha256':ckpt_hash,'bytes':ckpt_path.stat().st_size},
        'timestamp_end':now()
    }
    (run_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    log(f"COMPLETED {cfg['run_id']} bpt={test_metrics.get('bpt')} bpb={test_metrics.get('bpb')} status_bpb={test_metrics.get('bpb_status')}")
    # cleanup
    del model, opt, train_loader, val_loader, test_loader
    gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--dataset-root', required=True)
    args=ap.parse_args()
    run_id=f"{args.dataset}__{args.arm}__seed_{args.seed}"
    cfg={
        'run_id':run_id,'arm':args.arm,'dataset_name':args.dataset,'dataset_root':args.dataset_root,'seed':args.seed,
        'max_steps':1000,'eval_every':100,'microbatch':8,'grad_accum':4,
        'lr_peak':3e-4,'lr_min':3e-5,'warmup_steps':49,'weight_decay':0.1,'betas':[0.9,0.95],'eps':1e-8,
        'run_dir':str(Path(args.run_root)/run_id)
    }
    # skip if already completed
    result_path=Path(cfg['run_dir'])/'result.json'
    if result_path.exists():
        try:
            r=json.loads(result_path.read_text(encoding='utf-8'))
            if r.get('status')=='COMPLETED':
                print(f"SKIP completed {run_id}")
                return
        except Exception: pass
    res=train_one(cfg)
    print(json.dumps({'run_id':res['run_id'],'status':res['status'],'bpt':res['test_metrics'].get('bpt'),'bpb':res['test_metrics'].get('bpb'),'bpb_status':res['test_metrics'].get('bpb_status')}))

if __name__=='__main__':
    main()
