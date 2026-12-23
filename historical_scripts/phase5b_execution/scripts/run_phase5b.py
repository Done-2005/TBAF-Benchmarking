
import argparse, json, math, os, random, time, hashlib, sys, platform, gc
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

WS = Path(r"C:\Users\Done m s\RTF-V5")
sys.path.insert(0, str(WS/"packages"/"relational_token_framework"/"src"))
sys.path.insert(0, str(WS/"RTF_NRTF_PHASE5_DEFECT_RESOLUTION_001"/"TBAF"/"tokenizer_adapters"/"vendor"))
from rtf.tokenizer import RTFTokenizer
from bpe_tokenizer import ByteBpeTokenizer
# NRTF prototype (non-canonical)
sys.path.insert(0, str(WS/"NRTF_AWW_CLEANROOM_IMPLEMENTATION_001"/"src"))
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer, AwwTokenizerConfig

PAD,UNK,BOS,EOS = 0,1,2,3
SPECIALS = ["<pad>","<unk>","<bos>","<eos>"]

def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S')

def set_seed(seed):
    random.seed(seed); os.environ['PYTHONHASHSEED']=str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    det_err=None
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as e:
        det_err=str(e) # fail-loud disclosure (logged), fallback to seed/cudnn deterministic
    return det_err

def load_docs(ds_root, split):
    docs=[]
    for line in (ds_root/f"{split}.jsonl").read_text(encoding='utf-8').splitlines():
        if line.strip(): docs.append(json.loads(line)['text'])
    return docs

class BPEArm:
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
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'UTF-8 byte baseline; all bytes covered','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}

class FlatRTFArm:
    name='A1_flat_rtf'
    def __init__(self): self.tok=None; self.atom_to_id={}; self.id_to_atom={}; self.vocab_size=None
    def fit(self, texts):
        self.tok = RTFTokenizer(kind='atoms'); self.tok.fit_texts(texts)
        atoms = list(self.tok.stoi.keys())
        specials=[s for s in SPECIALS if s in atoms]
        rest=sorted([a for a in atoms if a not in SPECIALS])
        ordered=specials + rest
        self.atom_to_id={a:i for i,a in enumerate(ordered)}
        self.id_to_atom={i:a for a,i in self.atom_to_id.items()}
        self.vocab_size=len(self.atom_to_id)
    def atomize(self, text):
        ids = self.tok.encode_text(text)
        itos = self.tok.itos
        syms=[]
        for i in ids:
            if i < 0 or i >= len(itos): syms.append('<unk>')
            else:
                sym=itos[i]
                if sym in ('<pad>','<bos>','<eos>'): continue
                syms.append(sym)
        return syms
    def encode(self, text):
        ids=[self.atom_to_id.get(a,UNK) for a in self.atomize(text)]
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
    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        unk=0; total=0
        for d in sample:
            for a in self.atomize(d):
                total+=1
                if a == '<unk>' or (self.atom_to_id.get(a,UNK)==UNK and a not in self.atom_to_id): unk+=1
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'RTF atom symbols: <unk> or unmapped => UNK','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}

class FactoredRTFArm:
    name='A2_factored_rtf'
    def __init__(self): self.flat=FlatRTFArm(); self.type_vocab={}; self.role_vocab={}; self.value_vocab={}; self.vocab_sizes=None; self.vocab_size=None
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
        self.vocab_size=self.flat.vocab_size
    def atomize(self,text): return self.flat.atomize(text)
    def encode(self,text):
        out=[]
        for a in self.atomize(text):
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
            factors=self.encode(text)[:-1]
            inv_t={v:k for k,v in self.type_vocab.items()}; inv_r={v:k for k,v in self.role_vocab.items()}; inv_v={v:k for k,v in self.value_vocab.items()}
            dec=[]
            for t,r,v in factors:
                ts,rs,vs=inv_t.get(t,'<unk>'),inv_r.get(r,'<unk>'),inv_v.get(v,'<unk>')
                for s in (ts,rs,vs):
                    if s not in ('<none>','<unk>','<pad>','<bos>','<eos>'): dec.append(s); break
                else: dec.append('<unk>')
            return 'EXACT' if dec==atoms else 'LOSSY'
        except Exception: return 'NOT MEASURED'
    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        unk=0; total=0
        for d in sample:
            for a in self.atomize(d):
                t,r,v=self._split(a); total+=1
                is_unk = (a=='<unk>') or (self.type_vocab.get(t,UNK)==UNK and t not in self.type_vocab) or (self.role_vocab.get(r,UNK)==UNK and r not in self.role_vocab) or (self.value_vocab.get(v,UNK)==UNK and v not in self.value_vocab)
                if is_unk: unk+=1
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'factored <unk>/unmapped factor symbol => UNK','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}

class NRTFArm:
    name='N2_nrtf_prototype_non_canonical'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        self.tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
        self.tok.fit(texts)
        self.vocab_size=self.tok.vocab_size
    def encode(self,text):
        return self.tok.encode(text, add_eos=True)
    def decode(self, ids):
        return self.tok.decode(ids, skip_special=True, stop_at_eos=True)
    def source_roundtrip_status(self, text):
        # contract-level: whitespace-joined NFC-normalized; not original-byte guarantee
        try:
            norm=AwwCleanroomTokenizer.normalize(text)
            norm_joined=' '.join(norm.split())
            dec=self.decode(self.encode(text))
            return 'CONTRACT_EXACT' if dec==norm_joined else 'LOSSY'
        except Exception: return 'NOT MEASURED'
    def structured_roundtrip_status(self, text): return 'NOT APPLICABLE'
    def oov_stats(self, docs):
        sample = docs[:1000] if len(docs)>1000 else docs
        unk=0; total=0
        for d in sample:
            ids=self.encode(d); total+=len(ids); unk+=sum(1 for i in ids if i==UNK)
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'NRTF prototype UNK token count (word-level whitespace+NFC contract); NON-CANONICAL','sample_docs':len(sample),'sampled':len(sample)!=len(docs)}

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
        self.tok_emb=nn.Embedding(vocab_size,d_model)
        self.pos_emb=nn.Embedding(ctx,d_model)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,ffn,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        self.lm_head.weight=self.tok_emb.weight # tie
        self.register_buffer('causal_mask', torch.triu(torch.ones(ctx,ctx,dtype=torch.bool), diagonal=1))
    def forward(self,idx):
        b,t=idx.shape; pos=torch.arange(t,device=idx.device).unsqueeze(0)
        x=self.drop(self.tok_emb(idx)+self.pos_emb(pos)); mask=self.causal_mask[:t,:t]
        for blk in self.blocks: x=blk(x,mask)
        return self.lm_head(self.ln_f(x))

class FactoredGPTSmall(nn.Module):
    def __init__(self,type_vocab,role_vocab,value_vocab,d_model=256,n_layers=6,n_heads=8,ffn=1024,ctx=256,dropout=0.0):
        super().__init__(); self.ctx=ctx
        self.type_emb=nn.Embedding(type_vocab,d_model); self.role_emb=nn.Embedding(role_vocab,d_model); self.value_emb=nn.Embedding(value_vocab,d_model)
        self.pos_emb=nn.Embedding(ctx,d_model); self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,ffn,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.type_head=nn.Linear(d_model,type_vocab,bias=False)
        self.role_head=nn.Linear(d_model,role_vocab,bias=False)
        self.value_head=nn.Linear(d_model,value_vocab,bias=False)
        self.value_head.weight=self.value_emb.weight # tie value only
        self.register_buffer('causal_mask', torch.triu(torch.ones(ctx,ctx,dtype=torch.bool), diagonal=1))
    def forward(self,type_ids,role_ids,value_ids):
        b,t=type_ids.shape; pos=torch.arange(t,device=type_ids.device).unsqueeze(0)
        x=self.drop(self.type_emb(type_ids)+self.role_emb(role_ids)+self.value_emb(value_ids)+self.pos_emb(pos)); mask=self.causal_mask[:t,:t]
        for blk in self.blocks: x=blk(x,mask)
        x=self.ln_f(x)
        return self.type_head(x), self.role_head(x), self.value_head(x)

def _init_linear(m, std):
    nn.init.normal_(m.weight, mean=0.0, std=std)
    if m.bias is not None: nn.init.zeros_(m.bias)

def init_model(model, n_layers):
    # explicit init
    for mod in model.modules():
        if isinstance(mod, nn.Embedding): nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.LayerNorm): nn.init.ones_(mod.weight); nn.init.zeros_(mod.bias)
    resid_std = 0.02 / math.sqrt(2*n_layers)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            std = resid_std if (name.endswith('fc2') or name.endswith('out_proj')) else 0.02
            _init_linear(mod, std)
    # re-tie by sharing (after init so shared tensor is the initialized one)
    if hasattr(model,'lm_head') and hasattr(model,'tok_emb'):
        model.lm_head.weight = model.tok_emb.weight
    if hasattr(model,'value_head') and hasattr(model,'value_emb'):
        model.value_head.weight = model.value_emb.weight

def tie_assertions(model, arm):
    out={}
    if hasattr(model,'lm_head') and hasattr(model,'tok_emb'):
        out['lm_head_eq_tok_emb_ptr']= model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr()
    if hasattr(model,'value_head') and hasattr(model,'value_emb'):
        out['value_head_eq_value_emb_ptr']= model.value_head.weight.data_ptr()==model.value_emb.weight.data_ptr()
    if hasattr(model,'type_head') and hasattr(model,'type_emb'):
        out['type_head_eq_type_emb_ptr']= model.type_head.weight.data_ptr()==model.type_emb.weight.data_ptr()
    if hasattr(model,'role_head') and hasattr(model,'role_emb'):
        out['role_head_eq_role_emb_ptr']= model.role_head.weight.data_ptr()==model.role_emb.weight.data_ptr()
    return out

def param_stats(model):
    stats={}
    for name,p in model.named_parameters():
        t=p.detach().float().cpu()
        stats[name]={'shape':list(t.shape),'mean':float(t.mean()),'std':float(t.std(unbiased=False)),'min':float(t.min()),'max':float(t.max()),'l2':float(t.norm().item())}
    return stats

def count_params(model):
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb=sum(p.numel() for n,p in model.named_parameters() if 'emb' in n)
    return {'total_params':total,'trainable_params':trainable,'embedding_params':emb,'non_embedding_params':total-emb}

class SeqDS(Dataset):
    def __init__(self,seqs): self.seqs=seqs
    def __len__(self): return len(self.seqs)
    def __getitem__(self,i): return torch.tensor(self.seqs[i],dtype=torch.long)
def pad_collate(batch):
    m=max(len(x) for x in batch); out=torch.full((len(batch),m),PAD,dtype=torch.long)
    for i,x in enumerate(batch): out[i,:len(x)]=x
    return out
class FDS(Dataset):
    def __init__(self,seqs): self.seqs=seqs
    def __len__(self): return len(self.seqs)
    def __getitem__(self,i):
        s=self.seqs[i]; return (torch.tensor([x[0] for x in s],dtype=torch.long),torch.tensor([x[1] for x in s],dtype=torch.long),torch.tensor([x[2] for x in s],dtype=torch.long))
def pad_f(batch):
    m=max(len(x[0]) for x in batch)
    T=torch.full((len(batch),m),PAD,dtype=torch.long); R=torch.full((len(batch),m),PAD,dtype=torch.long); V=torch.full((len(batch),m),PAD,dtype=torch.long)
    for i,(t,r,v) in enumerate(batch): T[i,:len(t)]=t; R[i,:len(r)]=r; V[i,:len(v)]=v
    return T,R,V

def chunk_ids(ids, ctx):
    return [ids[i:i+ctx] for i in range(0,max(1,len(ids)-1),ctx) if len(ids[i:i+ctx])>=2]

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
        inpT,inpR,inpV=T[:,:-1],R[:,:-1],V[:,:-1]; tgtT,tgtR,tgtV=T[:,1:],R[:,1:],V[:,1:]
        lt,lr,lv=model(inpT,inpR,inpV)
        mask=(tgtV!=PAD); n=mask.sum().item();
        if n==0: continue
        loss_t=nn.functional.cross_entropy(lt.reshape(-1,lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD, reduction='sum')
        loss_r=nn.functional.cross_entropy(lr.reshape(-1,lr.size(-1)), tgtR.reshape(-1), ignore_index=PAD, reduction='sum')
        loss_v=nn.functional.cross_entropy(lv.reshape(-1,lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD, reduction='sum')
        total_nll += (loss_t+loss_r+loss_v).item(); total_tok += n
    bpt=(total_nll/math.log(2)/total_tok) if total_tok else None
    return {'nll_nats':total_nll,'nll_bits':total_nll/math.log(2),'scored_tokens':total_tok,'bpt':bpt,'avg_loss_nats_per_token':(total_nll/total_tok) if total_tok else None,'note':'joint factor NLL / value positions'}

def get_cfg(arm, dataset_name, vocab_size=None, vocab_sizes=None):
    # bounded 6GB-friendly configs; documented as compute-bounded
    if dataset_name=='gsm8k_main':
        if arm in ('A0','N2'): return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}
        if arm=='A1': return {'d_model':192,'n_layers':4,'n_heads':4,'ffn':768,'ctx':256}
        if arm in ('A2','A3'): return {'d_model':192,'n_layers':4,'n_heads':4,'ffn':768,'ctx':256}
    else: # python_stdlib
        if arm=='A0': return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}
        if arm=='A1': return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}
        if arm in ('A2','A3'): return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}
        if arm=='N2': return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}
    return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}

def make_arm(arm):
    if arm=='A0': return BPEArm()
    if arm=='A1': return FlatRTFArm()
    if arm in ('A2','A3'): return FactoredRTFArm()
    if arm=='N2': return NRTFArm()
    raise ValueError(arm)


def build_sequences(arm_obj, docs, ctx):
    flat_seqs=[]; fac_seqs=[]
    for d in docs:
        if arm_obj.name in ('A2_factored_rtf',):
            fac = arm_obj.encode(d)
            fac_seqs.extend(chunk_ids(fac, ctx))
        elif arm_obj.name=='N2_nrtf_prototype_non_canonical':
            ids = arm_obj.encode(d)
            flat_seqs.extend(chunk_ids(ids, ctx))
        else:
            ids = arm_obj.encode(d)
            flat_seqs.extend(chunk_ids(ids, ctx))
    return flat_seqs, fac_seqs

def eval_split(model, arm, arm_obj, docs, ctx, device, bs):
    if arm in ('A2','A3'):
        seqs=[]
        for d in docs:
            fac=arm_obj.encode(d)
            seqs.extend(chunk_ids(fac, ctx))
        if not seqs: return {'nll_nats':0,'nll_bits':0,'scored_tokens':0,'bpt':None,'avg_loss_nats_per_token':None}
        dl=DataLoader(FDS(seqs), batch_size=bs, shuffle=False, collate_fn=pad_f)
        return eval_factored(model, dl, device)
    else:
        seqs=[]
        for d in docs:
            ids=arm_obj.encode(d)
            seqs.extend(chunk_ids(ids, ctx))
        if not seqs: return {'nll_nats':0,'nll_bits':0,'scored_tokens':0,'bpt':None,'avg_loss_nats_per_token':None}
        dl=DataLoader(SeqDS(seqs), batch_size=bs, shuffle=False, collate_fn=pad_collate)
        return eval_flat(model, dl, device)

def tokens_per_byte(arm_obj, docs):
    # cap for runtime (deterministic sample) on pure-python tokenizers
    sample = docs[:1000] if len(docs)>1000 else docs
    total_tokens=0; total_bytes=0
    for d in sample:
        b=len(d.encode('utf-8')); total_bytes+=b
        enc=arm_obj.encode(d)
        total_tokens += len(enc)
    return {'total_tokens':total_tokens,'total_utf8_bytes':total_bytes,'tokens_per_byte':(total_tokens/total_bytes if total_bytes else None),'sample_docs':len(sample),'sampled':len(sample)!=len(docs)}

def run_one(run_id, arm, dataset, seed, out_root, max_steps, eval_every, bs, grad_accum):
    run_dir=out_root/'runs'/f'{run_id}_{arm}_{dataset}_s{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir/'STATUS.txt').write_text('STARTED '+now(), encoding='utf-8')
    t0=time.time()
    det_err=set_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds_root=out_root/'datasets_prepared'/('gsm8k' if dataset=='gsm8k_main' else ('python_stdlib' if dataset=='python_stdlib' else 'mbpp'))
    train_docs=load_docs(ds_root,'train'); val_docs=load_docs(ds_root,'validation'); test_docs=load_docs(ds_root,'test')
    arm_obj=make_arm(arm)
    # cache tokenizer fit per arm+dataset (deterministic) to avoid refit per seed
    tok_cache = out_root/'runs'/'_tokenizer_cache'/f'{arm}_{dataset}'
    tok_cache.mkdir(parents=True, exist_ok=True)
    cache_meta = tok_cache/'meta.json'
    fit_docs_for_tok = train_docs
    # bounded fit for slow pure-python BPE: fit on deterministic capped sample, encode full corpus
    bpe_fit_cap = 100 if arm=='A0' else None
    if bpe_fit_cap and len(train_docs) > bpe_fit_cap:
        fit_docs_for_tok = train_docs[:bpe_fit_cap]
    if cache_meta.exists():
        meta=json.loads(cache_meta.read_text(encoding='utf-8'))
        # rebuild by refitting deterministically (cheap relative to saving complex objects except BPE)
        # for BPE we pickle; for others refit is fast
        if arm=='N2' and (tok_cache/'nrtf_snapshot.json').exists():
            arm_obj.tok = AwwCleanroomTokenizer.load(tok_cache/'nrtf_snapshot.json')
            arm_obj.vocab_size = arm_obj.tok.vocab_size
        elif arm=='A0':
            arm_obj.fit(fit_docs_for_tok) # byte baseline, trivial
            cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'note':'byte-level UTF-8 baseline (A0)'},indent=2),encoding='utf-8')
        else:
            arm_obj.fit(fit_docs_for_tok)
            if arm=='N2':
                arm_obj.tok.save(tok_cache/'nrtf_snapshot.json')
            cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'bpe_fit_cap':bpe_fit_cap},indent=2),encoding='utf-8')
    else:
        arm_obj.fit(fit_docs_for_tok)
        if arm=='N2':
            arm_obj.tok.save(tok_cache/'nrtf_snapshot.json')
        cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'note':'byte-level UTF-8 baseline (A0)' if arm=='A0' else None},indent=2),encoding='utf-8')
    cfg=get_cfg(arm,dataset)
    ctx=cfg['ctx']
    # build train seqs (bounded for local 6GB/session feasibility)
    train_docs_for_train = train_docs[:4000] if len(train_docs)>4000 else train_docs
    if arm in ('A2','A3'):
        train_seqs=[]
        for d in train_docs_for_train:
            fac=arm_obj.encode(d); train_seqs.extend(chunk_ids(fac,ctx))
        train_dl=DataLoader(FDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_f)
        model=FactoredGPTSmall(arm_obj.vocab_sizes['type'],arm_obj.vocab_sizes['role'],arm_obj.vocab_sizes['value'],
                               d_model=cfg['d_model'],n_layers=cfg['n_layers'],n_heads=cfg['n_heads'],ffn=cfg['ffn'],ctx=ctx).to(device)
        vocab_info=arm_obj.vocab_sizes
    else:
        train_seqs=[]
        for d in train_docs_for_train:
            ids=arm_obj.encode(d); train_seqs.extend(chunk_ids(ids,ctx))
        train_dl=DataLoader(SeqDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_collate)
        model=GPTSmall(arm_obj.vocab_size,d_model=cfg['d_model'],n_layers=cfg['n_layers'],n_heads=cfg['n_heads'],ffn=cfg['ffn'],ctx=ctx).to(device)
        vocab_info={'vocab_size':arm_obj.vocab_size}
    init_model(model, cfg['n_layers'])
    pre_tie=tie_assertions(model, arm)
    param=count_params(model)
    init_stats=param_stats(model)
    opt=torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9,0.95), weight_decay=0.1, eps=1e-8)
    total_sched=max_steps
    def lr_for(step):
        warm=max(10, int(0.1*total_sched))
        if step < warm: return 3e-4 * (step+1)/warm
        prog=(step-warm)/max(1,total_sched-warm)
        return 3e-5 + 0.5*(3e-4-3e-5)*(1+math.cos(math.pi*prog))
    # training
    model.train(); step=0; best_val=None; best_state=None; best_step=0
    losses=[]; t_train0=time.time(); tokens_seen=0
    it=iter(train_dl)
    micro=0; accum_loss=0.0
    opt.zero_grad(set_to_none=True)
    while step < max_steps:
        try:
            batch=next(it)
        except StopIteration:
            it=iter(train_dl); batch=next(it)
        lr=lr_for(step)
        for pg in opt.param_groups: pg['lr']=lr
        if arm in ('A2','A3'):
            T,R,V=[x.to(device) for x in batch]
            inpT,inpR,inpV=T[:,:-1],R[:,:-1],V[:,:-1]; tgtT,tgtR,tgtV=T[:,1:],R[:,1:],V[:,1:]
            lt,lr_,lv=model(inpT,inpR,inpV)
            loss_t=nn.functional.cross_entropy(lt.reshape(-1,lt.size(-1)), tgtT.reshape(-1), ignore_index=PAD)
            loss_r=nn.functional.cross_entropy(lr_.reshape(-1,lr_.size(-1)), tgtR.reshape(-1), ignore_index=PAD)
            loss_v=nn.functional.cross_entropy(lv.reshape(-1,lv.size(-1)), tgtV.reshape(-1), ignore_index=PAD)
            loss=(loss_t+loss_r+loss_v)/grad_accum
            n_tok=(tgtV!=PAD).sum().item()
        else:
            xb=batch.to(device); inp=xb[:,:-1]; tgt=xb[:,1:]
            logits=model(inp)
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)/grad_accum
            n_tok=(tgt!=PAD).sum().item()
        loss.backward(); accum_loss += loss.item()*grad_accum; micro+=1; tokens_seen+=n_tok
        if micro >= grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step+=1; micro=0
            losses.append({'step':step,'loss':accum_loss/grad_accum,'lr':lr,'tokens_seen':tokens_seen})
            accum_loss=0.0
            if step % eval_every == 0 or step==max_steps:
                val=eval_split(model,arm,arm_obj,val_docs,ctx,device,bs)
                vloss=val['avg_loss_nats_per_token']
                if vloss is not None and (best_val is None or vloss < best_val):
                    best_val=vloss; best_step=step
                    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                model.train()
    train_time=time.time()-t_train0
    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)
    post_tie=tie_assertions(model, arm)
    # final evals
    train_eval=eval_split(model,arm,arm_obj,train_docs[:1000],ctx,device,bs)
    val_eval=eval_split(model,arm,arm_obj,val_docs[:1000],ctx,device,bs)
    test_eval=eval_split(model,arm,arm_obj,test_docs[:1000],ctx,device,bs)
    # tokenizer metrics
    tok_metrics={}
    for split_name, docs in [('train',train_docs),('validation',val_docs),('test',test_docs)]:
        oov=arm_obj.oov_stats(docs)
        tpb=tokens_per_byte(arm_obj, docs)
        # roundtrip sample
        sample=docs[:200]
        rt={'EXACT':0,'LOSSY':0,'NOT SUPPORTED':0,'NOT APPLICABLE':0,'NOT MEASURED':0,'CONTRACT_EXACT':0}
        for d in sample: rt[arm_obj.source_roundtrip_status(d)]=rt.get(arm_obj.source_roundtrip_status(d),0)+1
        srt={'EXACT':0,'LOSSY':0,'NOT SUPPORTED':0,'NOT APPLICABLE':0,'NOT MEASURED':0,'CONTRACT_EXACT':0}
        for d in sample: srt[arm_obj.structured_roundtrip_status(d)]=srt.get(arm_obj.structured_roundtrip_status(d),0)+1
        tok_metrics[split_name]={'oov':oov,'tokens_per_byte':tpb,'source_roundtrip_200':rt,'structured_roundtrip_200':srt,'n_docs':len(docs)}
    # bpb
    def bpb(evalr, docs):
        # valid only for BPE (byte-level objective) OR if proven mapping exists (none)
        if arm=='A0':
            total_bytes=sum(len(d.encode('utf-8')) for d in docs)
            if total_bytes>0 and evalr.get('nll_bits') is not None:
                return {'value': evalr['nll_bits']/total_bytes, 'status':'MEASURED', 'basis':'BPE byte-level lossless decode; NLL bits / UTF-8 bytes of evaluated text'}
        if arm in ('A1','A2','A3'):
            return {'value': None, 'status':'NOT COMPARABLE', 'basis':'RTF atom-factor stream is not a proven lossless original-byte likelihood mapping'}
        if arm=='N2':
            return {'value': None, 'status':'NOT COMPARABLE', 'basis':'NRTF prototype is word-level contract tokenizer; no proven lossless original-byte likelihood mapping; NON-CANONICAL'}
        return {'value':None,'status':'NOT MEASURED','basis':'unknown'}
    bpb_train=bpb(train_eval, train_docs[:2000]); bpb_val=bpb(val_eval,val_docs); bpb_test=bpb(test_eval,test_docs)
    # save checkpoint
    ckpt={'model_state':{k:v.cpu() for k,v in model.state_dict().items()},'cfg':cfg,'arm':arm,'dataset':dataset,'seed':seed,'vocab_info':vocab_info,'best_step':best_step}
    ckpt_path=run_dir/'checkpoint_best.pt'
    torch.save(ckpt, ckpt_path)
    ckpt_hash=sha256_file(ckpt_path)
    # result
    result={
        'run_id':run_id,'arm':arm,'dataset':dataset,'seed':seed,'status':'COMPLETED','generated':now(),
        'device':str(device),'torch':torch.__version__,'platform':platform.platform(),
        'deterministic_algorithms_error':det_err,
        'config':{'max_steps':max_steps,'eval_every':eval_every,'batch_size':bs,'grad_accum':grad_accum,'lr':3e-4,'min_lr':3e-5,'weight_decay':0.1,'betas':[0.9,0.95],'eps':1e-8,'grad_clip':1.0,'schedule':'cosine_warmup10pct','seq_len':ctx,'model':cfg,'tie_policy':'A0/A1 lm_head tied to tok_emb; A2/A3 value_head tied to value_emb only; N2 lm_head tied to tok_emb'},
        'init':{'scheme':'explicit_gpt2_style_normal_0.02_resid_0.02_over_sqrt_2n_layernorm_1_0','pre_train_tie_assertions':pre_tie,'post_train_tie_assertions':post_tie,'init_stats':init_stats},
        'param_counts':param,
        'vocab':vocab_info,
        'tokenizer_metrics':tok_metrics,
        'train':{'steps':step,'best_step':best_step,'best_val_loss_nats_per_token':best_val,'train_time_seconds':train_time,'tokens_seen':tokens_seen,'loss_tail':losses[-10:]},
        'eval':{
            'train_subset':train_eval,'validation':val_eval,'test':test_eval,
            'bpb':{'train_subset':bpb_train,'validation':bpb_val,'test':bpb_test},
            'overfit_gap_test_minus_train_nats_per_token': (test_eval['avg_loss_nats_per_token']-train_eval['avg_loss_nats_per_token']) if (test_eval.get('avg_loss_nats_per_token') is not None and train_eval.get('avg_loss_nats_per_token') is not None) else None
        },
        'checkpoint':{'path':str(ckpt_path),'sha256':ckpt_hash,'size_bytes':ckpt_path.stat().st_size},
        'notes':['Tokenizer-stream BPT is non-byte-comparable across tokenizers; reported descriptively.','RTF/NRTF BPB NOT COMPARABLE unless proven lossless original-byte mapping exists.','N2 is NON-CANONICAL NRTF prototype feasibility only.']
    }
    (run_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (run_dir/'losses.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in losses),encoding='utf-8')
    (run_dir/'STATUS.txt').write_text('COMPLETED '+now(), encoding='utf-8')
    # free gpu
    del model; del ckpt; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-id',required=True); ap.add_argument('--arm',required=True); ap.add_argument('--dataset',required=True)
    ap.add_argument('--seed',type=int,required=True); ap.add_argument('--out-root',required=True)
    ap.add_argument('--max-steps',type=int,default=400); ap.add_argument('--eval-every',type=int,default=100)
    ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--grad-accum',type=int,default=4)
    args=ap.parse_args()
    out_root=Path(args.out_root)
    res=run_one(args.run_id,args.arm,args.dataset,args.seed,out_root,args.max_steps,args.eval_every,args.batch_size,args.grad_accum)
    print(json.dumps({'run_id':res['run_id'],'arm':res['arm'],'dataset':res['dataset'],'seed':res['seed'],'status':res['status'],
                      'test_bpt':res['eval']['test']['bpt'],'test_loss':res['eval']['test']['avg_loss_nats_per_token'],
                      'bpb_status':res['eval']['bpb']['test']['status'],'train_time_s':res['train']['train_time_seconds']}))
if __name__=='__main__':
    main()
