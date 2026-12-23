import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
# create a minimal runner script
script = r'''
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
    name='A0_bpe_baseline'
    def __init__(self): self.tok=None; self.vocab_size=None
    def fit(self, texts):
        self.tok = ByteBpeTokenizer(target_vocab_size=2048); self.tok.fit(texts)
        self.vocab_size = len(self.tok.vocab)
    def encode(self, text): return self.tok.encode(text)
    def decode(self, ids): return self.tok.decode(ids)
    def source_roundtrip_status(self, text):
        try: return ('EXACT' if self.decode(self.encode(text))==text else 'LOSSY')
        except Exception: return 'NOT MEASURED'
    def structured_roundtrip_status(self, text): return 'NOT APPLICABLE'
    def oov_stats(self, docs):
        total=sum(len(self.encode(d)) for d in docs)
        return {'unknown_count':0,'eligible_tokens':total,'oov_rate':0.0,'policy':'byte-level BPE; bytes covered'}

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
        unk=0; total=0
        for d in docs:
            for a in self.atomize(d):
                total+=1
                if a == '<unk>' or (self.atom_to_id.get(a,UNK)==UNK and a not in self.atom_to_id): unk+=1
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'RTF atom symbols: <unk> or unmapped => UNK'}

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
        unk=0; total=0
        for d in docs:
            for a in self.atomize(d):
                t,r,v=self._split(a); total+=1
                is_unk = (a=='<unk>') or (self.type_vocab.get(t,UNK)==UNK and t not in self.type_vocab) or (self.role_vocab.get(r,UNK)==UNK and r not in self.role_vocab) or (self.value_vocab.get(v,UNK)==UNK and v not in self.value_vocab)
                if is_unk: unk+=1
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'factored <unk>/unmapped factor symbol => UNK'}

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
        unk=0; total=0
        for d in docs:
            ids=self.encode(d); total+=len(ids); unk+=sum(1 for i in ids if i==UNK)
        return {'unknown_count':unk,'eligible_tokens':total,'oov_rate':(unk/total if total else None),'policy':'NRTF prototype UNK token count (word-level whitespace+NFC contract); NON-CANONICAL'}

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
'''
(base/"scripts"/"run_phase5b.py").write_text(script, encoding='utf-8')
print('part1')
