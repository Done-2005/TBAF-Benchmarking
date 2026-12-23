# Phase 5B run script (BPE / Flat RTF / Factored RTF / optional N2 NRTF prototype)
# Reproducible, manifest-logged. No RTF package modification.
import argparse, json, math, os, random, time, hashlib, sys, platform
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

def set_seed(seed, allow_nondet_fallback=True):
    random.seed(seed)
    os.environ['PYTHONHASHSEED']=str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    det_ok=True; det_err=None
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as e:
        det_ok=False; det_err=str(e)
        if not allow_nondet_fallback:
            raise
    return {'deterministic_algorithms':det_ok,'deterministic_error':det_err}

class TextDataset(Dataset):
    def __init__(self, ids, seq_len):
        self.data=torch.tensor(ids, dtype=torch.long)
        self.seq_len=seq_len
    def __len__(self):
        return max(0,(len(self.data)-1)//self.seq_len)
    def __getitem__(self, idx):
        i=idx*self.seq_len
        x=self.data[i:i+self.seq_len]
        y=self.data[i+1:i+self.seq_len+1]
        return x,y

class CausalBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1=nn.LayerNorm(d_model)
        self.attn=nn.MultiheadAttention(d_model,n_heads,dropout=dropout,batch_first=True)
        self.ln2=nn.LayerNorm(d_model)
        self.mlp=nn.Sequential(nn.Linear(d_model,d_ff),nn.GELU(),nn.Linear(d_ff,d_model),nn.Dropout(dropout))
    def forward(self,x,mask):
        h=self.ln1(x)
        attn_out,_=self.attn(h,h,h,attn_mask=mask,need_weights=False)
        x=x+attn_out
        x=x+self.mlp(self.ln2(x))
        return x

class GPTSmall(nn.Module):
    def __init__(self,vocab_size,d_model=256,n_layers=6,n_heads=4,d_ff=1024,seq_len=256,dropout=0.1,tie_weights=True):
        super().__init__()
        self.vocab_size=vocab_size; self.d_model=d_model; self.seq_len=seq_len
        self.tok_emb=nn.Embedding(vocab_size,d_model)
        self.pos_emb=nn.Embedding(seq_len,d_model)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,d_ff,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.register_buffer('mask', torch.triu(torch.ones(seq_len,seq_len,dtype=torch.bool), diagonal=1))

class FactoredGPTSmall(nn.Module):
    def __init__(self, type_vocab, role_vocab, value_vocab, d_model=256, n_layers=6, n_heads=4, d_ff=1024, seq_len=256, dropout=0.1, tie_value=True):
        super().__init__()
        self.seq_len=seq_len; self.d_model=d_model
        self.type_emb=nn.Embedding(type_vocab,d_model)
        self.role_emb=nn.Embedding(role_vocab,d_model)
        self.value_emb=nn.Embedding(value_vocab,d_model)
        self.pos_emb=nn.Embedding(seq_len,d_model)
        self.drop=nn.Dropout(dropout)
        self.blocks=nn.ModuleList([CausalBlock(d_model,n_heads,d_ff,dropout) for _ in range(n_layers)])
        self.ln_f=nn.LayerNorm(d_model)
        self.type_head=nn.Linear(d_model,type_vocab,bias=False)
        self.role_head=nn.Linear(d_model,role_vocab,bias=False)
        self.value_head=nn.Linear(d_model,value_vocab,bias=False)
        if tie_value:
            self.value_head.weight = self.value_emb.weight
        self.register_buffer('mask', torch.triu(torch.ones(seq_len,seq_len,dtype=torch.bool), diagonal=1))

# init

def _init_linear(m, std):
    nn.init.normal_(m.weight, mean=0.0, std=std)
    if m.bias is not None: nn.init.zeros_(m.bias)

def init_model(model, n_layers):
    # initialize embeddings
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.LayerNorm):
            nn.init.ones_(mod.weight); nn.init.zeros_(mod.bias)
    # linears
    resid_std = 0.02 / math.sqrt(2*n_layers)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if name.endswith('mlp.2') or name.endswith('out_proj') or name.endswith('attn.out_proj'):
                _init_linear(mod, resid_std)
            else:
                _init_linear(mod, 0.02)
    # re-tie after init by sharing (and ensure embedding retains init)
    if hasattr(model,'lm_head') and hasattr(model,'tok_emb'):
        model.lm_head.weight = model.tok_emb.weight
    if hasattr(model,'value_head') and hasattr(model,'value_emb'):
        model.value_head.weight = model.value_emb.weight

def tie_assertions(model, arm):
    out={}
    if arm in ('A0','A1'):
        out['lm_head_tied']= model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    elif arm in ('A2','A3','N2'):
        out['value_head_tied']= model.value_head.weight.data_ptr() == model.value_emb.weight.data_ptr()
        out['type_head_tied']= model.type_head.weight.data_ptr() == model.type_emb.weight.data_ptr()
        out['role_head_tied']= model.role_head.weight.data_ptr() == model.role_emb.weight.data_ptr()
    return out

# simple BPE (byte-level) minimal for self-contained run
# ... for brevity, script will be completed by write tool in next step
