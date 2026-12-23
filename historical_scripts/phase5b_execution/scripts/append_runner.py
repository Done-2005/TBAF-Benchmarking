import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="    return {'d_model':256,'n_layers':4,'n_heads':4,'ffn':1024,'ctx':256}\n\ndef make_arm(arm):\n    if arm=='A0': return BPEArm()\n    if arm=='A1': return FlatRTFArm()\n    if arm in ('A2','A3'): return FactoredRTFArm()\n    if arm=='N2': return NRTFArm()\n    raise ValueError(arm)\n'''"
# The file was written with raw triple-quoted string literal in python source; easier to append directly.
append = r"""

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
    total_tokens=0; total_bytes=0
    for d in docs:
        b=len(d.encode('utf-8')); total_bytes+=b
        if hasattr(arm_obj,'encode'):
            enc=arm_obj.encode(d)
            total_tokens += len(enc)
    return {'total_tokens':total_tokens,'total_utf8_bytes':total_bytes,'tokens_per_byte':(total_tokens/total_bytes if total_bytes else None)}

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
    arm_obj.fit(train_docs)
    cfg=get_cfg(arm,dataset)
    ctx=cfg['ctx']
    # build train seqs
    if arm in ('A2','A3'):
        train_seqs=[]
        for d in train_docs:
            fac=arm_obj.encode(d); train_seqs.extend(chunk_ids(fac,ctx))
        train_dl=DataLoader(FDS(train_seqs), batch_size=bs, shuffle=True, collate_fn=pad_f)
        model=FactoredGPTSmall(arm_obj.vocab_sizes['type'],arm_obj.vocab_sizes['role'],arm_obj.vocab_sizes['value'],
                               d_model=cfg['d_model'],n_layers=cfg['n_layers'],n_heads=cfg['n_heads'],ffn=cfg['ffn'],ctx=ctx).to(device)
        vocab_info=arm_obj.vocab_sizes
    else:
        train_seqs=[]
        for d in train_docs:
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
    train_eval=eval_split(model,arm,arm_obj,train_docs[:2000],ctx,device,bs)
    val_eval=eval_split(model,arm,arm_obj,val_docs,ctx,device,bs)
    test_eval=eval_split(model,arm,arm_obj,test_docs,ctx,device,bs)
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
"""
# replace the broken tail
marker="def get_cfg(arm, dataset_name, vocab_size=None, vocab_sizes=None):"
assert marker in s
# keep everything up to make_arm end, then append
# find make_arm
idx=s.find("def make_arm(arm):")
assert idx!=-1
# keep up to end of make_arm function
end=s.find("raise ValueError(arm)", idx)
end=s.find("\n", end)+1
new=s[:end] + append
p.write_text(new, encoding='utf-8')
print('ok', len(new))
