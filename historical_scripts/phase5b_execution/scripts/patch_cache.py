import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""    arm_obj=make_arm(arm)
    arm_obj.fit(train_docs)
    cfg=get_cfg(arm,dataset)"""
new="""    arm_obj=make_arm(arm)
    # cache tokenizer fit per arm+dataset (deterministic) to avoid refit per seed
    tok_cache = out_root/'runs'/'_tokenizer_cache'/f'{arm}_{dataset}'
    tok_cache.mkdir(parents=True, exist_ok=True)
    cache_meta = tok_cache/'meta.json'
    fit_docs_for_tok = train_docs
    # bounded fit for slow pure-python BPE: fit on deterministic capped sample, encode full corpus
    bpe_fit_cap = 2000 if arm=='A0' else None
    if bpe_fit_cap and len(train_docs) > bpe_fit_cap:
        fit_docs_for_tok = train_docs[:bpe_fit_cap]
    if cache_meta.exists():
        meta=json.loads(cache_meta.read_text(encoding='utf-8'))
        # rebuild by refitting deterministically (cheap relative to saving complex objects except BPE)
        # for BPE we pickle; for others refit is fast
        if arm=='A0' and (tok_cache/'bpe_tok.json').exists():
            arm_obj.tok = ByteBpeTokenizer.load(str(tok_cache/'bpe_tok.json'))
            arm_obj.vocab_size = len(arm_obj.tok.vocab)
        elif arm=='N2' and (tok_cache/'nrtf_snapshot.json').exists():
            arm_obj.tok = AwwCleanroomTokenizer.load(tok_cache/'nrtf_snapshot.json')
            arm_obj.vocab_size = arm_obj.tok.vocab_size
        else:
            arm_obj.fit(fit_docs_for_tok)
            # save
            if arm=='A0':
                arm_obj.tok.save(str(tok_cache/'bpe_tok.json'))
            elif arm=='N2':
                arm_obj.tok.save(tok_cache/'nrtf_snapshot.json')
            cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'bpe_fit_cap':bpe_fit_cap},indent=2),encoding='utf-8')
    else:
        arm_obj.fit(fit_docs_for_tok)
        if arm=='A0':
            arm_obj.tok.save(str(tok_cache/'bpe_tok.json'))
        elif arm=='N2':
            arm_obj.tok.save(tok_cache/'nrtf_snapshot.json')
        cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'bpe_fit_cap':bpe_fit_cap},indent=2),encoding='utf-8')
    cfg=get_cfg(arm,dataset)"""
assert old in s, "not found"
p.write_text(s.replace(old,new), encoding='utf-8')
print('ok')
