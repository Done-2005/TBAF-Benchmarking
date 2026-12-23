import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
p=base/"scripts"/"run_phase5b.py"
s=p.read_text(encoding='utf-8')
old="""        if arm=='A0' and (tok_cache/'bpe_tok.json').exists():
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
        cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'bpe_fit_cap':bpe_fit_cap},indent=2),encoding='utf-8')"""
new="""        if arm=='N2' and (tok_cache/'nrtf_snapshot.json').exists():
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
        cache_meta.write_text(json.dumps({'arm':arm,'dataset':dataset,'fit_docs':len(fit_docs_for_tok),'vocab_size':getattr(arm_obj,'vocab_size',None),'vocab_sizes':getattr(arm_obj,'vocab_sizes',None),'note':'byte-level UTF-8 baseline (A0)' if arm=='A0' else None},indent=2),encoding='utf-8')"""
if old not in s:
    print('NOT FOUND')
else:
    p.write_text(s.replace(old,new),encoding='utf-8'); print('ok')
