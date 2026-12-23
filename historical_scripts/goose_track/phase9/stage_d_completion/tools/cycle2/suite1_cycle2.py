import argparse, json, os, sys, time, hashlib, traceback, random, unicodedata, subprocess, importlib.metadata as md
from pathlib import Path

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(65536),b''): h.update(c)
    return h.hexdigest()

def sha256_text(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def verify_provenance(expected_dist, expected_wheel_sha, forbidden_parts):
    rec={"cwd":os.getcwd(),"executable":sys.executable,"sys_path_first6":sys.path[:6]}
    import_name = 'nrtf_aww_cleanroom' if 'nrtf' in expected_dist else 'rtf'
    mod=__import__(import_name)
    rec['module_file']=str(Path(getattr(mod,'__file__')).resolve())
    rec['module_version_attr']=getattr(mod,'__version__',None)
    rec['dist_version']=md.version(expected_dist)
    d=md.distribution(expected_dist)
    rec['dist_name']=d.metadata.get('Name')
    rec['dist_version_meta']=d.metadata.get('Version')
    du=d.read_text('direct_url.json')
    rec['direct_url']=json.loads(du) if du else None
    sp=Path(sys.executable).resolve().parent.parent/'Lib'/'site-packages'
    rec['site_packages']=str(sp.resolve())
    rec['in_site_packages']=sp.resolve() in Path(rec['module_file']).resolve().parents
    rec['forbidden_hits']=[p for p in forbidden_parts if p.lower() in rec['module_file'].lower()]
    wh_ok=None; wh_path=None; wh_sha=None
    if rec.get('direct_url',{}).get('url','').startswith('file:///'):
        import urllib.parse
        local=urllib.parse.unquote(rec['direct_url']['url'].replace('file:///','')).replace('/','\\')
        wh_path=local; wh_sha=sha256_file(local) if Path(local).exists() else None
        wh_ok=(wh_sha.lower()==expected_wheel_sha.lower()) if wh_sha else False
    rec['wheel_path']=wh_path; rec['wheel_sha256']=wh_sha; rec['wheel_sha256_ok']=wh_ok
    rec['ok']=rec['in_site_packages'] and not rec['forbidden_hits'] and (wh_ok is True)
    if not rec['ok']:
        raise RuntimeError('PROVENANCE_FAIL '+json.dumps(rec,ensure_ascii=False))
    return rec

class NRTFAdapter:
    name='nrtf_cleanroom'
    def __init__(self):
        import nrtf_aww_cleanroom as m
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        self.m=m; self.T=AwwCleanroomTokenizer; self.C=AwwTokenizerConfig
        self.version=getattr(m,'__version__','unknown')
        self.module_file=str(Path(m.__file__).resolve())
    def fit(self,texts):
        self.tok=self.T(self.C(unknown_policy='unk', normalization='NFC'))
        self.tok.fit(texts); return self
    def encode(self,text, add_eos=True): return list(self.tok.encode(text, add_eos=add_eos))
    def decode(self,ids, **kw):
        skip_special=kw.get('skip_special',True); stop_at_eos=kw.get('stop_at_eos',True)
        return self.tok.decode(ids, skip_special=skip_special, stop_at_eos=stop_at_eos)
    def vocab_size(self): return int(self.tok.vocab_size)
    def special_ids(self): return {'PAD':0,'UNK':1,'EOS':2}
    def save(self,path): self.tok.save(str(path)); return True
    def load(self,path): self.tok=self.T.load(str(path)); return self
    def roundtrip_eq(self, orig, dec):
        norm=' '.join(unicodedata.normalize('NFC',orig).split())
        return (' '.join(dec.split())==norm), norm

class RTFAdapter:
    name='rtf_frozen_canonical'
    def __init__(self):
        import rtf
        from rtf import CanonicalTokenizer
        self.rtf=rtf; self.CT=CanonicalTokenizer
        self.version=getattr(rtf,'__version__','unknown')
        self.module_file=str(Path(rtf.__file__).resolve())
    def fit(self,texts):
        self.tok=self.CT(); self.tok.fit_texts(texts); return self
    def encode(self,text, add_eos=True):
        ids=list(self.tok.encode_text(text))
        if not add_eos and ids and len(ids)>0:
            # CanonicalTokenizer appends EOS; remove final EOS if present
            try:
                v=self.tok.vocab(); eos=v.get('<eos>')
                if eos is not None and ids[-1]==eos: ids=ids[:-1]
            except Exception: pass
        return ids
    def decode(self,ids, **kw):
        dec=self.tok.decode(ids)
        if isinstance(dec,list): return ' '.join(str(x) for x in dec)
        return str(dec)
    def vocab_size(self): return int(self.tok.vocab_size)
    def special_ids(self):
        try:
            v=self.tok.vocab(); return {k:int(v[k]) for k in ['<pad>','<unk>','<sep>','<eos>'] if k in v}
        except Exception as e: return {'error':str(e)}
    def save(self,path):
        if hasattr(self.tok,'save'): self.tok.save(str(path)); return True
        if hasattr(self.tok,'to_dict'): Path(path).write_text(json.dumps(self.tok.to_dict(),ensure_ascii=False),encoding='utf-8'); return True
        return False
    def load(self,path):
        if hasattr(self.CT,'load'): self.tok=self.CT.load(str(path)); return self
        if hasattr(self.CT,'from_dict'): self.tok=self.CT.from_dict(json.loads(Path(path).read_text(encoding='utf-8'))); return self
        raise AttributeError('no load')
    def roundtrip_eq(self, orig, dec):
        # RTF canonical decode is token-string representation; raw-text equality is not contractually expected.
        return (dec==orig), orig

def get_adapter(name):
    return NRTFAdapter() if name=='nrtf_cleanroom' else RTFAdapter()

def run_case(results, group, cid, desc, fn, meta):
    rec={"test_id":cid,"group":group,"description":desc,"tokenizer":meta['adapter'],"package":meta['package'],
         "package_version":meta['version'],"wheel_sha256":meta['wheel_sha256'],"module_path":meta['module_file'],
         "input_category":group,"expected":"per case assertion","actual":None,"status":"FAIL","failure_details":None}
    t0=time.perf_counter()
    try:
        out=fn()
        rec['status']=out.get('status','PASS')
        rec['actual']=out.get('actual',out)
        rec['expected']=out.get('expected',rec['expected'])
        if rec['status']=='FAIL': rec['failure_details']=out.get('failure_details',out)
    except Exception as e:
        rec['status']='FAIL'; rec['actual']={'exception':type(e).__name__,'message':str(e)}
        rec['failure_details']={'exception':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(limit=6)}
    rec['seconds']=round(time.perf_counter()-t0,6)
    results.append(rec); return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter',required=True)
    ap.add_argument('--corpus',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--workdir',required=True)
    ap.add_argument('--expected-dist',required=True)
    ap.add_argument('--expected-wheel-sha',required=True)
    ap.add_argument('--experiment-id',required=True)
    args=ap.parse_args()
    workdir=Path(args.workdir); workdir.mkdir(parents=True, exist_ok=True)
    forbidden=[r'C:\Users\Done m s\RTF-V5\rtf', r'packages\relational_token_framework\src\rtf', r'NRTF_AWW_CLEANROOM_IMPLEMENTATION_001\src']
    prov=verify_provenance(args.expected_dist, args.expected_wheel_sha, forbidden)
    corpus=json.loads(Path(args.corpus).read_text(encoding='utf-8'))
    docs=corpus['docs']; train_ids=set(corpus['split']['train'])
    train_texts=[d['text'] for d in docs if d['id'] in train_ids]
    ad=get_adapter(args.adapter)
    ad.fit(train_texts)
    meta={"adapter":ad.name,"package":args.expected_dist,"version":ad.version,"module_file":ad.module_file,"wheel_sha256":args.expected_wheel_sha,"experiment_id":args.experiment_id,"provenance":prov}
    results=[]

    # A. Functional
    for d in docs[:25]:
        def f(d=d):
            ids=ad.encode(d['text']); dec=ad.decode(ids)
            eq,norm=ad.roundtrip_eq(d['text'],dec)
            return {"status":"PASS","expected":"encode->decode executes; roundtrip compared per tokenizer contract","actual":{"n_ids":len(ids),"roundtrip_contract_equal":eq,"decoded":dec[:120]}}
        run_case(results,'functional',f"func_{d['id']}",f"Encode/decode {d['id']}",f,meta)
    for label,txt in [('empty',''),('space',' '),('tabs','\t\t'),('newlines','\n\n'),('mixed_ws',' \t\n\r\n '),('punct','Hello, world! (test): a-b; c/d?'),('numbers','value 12345 and 3.14159 -7'),('mixed_alnum','abc123 XYZ789 token2vec')]:
        def f(txt=txt,label=label):
            ids=ad.encode(txt); dec=ad.decode(ids); eq,_=ad.roundtrip_eq(txt,dec)
            return {"status":"PASS","expected":"no crash; deterministic types","actual":{"n_ids":len(ids),"decoded_type":type(dec).__name__,"roundtrip_contract_equal":eq}}
        run_case(results,'functional',f'func_{label}',label,f,meta)
    def f_long():
        txt=('the cat sees the map. '*1500).strip(); ids=ad.encode(txt); dec=ad.decode(ids)
        return {"status":"PASS","expected":"handles long input","actual":{"chars":len(txt),"n_ids":len(ids)}}
    run_case(results,'functional','func_long_input','Long input 1500 repeats',f_long,meta)

    # B. Unicode
    unicode_cases=[
        ('nfc',unicodedata.normalize('NFC','caf? na?ve r?sum? S?o Paulo')),
        ('nfd',unicodedata.normalize('NFD','caf? na?ve r?sum? S?o Paulo')),
        ('combining','e\u0301 n\u0303 a\u0308 o\u0302 u\u0308'),
        ('accented','?ngstr?m fa?ade co?perate'),
        ('cyrillic','?????? ??? ????'),
        ('greek','???? ??? ?????'),
        ('arabic','????? ???????'),
        ('hebrew','???? ????'),
        ('devanagari','?????? ??????'),
        ('cjk','?? ?? ??'),
        ('emoji','robot ?? map ??? cat ??'),
        ('mixed_lang','hello ??? ?? caf? ??'),
        ('zwj','family ??\u200d??\u200d??\u200d?? end'),
        ('rtl_mark','abc \u200f ????'),
        ('unusual','zero\u200bwidth \ufeffBOM \u2060wj'),
    ]
    for label,txt in unicode_cases:
        def f(txt=txt,label=label):
            ids=ad.encode(txt); dec=ad.decode(ids); eq,_=ad.roundtrip_eq(txt,dec)
            return {"status":"PASS","expected":"no crash; return ids/str","actual":{"n_ids":len(ids),"roundtrip_contract_equal":eq}}
        run_case(results,'unicode',f'uni_{label}',label,f,meta)
    def f_nfc_nfd_obs():
        nfc=unicodedata.normalize('NFC','caf? na?ve r?sum?')
        nfd=unicodedata.normalize('NFD','caf? na?ve r?sum?')
        i1=ad.encode(nfc); i2=ad.encode(nfd)
        return {"status":"PASS","expected":"observe behavior; equality not assumed","actual":{"nfc_ids":i1,"nfd_ids":i2,"ids_equal":i1==i2}}
    run_case(results,'unicode','uni_nfc_nfd_observation','NFC/NFD observation',f_nfc_nfd_obs,meta)

    # C. Reliability
    def f_det_proc():
        txt='the robot finds a cup.'
        enc=[ad.encode(txt) for _ in range(30)]
        dec=[ad.decode(enc[0]) for _ in range(30)]
        return {"status":"PASS" if all(x==enc[0] for x in enc) and all(x==dec[0] for x in dec) else "FAIL","expected":"identical across 30 repeats","actual":{"encode_equal":all(x==enc[0] for x in enc),"decode_equal":all(x==dec[0] for x in dec)}}
    run_case(results,'reliability','rel_determinism_30x','In-process determinism',f_det_proc,meta)

    def f_det_fresh_process():
        # fresh process: run small script with same env python, verify same ids
        code=r'''import json,sys,unicodedata
from pathlib import Path
sys.path.insert(0,r"__WORKDIR__")
# minimal inline: reimport adapter logic by invoking installed packages
adapter="__ADAPTER__"
text="the robot finds a cup."
if adapter=='nrtf_cleanroom':
    from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
    tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
    tok.fit(["the robot finds a cup because the dog sees a cup.","the cat finds the book because the robot holds a map.","a bird likes the key."])
    ids=tok.encode(text, add_eos=True)
else:
    from rtf import CanonicalTokenizer
    tok=CanonicalTokenizer(); tok.fit_texts(["the robot finds a cup because the dog sees a cup.","the cat finds the book because the robot holds a map.","a bird likes the key."])
    ids=tok.encode_text(text)
print(json.dumps(ids))
'''
        # use a deterministic small training corpus subset for cross-process check
        train_subset = train_texts[:30]
        code2=r'''import json,sys
adapter=sys.argv[1]
text=sys.argv[2]
train=json.loads(sys.argv[3])
if adapter=='nrtf_cleanroom':
    from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
    tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
    tok.fit(train); ids=tok.encode(text, add_eos=True)
else:
    from rtf import CanonicalTokenizer
    tok=CanonicalTokenizer(); tok.fit_texts(train); ids=list(tok.encode_text(text))
print(json.dumps(ids))
'''
        txt='the robot finds a cup.'
        baseline=ad.encode(txt)
        proc_ids=[]
        for i in range(3):
            r=subprocess.run([sys.executable,'-c',code2,args.adapter,txt,json.dumps(train_subset)],capture_output=True,text=True,encoding='utf-8',errors='replace',cwd=str(workdir),timeout=120)
            if r.returncode!=0:
                return {"status":"FAIL","expected":"same ids in fresh processes","actual":{"rc":r.returncode,"stderr":r.stderr[-500:]}}
            proc_ids.append(json.loads(r.stdout.strip().splitlines()[-1]))
        eq=all(x==proc_ids[0] for x in proc_ids)
        # also compare to in-process on same fit? ad was fit on full train_texts; fresh processes fit on subset, so compare among fresh processes only
        return {"status":"PASS" if eq else "FAIL","expected":"identical across fresh processes (same train subset)","actual":{"fresh_process_equal":eq,"ids":proc_ids[0],"n_processes":3}}
    run_case(results,'reliability','rel_determinism_fresh_process','Determinism across fresh processes',f_det_fresh_process,meta)

    def f_snapshot():
        p=workdir/f'{ad.name}_snapshot.bin'
        saved=ad.save(p)
        if not saved: return {"status":"SKIP","expected":"save/load","actual":"snapshot unsupported"}
        ad2=get_adapter(args.adapter); ad2.load(p)
        txt='the robot finds a cup.'
        i1=ad.encode(txt); i2=ad2.encode(txt)
        return {"status":"PASS" if i1==i2 else "FAIL","expected":"reload encode equal","actual":{"reload_equal":i1==i2}}
    run_case(results,'reliability','rel_snapshot_roundtrip','Snapshot save/load',f_snapshot,meta)

    def f_corrupt():
        p=workdir/f'{ad.name}_corrupt.bin'; p.write_text('{corrupt',encoding='utf-8')
        try:
            ad2=get_adapter(args.adapter); ad2.load(p)
            return {"status":"FAIL","expected":"raise or explicit error","actual":"loaded corrupted"}
        except Exception as e:
            return {"status":"PASS","expected":"explicit exception","actual":{"exception":type(e).__name__}}
    run_case(results,'reliability','rel_corrupt_snapshot','Corrupted snapshot',f_corrupt,meta)

    def f_invalid_ids():
        cases=[[-1],[10**9],[0,1,999999],['a'],[None]]
        outs=[]
        for c in cases:
            try:
                d=ad.decode(c); outs.append({"in":str(c),"out":"no_exception","decoded":str(d)[:80]})
            except Exception as e:
                outs.append({"in":str(c),"out":"exception","exc":type(e).__name__})
        return {"status":"PASS","expected":"explicit behavior per case","actual":outs}
    run_case(results,'reliability','rel_invalid_ids','Invalid token IDs',f_invalid_ids,meta)

    # D. Robustness
    random.seed(20261204)
    def f_prop_ascii():
        failures=[]
        for i in range(150):
            n=random.randint(0,300)
            txt=''.join(chr(random.randint(32,126)) for _ in range(n))
            try:
                ids=ad.encode(txt)
                if not isinstance(ids,list) or not all(isinstance(x,int) for x in ids): failures.append({"i":i,"reason":"bad ids"})
                dec=ad.decode(ids)
                if not isinstance(dec,str): failures.append({"i":i,"reason":"bad dec"})
            except Exception as e:
                failures.append({"i":i,"exc":type(e).__name__})
        return {"status":"PASS" if not failures else "FAIL","expected":"no crash/type violations","actual":{"trials":150,"n_failures":len(failures),"failures":failures[:20]}}
    run_case(results,'robustness','rob_property_ascii_150','Random ASCII property',f_prop_ascii,meta)

    def f_prop_unicode():
        failures=[]
        # curated unicode ranges
        pool=["?","?","?ber","??????","?????","????","??????","??","??","??","???","e\u0301","a\u0308","\u200b","\u200d","word","test","42"]
        for i in range(120):
            txt=' '.join(random.choice(pool) for _ in range(random.randint(0,40)))
            try:
                ids=ad.encode(txt); dec=ad.decode(ids)
                if not isinstance(ids,list) or not isinstance(dec,str): failures.append({"i":i,"reason":"type"})
            except Exception as e:
                failures.append({"i":i,"exc":type(e).__name__})
        return {"status":"PASS" if not failures else "FAIL","expected":"no crash/type violations","actual":{"trials":120,"n_failures":len(failures),"failures":failures[:20]}}
    run_case(results,'robustness','rob_property_unicode_120','Random unicode property',f_prop_unicode,meta)

    def f_adversarial():
        cases={
            "null":"hello\u0000world","rtl":"abc \u202e cba","zalgo":"a\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u0307",
            "huge_repeat":"a"*100000,"format":"test\u200c\u200d\u2060\ufeff","controls":''.join(chr(i) for i in range(0,32)),
            "high_unicode":"\U0001F4A9\U0001F916\U000E0100","long_token":"x"*50000
        }
        out={}
        for k,v in cases.items():
            try:
                ids=ad.encode(v); dec=ad.decode(ids); out[k]={"status":"PASS","n_ids":len(ids)}
            except Exception as e:
                out[k]={"status":"FAIL","exc":type(e).__name__,"msg":str(e)[:200]}
        nf=sum(1 for v in out.values() if v['status']=='FAIL')
        return {"status":"PASS" if nf==0 else "FAIL","expected":"explicit pass/fail per adversarial case","actual":{"n_failures":nf,"cases":out}}
    run_case(results,'robustness','rob_adversarial','Adversarial/stress inputs',f_adversarial,meta)

    summary={"total":len(results),"passed":sum(r['status']=='PASS' for r in results),"failed":sum(r['status']=='FAIL' for r in results),"skipped":sum(r['status']=='SKIP' for r in results)}
    by_group={}
    for r in results:
        g=r['group']; by_group.setdefault(g,{"total":0,"passed":0,"failed":0,"skipped":0})
        by_group[g]['total']+=1; by_group[g][{'PASS':'passed','FAIL':'failed','SKIP':'skipped'}[r['status']]]+=1
    report={"generated":time.strftime('%Y-%m-%dT%H:%M:%S%z'),"experiment_id":args.experiment_id,"meta":meta,"summary":summary,"by_group":by_group,"results":results}
    Path(args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({"ok":True,"out":args.out,"summary":summary}))
if __name__=='__main__':
    main()
