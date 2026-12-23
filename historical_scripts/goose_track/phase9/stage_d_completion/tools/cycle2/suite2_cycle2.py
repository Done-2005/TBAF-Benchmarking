import argparse, json, os, sys, time, hashlib, statistics, platform, subprocess, importlib.metadata as md
from pathlib import Path

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(65536),b''): h.update(c)
    return h.hexdigest()

def pct(vals,p):
    if not vals: return None
    vals=sorted(vals); k=(len(vals)-1)*p/100; f=int(k); c=min(f+1,len(vals)-1)
    if f==c: return vals[f]
    return vals[f]*(c-k)+vals[c]*(k-f)

def win_mem():
    try:
        import ctypes, ctypes.wintypes as wt
        class PMC(ctypes.Structure):
            _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        psapi=ctypes.WinDLL('psapi',use_last_error=True); k32=ctypes.WinDLL('kernel32',use_last_error=True)
        GetCurrentProcess=k32.GetCurrentProcess; GetCurrentProcess.restype=wt.HANDLE
        GetProcessMemoryInfo=psapi.GetProcessMemoryInfo
        GetProcessMemoryInfo.argtypes=[wt.HANDLE,ctypes.POINTER(PMC),wt.DWORD]; GetProcessMemoryInfo.restype=wt.BOOL
        c=PMC(); c.cb=ctypes.sizeof(c)
        if not GetProcessMemoryInfo(GetCurrentProcess(),ctypes.byref(c),c.cb): return {"available":False,"reason":"GetProcessMemoryInfo failed"}
        return {"available":True,"scope":"process_wide_windows_counters","PeakWorkingSetSize":int(c.PeakWorkingSetSize),"WorkingSetSize":int(c.WorkingSetSize),"PeakPagefileUsage":int(c.PeakPagefileUsage),"PagefileUsage":int(c.PagefileUsage)}
    except Exception as e:
        return {"available":False,"reason":str(e)}

def verify_provenance(expected_dist, expected_wheel_sha):
    import_name='nrtf_aww_cleanroom' if 'nrtf' in expected_dist else 'rtf'
    mod=__import__(import_name)
    rec={}
    rec['module_file']=str(Path(getattr(mod,'__file__')).resolve())
    rec['module_version_attr']=getattr(mod,'__version__',None)
    rec['dist_version']=md.version(expected_dist)
    d=md.distribution(expected_dist)
    rec['dist_name']=d.metadata.get('Name'); rec['dist_version_meta']=d.metadata.get('Version')
    du=d.read_text('direct_url.json'); rec['direct_url']=json.loads(du) if du else None
    sp=Path(sys.executable).resolve().parent.parent/'Lib'/'site-packages'
    rec['in_site_packages']=sp.resolve() in Path(rec['module_file']).resolve().parents
    wh_ok=None
    if rec.get('direct_url',{}).get('url','').startswith('file:///'):
        import urllib.parse
        local=urllib.parse.unquote(rec['direct_url']['url'].replace('file:///','')).replace('/','\\')
        rec['wheel_path']=local
        rec['wheel_sha256']=sha256_file(local) if Path(local).exists() else None
        wh_ok=rec['wheel_sha256'].lower()==expected_wheel_sha.lower() if rec.get('wheel_sha256') else False
    rec['wheel_sha256_ok']=wh_ok
    rec['ok']=rec['in_site_packages'] and wh_ok is True
    if not rec['ok']: raise RuntimeError('PROVENANCE_FAIL '+json.dumps(rec))
    return rec

def get_adapter(name, expected_dist, expected_wheel_sha):
    prov=verify_provenance(expected_dist, expected_wheel_sha)
    if name=='nrtf_cleanroom':
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        prov_rec=prov
        class A:
            name='nrtf_cleanroom'; prov=prov_rec
            def fit(self,texts): self.tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk',normalization='NFC')); t0=time.perf_counter_ns(); self.tok.fit(texts); t1=time.perf_counter_ns(); return (t1-t0)/1e9
            def encode(self,t): t0=time.perf_counter_ns(); r=list(self.tok.encode(t,add_eos=True)); t1=time.perf_counter_ns(); return r,(t1-t0)/1e9
            def decode(self,ids): t0=time.perf_counter_ns(); r=self.tok.decode(ids,skip_special=True,stop_at_eos=True); t1=time.perf_counter_ns(); return r,(t1-t0)/1e9
            def vocab_size(self): return int(self.tok.vocab_size)
            def serialize(self,path): t0=time.perf_counter_ns(); self.tok.save(str(path)); t1=time.perf_counter_ns(); return (t1-t0)/1e9
            def deserialize(self,path):
                from nrtf_aww_cleanroom import AwwCleanroomTokenizer
                t0=time.perf_counter_ns(); self.tok=AwwCleanroomTokenizer.load(str(path)); t1=time.perf_counter_ns(); return (t1-t0)/1e9
        return A()
    else:
        from rtf import CanonicalTokenizer
        import rtf
        prov_rec=prov
        class A:
            name='rtf_frozen_canonical'; prov=prov_rec
            def fit(self,texts): self.tok=CanonicalTokenizer(); t0=time.perf_counter_ns(); self.tok.fit_texts(texts); t1=time.perf_counter_ns(); return (t1-t0)/1e9
            def encode(self,t): t0=time.perf_counter_ns(); r=list(self.tok.encode_text(t)); t1=time.perf_counter_ns(); return r,(t1-t0)/1e9
            def decode(self,ids): t0=time.perf_counter_ns(); d=self.tok.decode(ids); r=' '.join(str(x) for x in d) if isinstance(d,list) else str(d); t1=time.perf_counter_ns(); return r,(t1-t0)/1e9
            def vocab_size(self): return int(self.tok.vocab_size)
            def serialize(self,path):
                t0=time.perf_counter_ns()
                if hasattr(self.tok,'save'): self.tok.save(str(path))
                elif hasattr(self.tok,'to_dict'): Path(path).write_text(json.dumps(self.tok.to_dict()),encoding='utf-8')
                else: return None
                t1=time.perf_counter_ns(); return (t1-t0)/1e9
            def deserialize(self,path):
                from rtf import CanonicalTokenizer
                t0=time.perf_counter_ns()
                if hasattr(CanonicalTokenizer,'load'): self.tok=CanonicalTokenizer.load(str(path))
                else: self.tok=CanonicalTokenizer.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
                t1=time.perf_counter_ns(); return (t1-t0)/1e9
        return A()

def stats(vals):
    if not vals: return None
    return {"n":len(vals),"mean":statistics.mean(vals),"median":statistics.median(vals),"min":min(vals),"max":max(vals),"stdev":statistics.pstdev(vals) if len(vals)>1 else 0.0,"p50":pct(vals,50),"p90":pct(vals,90),"p95":pct(vals,95),"p99":pct(vals,99)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter',required=True)
    ap.add_argument('--corpus',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--expected-dist',required=True)
    ap.add_argument('--expected-wheel-sha',required=True)
    ap.add_argument('--experiment-id',required=True)
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--reps',type=int,default=9)
    args=ap.parse_args()
    corpus=json.loads(Path(args.corpus).read_text(encoding='utf-8'))
    docs=corpus['docs']; train_ids=set(corpus['split']['train'])
    train_texts=[d['text'] for d in docs if d['id'] in train_ids]
    texts=[d['text'] for d in docs]
    total_chars=sum(len(t) for t in texts); total_bytes=sum(len(t.encode('utf-8')) for t in texts)

    ad=get_adapter(args.adapter,args.expected_dist,args.expected_wheel_sha)
    fit_s=ad.fit(train_texts)

    for _ in range(args.warmup):
        for t in texts: ad.encode(t)
    enc_docs=[]; enc_runs=[]
    all_ids=[]
    for r in range(args.reps):
        run_ids=[]; run_doc_times=[]; t0=time.perf_counter_ns()
        for t in texts:
            ids,dt=ad.encode(t); run_doc_times.append(dt); run_ids.append(ids)
        t1=time.perf_counter_ns()
        enc_docs.extend(run_doc_times); enc_runs.append((t1-t0)/1e9)
        if r==0: all_ids=run_ids
    for _ in range(args.warmup):
        for ids in all_ids: ad.decode(ids)
    dec_docs=[]; dec_runs=[]
    for r in range(args.reps):
        run_doc_times=[]; t0=time.perf_counter_ns()
        for ids in all_ids:
            _,dt=ad.decode(ids); run_doc_times.append(dt)
        t1=time.perf_counter_ns(); dec_docs.extend(run_doc_times); dec_runs.append((t1-t0)/1e9)

    snap=Path(args.out).parent/f"_snap_{ad.name}.bin"
    ser_times=[]; deser_times=[]
    for _ in range(args.reps):
        st=ad.serialize(snap)
        if st is None: break
        ser_times.append(st)
        ad2=get_adapter(args.adapter,args.expected_dist,args.expected_wheel_sha)
        dt=ad2.deserialize(snap); deser_times.append(dt)
    snap_size=snap.stat().st_size if snap.exists() else None

    base=' '.join(texts)
    scaling=[]
    for n in [64,256,1024,4096,16384]:
        t=(base*((n//len(base))+2))[:n]
        for _ in range(2): ad.encode(t)
        runs=[]; ids=None
        for _ in range(5):
            ids,dt=ad.encode(t); runs.append(dt)
        scaling.append({"target_chars":n,"actual_chars":len(t),"actual_utf8_bytes":len(t.encode('utf-8')),"n_tokens":len(ids),"encode_s":stats(runs)})

    cold=[]
    cold_script = (
        "import json,time,sys\n"
        "from pathlib import Path\n"
        "adapter=sys.argv[1]; corpus_path=sys.argv[2]\n"
        "corpus=json.loads(Path(corpus_path).read_text(encoding='utf-8'))\n"
        "train=[d['text'] for d in corpus['docs'] if d['id'] in set(corpus['split']['train'])]\n"
        "texts=[d['text'] for d in corpus['docs']][:20]\n"
        "t0=time.perf_counter()\n"
        "if adapter=='nrtf_cleanroom':\n"
        "    from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig\n"
        "    tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk',normalization='NFC')); tok.fit(train)\n"
        "    for t in texts: tok.encode(t,add_eos=True)\n"
        "else:\n"
        "    from rtf import CanonicalTokenizer\n"
        "    tok=CanonicalTokenizer(); tok.fit_texts(train)\n"
        "    for t in texts: tok.encode_text(t)\n"
        "t1=time.perf_counter(); print(json.dumps({'seconds':t1-t0}))\n"
    )
    for _ in range(3):
        r=subprocess.run([sys.executable,'-c',cold_script,args.adapter,args.corpus],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
        if r.returncode==0:
            cold.append(json.loads(r.stdout.strip().splitlines()[-1])['seconds'])
        else:
            cold.append({"error":r.stderr[-300:],"rc":r.returncode})

    total_tokens=sum(len(x) for x in all_ids)
    report={
      "generated":time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      "experiment_id":args.experiment_id,
      "meta":{"adapter":ad.name,"expected_dist":args.expected_dist,"expected_wheel_sha":args.expected_wheel_sha,"provenance":ad.prov,"warmup":args.warmup,"reps":args.reps,"n_docs":len(texts),"total_chars":total_chars,"total_utf8_bytes":total_bytes,"platform":platform.platform(),"python":sys.version},
      "fit_seconds":fit_s,
      "encode":{"per_doc_seconds":stats(enc_docs),"per_run_seconds":stats(enc_runs),"docs_per_sec_mean":len(texts)/statistics.mean(enc_runs),"chars_per_sec_mean":total_chars/statistics.mean(enc_runs),"utf8_bytes_per_sec_mean":total_bytes/statistics.mean(enc_runs),"tokens_per_sec_mean":total_tokens/statistics.mean(enc_runs)},
      "decode":{"per_doc_seconds":stats(dec_docs),"per_run_seconds":stats(dec_runs),"docs_per_sec_mean":len(texts)/statistics.mean(dec_runs),"chars_per_sec_mean":total_chars/statistics.mean(dec_runs),"utf8_bytes_per_sec_mean":total_bytes/statistics.mean(dec_runs),"tokens_per_sec_mean":total_tokens/statistics.mean(dec_runs)},
      "serialization":{"serialize_seconds":stats(ser_times),"deserialize_seconds":stats(deser_times),"snapshot_bytes":snap_size,"note":"serialization measured in-process; snapshot format tokenizer-dependent"},
      "cold_process":{"runs_seconds":cold,"note":"Fresh Python process: import+fit+encode 20 docs. Includes interpreter/import overhead; not pure tokenizer cold-start."},
      "scaling":scaling,
      "memory":{"process_wide":win_mem(),"tokenizer_isolated_rss":"NOT_AVAILABLE - psutil unavailable; no reliable isolated RSS in this harness","cpu_utilization":"NOT_AVAILABLE - psutil unavailable; no reliable per-process CPU sampling"},
      "notes":["Timing boundaries: fit timed separately; encode/decode timed per doc and per batch; serialization/deserialization timed separately.","Cold-process measured via subprocess; warm runs in-process after warmups.","Measurements include Python call overhead.","Scaling uses locally derived repeated corpus text; synthetic/derived, non-natural-language."]
    }
    Path(args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({"ok":True,"out":args.out}))
if __name__=='__main__':
    main()
