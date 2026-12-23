import argparse,json,time,hashlib,os,sys,statistics,platform,traceback,random
from pathlib import Path

def sha256_text(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def peak_rss_bytes_windows():
    try:
        import ctypes, ctypes.wintypes as wt
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        psapi=ctypes.WinDLL('psapi', use_last_error=True)
        kernel=ctypes.WinDLL('kernel32', use_last_error=True)
        GetCurrentProcess=kernel.GetCurrentProcess
        GetCurrentProcess.restype=wt.HANDLE
        GetProcessMemoryInfo=psapi.GetProcessMemoryInfo
        GetProcessMemoryInfo.argtypes=[wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
        GetProcessMemoryInfo.restype=wt.BOOL
        c=PROCESS_MEMORY_COUNTERS(); c.cb=ctypes.sizeof(c)
        h=GetCurrentProcess()
        ok=GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        if not ok: return None
        return {"PeakWorkingSetSize":int(c.PeakWorkingSetSize),"WorkingSetSize":int(c.WorkingSetSize),"PeakPagefileUsage":int(c.PeakPagefileUsage),"PagefileUsage":int(c.PagefileUsage)}
    except Exception as e:
        return {"error":str(e)}

def pct(vals,p):
    if not vals: return None
    vals=sorted(vals); k=(len(vals)-1)*p/100; f=int(k); c=min(f+1,len(vals)-1)
    if f==c: return vals[f]
    return vals[f]*(c-k)+vals[c]*(k-f)

def load_adapter(name):
    if name=="nrtf_cleanroom":
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        import nrtf_aww_cleanroom as m
        class A:
            name="nrtf_cleanroom"; package="nrtf-aww-cleanroom-prototype"; version=getattr(m,'__version__','0.1.0'); module_file=getattr(m,'__file__',None)
            def fit(self,texts): self.tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk',normalization='NFC')); self.tok.fit(texts); return self
            def encode(self,t): return list(self.tok.encode(t,add_eos=True))
            def decode(self,ids): return self.tok.decode(ids,skip_special=True,stop_at_eos=True)
            def vocab_size(self): return int(self.tok.vocab_size)
        return A()
    elif name=="rtf_frozen":
        from rtf import CanonicalTokenizer
        import rtf
        class A:
            name="rtf_frozen_canonical"; package="relational_token_framework"; version=getattr(rtf,'__version__','unknown'); module_file=getattr(rtf,'__file__',None)
            def fit(self,texts): self.tok=CanonicalTokenizer(); self.tok.fit_texts(texts); return self
            def encode(self,t): return list(self.tok.encode_text(t))
            def decode(self,ids):
                d=self.tok.decode(ids); return ' '.join(str(x) for x in d) if isinstance(d,list) else str(d)
            def vocab_size(self): return int(self.tok.vocab_size)
        return A()
    raise ValueError(name)

def measure_encode(ad,texts,warmup,reps):
    for _ in range(warmup):
        for t in texts: ad.encode(t)
    per_doc=[]; per_run=[]
    for _ in range(reps):
        t0=time.perf_counter_ns()
        for t in texts:
            d0=time.perf_counter_ns(); ids=ad.encode(t); d1=time.perf_counter_ns(); per_doc.append((d1-d0)/1e9)
        t1=time.perf_counter_ns(); per_run.append((t1-t0)/1e9)
    return per_doc, per_run

def measure_decode(ad,encoded_ids,warmup,reps):
    for _ in range(warmup):
        for ids in encoded_ids: ad.decode(ids)
    per_doc=[]; per_run=[]
    for _ in range(reps):
        t0=time.perf_counter_ns()
        for ids in encoded_ids:
            d0=time.perf_counter_ns(); _=ad.decode(ids); d1=time.perf_counter_ns(); per_doc.append((d1-d0)/1e9)
        t1=time.perf_counter_ns(); per_run.append((t1-t0)/1e9)
    return per_doc, per_run

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter',required=True)
    ap.add_argument('--corpus',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--reps',type=int,default=7)
    args=ap.parse_args()
    corpus=json.loads(Path(args.corpus).read_text(encoding='utf-8'))
    docs=corpus['docs']
    train_ids=set(corpus['split']['train'])
    train_texts=[d['text'] for d in docs if d['id'] in train_ids]
    ad=load_adapter(args.adapter)
    t_fit0=time.perf_counter(); ad.fit(train_texts); fit_s=time.perf_counter()-t_fit0

    texts=[d['text'] for d in docs]
    encoded=[ad.encode(t) for t in texts]
    n_docs=len(texts)
    total_chars=sum(len(t) for t in texts)
    total_bytes=sum(len(t.encode('utf-8')) for t in texts)
    total_words=sum(len(t.split()) for t in texts)
    total_tokens=sum(len(ids) for ids in encoded)
    seq_lens=[len(ids) for ids in encoded]

    # throughput / latency
    enc_doc_s, enc_run_s = measure_encode(ad,texts,args.warmup,args.reps)
    dec_doc_s, dec_run_s = measure_decode(ad,encoded,args.warmup,args.reps)

    # cold start: new adapter instance fit+single encode batch
    cold_samples=[]
    for _ in range(3):
        ad2=load_adapter(args.adapter)
        c0=time.perf_counter(); ad2.fit(train_texts); 
        for t in texts[:20]: ad2.encode(t)
        c1=time.perf_counter(); cold_samples.append(c1-c0)

    mem=peak_rss_bytes_windows()

    # serialization/storage
    snap_dir=Path(args.out).parent/'_snapshots'; snap_dir.mkdir(parents=True,exist_ok=True)
    snap_path=snap_dir/f"{ad.name}_snapshot.bin"
    snap_info={}
    try:
        if hasattr(ad.tok,'save'):
            ad.tok.save(str(snap_path)); snap_info={'saved':True,'path':str(snap_path),'bytes':snap_path.stat().st_size}
        elif hasattr(ad.tok,'to_dict'):
            snap_path=snap_dir/f"{ad.name}_snapshot.json"; snap_path.write_text(json.dumps(ad.tok.to_dict()),encoding='utf-8'); snap_info={'saved':True,'path':str(snap_path),'bytes':snap_path.stat().st_size,'mode':'to_dict'}
        else:
            snap_info={'saved':False,'reason':'no save/to_dict'}
    except Exception as e:
        snap_info={'saved':False,'error':str(e)}

    # scaling tiers synthetic derived from corpus text
    base=" ".join(texts)
    tiers=[64,256,1024,4096,16384]
    scaling=[]
    for n in tiers:
        t=(base * ((n//len(base))+2))[:n]
        # warmup
        for _ in range(2): ad.encode(t)
        runs=[]
        for _ in range(5):
            t0=time.perf_counter_ns(); ids=ad.encode(t); t1=time.perf_counter_ns(); runs.append((t1-t0)/1e9)
        ids=ad.encode(t)
        scaling.append({"target_chars":n,"actual_chars":len(t),"actual_utf8_bytes":len(t.encode('utf-8')),"n_tokens":len(ids),"encode_seconds_mean":statistics.mean(runs),"encode_seconds_p95":pct(runs,95),"tokens_per_char":len(ids)/len(t) if t else None})

    report={
        "generated":time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        "meta":{"adapter":ad.name,"package":ad.package,"version":ad.version,"module_file":ad.module_file,"platform":platform.platform(),"python":sys.version,"warmup":args.warmup,"reps":args.reps,"n_docs":n_docs,"fit_seconds":fit_s},
        "representation":{
            "vocab_size":ad.vocab_size(),"total_docs":n_docs,"total_tokens":total_tokens,"total_words":total_words,"total_chars":total_chars,"total_utf8_bytes":total_bytes,
            "tokens_per_doc":total_tokens/n_docs,"tokens_per_word":total_tokens/total_words if total_words else None,"tokens_per_char":total_tokens/total_chars if total_chars else None,"tokens_per_utf8_byte":total_tokens/total_bytes if total_bytes else None,
            "chars_per_token":total_chars/total_tokens if total_tokens else None,"bytes_per_token":total_bytes/total_tokens if total_tokens else None,
            "seq_len_mean":statistics.mean(seq_lens),"seq_len_median":statistics.median(seq_lens),"seq_len_p50":pct(seq_lens,50),"seq_len_p90":pct(seq_lens,90),"seq_len_p95":pct(seq_lens,95),"seq_len_p99":pct(seq_lens,99),"seq_len_max":max(seq_lens),"seq_len_min":min(seq_lens),
            "vocab_utilization_observed_on_corpus":len(set(i for ids in encoded for i in ids))/ad.vocab_size()
        },
        "performance":{
            "encode":{"per_doc_seconds_mean":statistics.mean(enc_doc_s),"per_doc_p50":pct(enc_doc_s,50),"per_doc_p95":pct(enc_doc_s,95),"per_doc_p99":pct(enc_doc_s,99),"batch_seconds_mean":statistics.mean(enc_run_s),"docs_per_sec":n_docs/statistics.mean(enc_run_s),"chars_per_sec":total_chars/statistics.mean(enc_run_s),"utf8_bytes_per_sec":total_bytes/statistics.mean(enc_run_s),"tokens_per_sec":total_tokens/statistics.mean(enc_run_s)},
            "decode":{"per_doc_seconds_mean":statistics.mean(dec_doc_s),"per_doc_p50":pct(dec_doc_s,50),"per_doc_p95":pct(dec_doc_s,95),"per_doc_p99":pct(dec_doc_s,99),"batch_seconds_mean":statistics.mean(dec_run_s),"docs_per_sec":n_docs/statistics.mean(dec_run_s),"chars_per_sec":total_chars/statistics.mean(dec_run_s),"utf8_bytes_per_sec":total_bytes/statistics.mean(dec_run_s),"tokens_per_sec":total_tokens/statistics.mean(dec_run_s)},
            "cold_start":{"samples_seconds":cold_samples,"mean_seconds":statistics.mean(cold_samples),"note":"Cold start measured as fresh adapter fit + encode 20 docs in same process; process-level cold start not isolated."}
        },
        "resources":{"process_memory_windows":mem,"cpu_utilization":"UNAVAILABLE - psutil not installed; no reliable per-process CPU sampling in harness","process_overhead":"UNAVAILABLE - not isolated","serialization":snap_info},
        "scaling":scaling,
        "notes":["Timing includes Python adapter call overhead; not pure native tokenizer kernel timing.","Peak memory is process-level Windows counters, not allocator-isolated tokenizer-only RSS.","Scaling uses locally derived repeated corpus text; synthetic/derived, not natural language."]
    }
    Path(args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({"ok":True,"out":args.out,"adapter":ad.name}))
if __name__=='__main__':
    main()
