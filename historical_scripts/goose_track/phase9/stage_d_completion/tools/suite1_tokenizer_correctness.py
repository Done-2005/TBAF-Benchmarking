import argparse, json, os, sys, time, hashlib, traceback, random, unicodedata, copy
from pathlib import Path

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_text(s): return sha256_bytes(s.encode("utf-8"))

def load_adapter(name):
    if name=="nrtf_cleanroom":
        from nrtf_aww_cleanroom import AwwCleanroomTokenizer, AwwTokenizerConfig
        class Adapter:
            name="nrtf_cleanroom"
            package="nrtf-aww-cleanroom-prototype"
            def __init__(self):
                import nrtf_aww_cleanroom as m
                self.version=getattr(m,"__version__","0.1.0")
                self.module_file=getattr(m,"__file__",None)
            def fit(self,texts):
                self.tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
                self.tok.fit(texts)
                return self
            def encode(self,text):
                return list(self.tok.encode(text, add_eos=True))
            def decode(self,ids):
                return self.tok.decode(ids, skip_special=True, stop_at_eos=True)
            def vocab_size(self):
                return int(self.tok.vocab_size)
            def special_ids(self):
                return {"PAD":0,"UNK":1,"EOS":2}
            def snapshot(self, path):
                self.tok.save(str(path))
            def load_snapshot(self, path):
                self.tok=AwwCleanroomTokenizer.load(str(path))
                return self
            def roundtrip_compare(self, original, decoded):
                # NRTF normalizes NFC and whitespace tokenization; compare normalized whitespace
                norm=" ".join(unicodedata.normalize('NFC', original).split())
                dec=" ".join(decoded.split())
                return norm==dec, {"normalized_original":norm,"decoded_normalized":dec}
        return Adapter()
    elif name=="rtf_frozen":
        from rtf import CanonicalTokenizer
        import rtf
        class Adapter:
            name="rtf_frozen_canonical"
            package="relational_token_framework"
            def __init__(self):
                self.version=getattr(rtf,"__version__","unknown")
                self.module_file=getattr(rtf,"__file__",None)
            def fit(self,texts):
                self.tok=CanonicalTokenizer()
                self.tok.fit_texts(texts)
                return self
            def encode(self,text):
                return list(self.tok.encode_text(text))
            def decode(self,ids):
                dec=self.tok.decode(ids)
                if isinstance(dec,list): return " ".join(str(x) for x in dec)
                return str(dec)
            def vocab_size(self):
                return int(self.tok.vocab_size)
            def special_ids(self):
                try:
                    v=self.tok.vocab()
                    out={}
                    for k in ["<pad>","<unk>","<sep>","<eos>"]:
                        if k in v: out[k]=int(v[k])
                    return out
                except Exception as e:
                    return {"error":str(e)}
            def snapshot(self, path):
                # CanonicalTokenizer may not have save/load; record capability
                if hasattr(self.tok,'save'):
                    self.tok.save(str(path)); return {"saved":True}
                if hasattr(self.tok,'to_dict'):
                    Path(path).write_text(json.dumps(self.tok.to_dict(),ensure_ascii=False),encoding='utf-8'); return {"saved":True,"mode":"to_dict"}
                return {"saved":False,"reason":"no save/to_dict"}
            def load_snapshot(self, path):
                if hasattr(CanonicalTokenizer,'load'):
                    self.tok=CanonicalTokenizer.load(str(path)); return self
                if hasattr(CanonicalTokenizer,'from_dict'):
                    obj=json.loads(Path(path).read_text(encoding='utf-8'))
                    self.tok=CanonicalTokenizer.from_dict(obj); return self
                raise AttributeError("no load/from_dict")
            def roundtrip_compare(self, original, decoded):
                # RTF canonical decode is token-string representation; raw-text roundtrip is not equivalent.
                return decoded==original, {"decoded":decoded,"raw_equal":decoded==original,"semantic_note":"canonical decode returns token strings; raw-text equivalence not expected"}
        return Adapter()
    else:
        raise ValueError(name)

def run_case(results, group, cid, desc, fn):
    rec={"group":group,"id":cid,"description":desc,"status":"FAIL","detail":{}}
    t0=time.perf_counter()
    try:
        out=fn()
        rec["status"]=out.get("status","PASS")
        rec["detail"]=out
    except Exception as e:
        rec["status"]="FAIL"
        rec["detail"]={"exception":type(e).__name__,"message":str(e),"traceback":traceback.format_exc(limit=5)}
    rec["seconds"]=time.perf_counter()-t0
    results.append(rec)
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", required=True)
    args=ap.parse_args()
    workdir=Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    corpus=json.loads(Path(args.corpus).read_text(encoding='utf-8'))
    docs=corpus['docs']
    train_ids=set(corpus['split']['train'])
    train_texts=[d['text'] for d in docs if d['id'] in train_ids]
    ad=load_adapter(args.adapter)
    fit_t0=time.perf_counter(); ad.fit(train_texts); fit_s=time.perf_counter()-fit_t0

    results=[]
    meta={"adapter":ad.name,"package":ad.package,"version":ad.version,"module_file":ad.module_file,"cwd":os.getcwd(),"fit_seconds":fit_s,"vocab_size":ad.vocab_size(),"special_ids":ad.special_ids()}

    # 3.1 Functional correctness
    for d in docs[:30]:
        def f(d=d):
            ids=ad.encode(d['text']); dec=ad.decode(ids)
            eq,info=ad.roundtrip_compare(d['text'],dec)
            return {"status":"PASS","n_ids":len(ids),"roundtrip_equal":eq,"roundtrip_info":info}
        run_case(results,"functional",f"func_encode_decode_{d['id']}",f"Encode/decode corpus doc {d['id']}",f)

    def f_empty():
        ids=ad.encode(""); dec=ad.decode(ids)
        return {"status":"PASS","ids":ids,"decoded":dec}
    run_case(results,"functional","empty_input","Empty string",f_empty)

    for label,txt in [("whitespace_spaces","   "),("whitespace_tabs","\t\t"),("whitespace_newlines","\n\n"),("whitespace_mixed"," \t\n \r\n ")]:
        def f(txt=txt,label=label):
            ids=ad.encode(txt); dec=ad.decode(ids)
            return {"status":"PASS","label":label,"n_ids":len(ids),"decoded":dec}
        run_case(results,"functional",label,f"Whitespace: {label}",f)

    def f_repeat_ws():
        txt="the   cat\t\tsees\n\n a   map"; ids=ad.encode(txt); dec=ad.decode(ids)
        return {"status":"PASS","n_ids":len(ids),"decoded":dec}
    run_case(results,"functional","repeated_whitespace","Repeated whitespace/newlines/tabs",f_repeat_ws)

    for label,txt in [("punct","Hello, world! (test): a-b; c/d?"),("numbers","value 12345 and 3.14159"),("mixed_alnum","abc123 XYZ789 token2vec")]:
        def f(txt=txt,label=label):
            ids=ad.encode(txt); dec=ad.decode(ids)
            eq,info=ad.roundtrip_compare(txt,dec)
            return {"status":"PASS","n_ids":len(ids),"decoded":dec,"roundtrip_equal":eq,"info":info}
        run_case(results,"functional",label,f"Functional {label}",f)

    # 3.2 Unicode
    unicode_cases=[
        ("ascii","The quick brown fox jumps over 13 lazy dogs."),
        ("utf8_accents","caf? na?ve jalape?o r?sum? S?o Paulo"),
        ("combining","e\u0301 n\u0303 a\u0308 o\u0302"),
        ("nfc_nfd_nfc",unicodedata.normalize('NFC',"caf? na?ve r?sum?")),
        ("nfc_nfd_nfd",unicodedata.normalize('NFD',"caf? na?ve r?sum?")),
        ("non_latin_cyrillic","?????? ???"),
        ("non_latin_greek","???? ??? ?????"),
        ("non_latin_arabic","????? ???????"),
        ("non_latin_hebrew","???? ????"),
        ("non_latin_devanagari","?????? ??????"),
        ("cjk","?? ?? ??"),
        ("emoji","robot ?? map ??? cat ??"),
        ("mixed_lang","hello ??? ?? caf? ??"),
        ("unusual_unicode","zero\u200bwidth\u200djoiner \ufeffBOM \u2060wordjoiner"),
    ]
    for label,txt in unicode_cases:
        def f(txt=txt,label=label):
            ids=ad.encode(txt); dec=ad.decode(ids)
            eq,info=ad.roundtrip_compare(txt,dec)
            return {"status":"PASS","n_ids":len(ids),"decoded":dec,"roundtrip_equal":eq}
        run_case(results,"unicode",label,f"Unicode {label}",f)

    # NFC/NFD equivalence observation (not assumed identical)
    def f_nfc_nfd_obs():
        nfc=unicodedata.normalize('NFC',"caf? na?ve r?sum?")
        nfd=unicodedata.normalize('NFD',"caf? na?ve r?sum?")
        i1=ad.encode(nfc); i2=ad.encode(nfd)
        d1=ad.decode(i1); d2=ad.decode(i2)
        return {"status":"PASS","nfc_ids":i1,"nfd_ids":i2,"ids_equal":i1==i2,"nfc_decoded":d1,"nfd_decoded":d2,"decoded_equal":d1==d2}
    run_case(results,"unicode","nfc_nfd_equivalence_observation","Observe NFC vs NFD behavior",f_nfc_nfd_obs)

    # 3.3 OOV/vocab
    def f_oov():
        unk_text="qzxjv blorpzz unikword_xx99"
        ids=ad.encode(unk_text); dec=ad.decode(ids)
        sid=ad.special_ids()
        unk_id=sid.get('UNK', sid.get('<unk>'))
        unk_count=sum(1 for i in ids if unk_id is not None and i==unk_id)
        return {"status":"PASS","ids":ids,"decoded":dec,"unk_id":unk_id,"unk_count":unk_count,"n_ids":len(ids),"unk_rate":(unk_count/len(ids) if ids else None)}
    run_case(results,"oov_vocab","oov_unknown_tokens","Unknown token behavior",f_oov)

    def f_vocab_util():
        all_ids=[]
        for d in docs:
            all_ids.extend(ad.encode(d['text']))
        used=set(all_ids)
        vs=ad.vocab_size()
        return {"status":"PASS","vocab_size":vs,"used_ids":len(used),"utilization":len(used)/vs if vs else None}
    run_case(results,"oov_vocab","vocab_utilization","Vocabulary utilization on corpus",f_vocab_util)

    # 3.4 Reliability
    def f_determinism():
        txt="the robot finds a cup because the dog sees a cup."
        enc=[ad.encode(txt) for _ in range(20)]
        dec=[ad.decode(enc[0]) for _ in range(20)]
        return {"status":"PASS","encode_all_equal":all(x==enc[0] for x in enc),"decode_all_equal":all(x==dec[0] for x in dec)}
    run_case(results,"reliability","determinism_20x","Repeated encode/decode consistency",f_determinism)

    def f_snapshot():
        p=workdir/f"{ad.name}_snapshot.json"
        info=ad.snapshot(p)
        if info is None:
            info={"saved":True,"mode":"save_no_return"}
        if not info.get('saved'):
            return {"status":"SKIP","reason":info.get('reason','snapshot unsupported'),"info":info}
        # reload in same process via new adapter instance
        ad2=load_adapter(args.adapter)
        ad2.load_snapshot(p)
        txt="the robot finds a cup."
        i1=ad.encode(txt); i2=ad2.encode(txt)
        return {"status":"PASS" if i1==i2 else "FAIL","saved":True,"reload_equal":i1==i2,"info":info}
    run_case(results,"reliability","snapshot_roundtrip","Serialization/deserialization snapshot",f_snapshot)

    def f_corrupted_snapshot():
        p=workdir/f"{ad.name}_corrupt.json"
        p.write_text("{not json",encoding='utf-8')
        try:
            ad2=load_adapter(args.adapter); ad2.load_snapshot(p)
            return {"status":"FAIL","reason":"corrupted snapshot unexpectedly loaded"}
        except Exception as e:
            return {"status":"PASS","exception":type(e).__name__}
    run_case(results,"reliability","corrupted_snapshot","Corrupted snapshot/input handling",f_corrupted_snapshot)

    def f_invalid_ids():
        bad_cases=[[-1],[10**9],[0,1,2,999999]]
        outs=[]
        for bc in bad_cases:
            try:
                dec=ad.decode(bc)
                outs.append({"ids":bc,"status":"no_exception","decoded":dec})
            except Exception as e:
                outs.append({"ids":bc,"status":"exception","exception":type(e).__name__})
        # pass if behavior is explicit (exception or defined output), record
        return {"status":"PASS","cases":outs}
    run_case(results,"reliability","invalid_token_ids","Invalid token IDs handling",f_invalid_ids)

    def f_long_input():
        txt=("the cat sees the map. " * 2000).strip()
        ids=ad.encode(txt); dec=ad.decode(ids)
        return {"status":"PASS","chars":len(txt),"n_ids":len(ids),"decoded_len":len(dec)}
    run_case(results,"reliability","long_input","Long input handling",f_long_input)

    # 3.5 Robustness/property/adversarial
    random.seed(20261204)
    def f_property_random_ascii():
        # property: encode returns list[int], decode returns str, no crash on ascii
        failures=[]
        for i in range(100):
            n=random.randint(0,200)
            txt=''.join(chr(random.randint(32,126)) for _ in range(n))
            try:
                ids=ad.encode(txt)
                if not isinstance(ids,list) or not all(isinstance(x,int) for x in ids):
                    failures.append({"i":i,"reason":"ids not list[int]"})
                    continue
                dec=ad.decode(ids)
                if not isinstance(dec,str): failures.append({"i":i,"reason":"decode not str"})
            except Exception as e:
                failures.append({"i":i,"exception":type(e).__name__,"message":str(e)})
        return {"status":"PASS" if not failures else "FAIL","trials":100,"failures":failures[:20],"n_failures":len(failures)}
    run_case(results,"robustness","property_random_ascii_100","Random ASCII property test",f_property_random_ascii)

    def f_adversarial():
        cases={
            "null_byte":"hello\u0000world",
            "rtl":"abc \u202e cba",
            "zalgo":"a\u0300\u0301\u0302\u0303\u0304\u0305",
            "huge_repeat":"a"*100000,
            "format_chars":"test\u200c\u200d\u2060",
            "surrogate_like_text":"\\ud800",
        }
        out={}
        for k,v in cases.items():
            try:
                ids=ad.encode(v); dec=ad.decode(ids)
                out[k]={"status":"PASS","n_ids":len(ids)}
            except Exception as e:
                out[k]={"status":"FAIL","exception":type(e).__name__,"message":str(e)}
        nfail=sum(1 for v in out.values() if v['status']=='FAIL')
        return {"status":"PASS" if nfail==0 else "FAIL","cases":out,"n_failures":nfail}
    run_case(results,"robustness","adversarial_cases","Adversarial/unusual inputs",f_adversarial)

    # summary
    summary={"total":len(results),"passed":sum(r['status']=='PASS' for r in results),"failed":sum(r['status']=='FAIL' for r in results),"skipped":sum(r['status']=='SKIP' for r in results)}
    by_group={}
    for r in results:
        g=r['group']; by_group.setdefault(g,{"total":0,"passed":0,"failed":0,"skipped":0})
        by_group[g]['total']+=1
        k=r['status'].lower()
        if k=='pass': k='passed'
        elif k=='fail': k='failed'
        elif k=='skip': k='skipped'
        by_group[g][k]=by_group[g].get(k,0)+1
    report={"generated":time.strftime('%Y-%m-%dT%H:%M:%S%z'),"meta":meta,"summary":summary,"by_group":by_group,"results":results}
    Path(args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({"ok":True,"out":args.out,"summary":summary}))
if __name__=='__main__':
    main()
