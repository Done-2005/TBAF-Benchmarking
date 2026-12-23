import json, hashlib, os, random, shutil
from pathlib import Path
import datetime

ROOT=Path(r"C:\Users\Done m s\RTF-V5")
P5=ROOT/"TBAF_PHASE5_EXECUTION_001"
BASE=ROOT/"TBAF_PHASE5B_EXECUTION_001"
now=datetime.datetime.now().isoformat(timespec='seconds')

def sha256(p:Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8',newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')

# 1) GSM8K: copy Phase 5 prepared split as immutable source (verified by hash manifest)
gsm_src=P5/"datasets_prepared"/"gsm8k"
gsm_dst=BASE/"datasets_prepared"/"gsm8k"
gsm_dst.mkdir(parents=True, exist_ok=True)
manifest={"dataset":"gsm8k_main","source":"copied_from_phase5_prepared_verified","generated":now,"files":[]}
for name in ["train.jsonl","validation.jsonl","test.jsonl","train_manifest.json","validation_manifest.json","test_manifest.json"]:
    sp=gsm_src/name
    dp=gsm_dst/name
    if sp.exists():
        shutil.copy2(sp,dp)
        manifest["files"].append({"name":name,"sha256":sha256(dp),"bytes":dp.stat().st_size})
(BASE/"manifests"/"gsm8k_dataset_manifest.json").write_text(json.dumps(manifest,indent=2),encoding='utf-8')

# 2) MBPP diagnostic: copy
mbpp_src=P5/"datasets_prepared"/"mbpp"
mbpp_dst=BASE/"datasets_prepared"/"mbpp"
mbpp_dst.mkdir(parents=True, exist_ok=True)
manifest={"dataset":"mbpp_sanitized","role":"diagnostic_only","source":"copied_from_phase5_prepared_verified","generated":now,"files":[]}
for name in ["train.jsonl","validation.jsonl","test.jsonl","train_manifest.json","validation_manifest.json","test_manifest.json"]:
    sp=mbpp_src/name
    dp=mbpp_dst/name
    if sp.exists():
        shutil.copy2(sp,dp)
        manifest["files"].append({"name":name,"sha256":sha256(dp),"bytes":dp.stat().st_size})
(BASE/"manifests"/"mbpp_dataset_manifest.json").write_text(json.dumps(manifest,indent=2),encoding='utf-8')

# 3) Python stdlib corpus (programming primary)
lib=Path(r"C:\Users\Done m s\AppData\Local\Programs\Python\Python312\Lib")
py_files=[p for p in lib.rglob('*.py') if '__pycache__' not in p.parts]
rows=[]
for p in py_files:
    try:
        text=p.read_text(encoding='utf-8')
    except Exception:
        try:
            text=p.read_text(encoding='latin-1')
        except Exception:
            continue
    if len(text.strip())<50: continue
    if len(text)>20000: # chunk large files deterministically
        # split into chunks of ~8000 chars on line boundaries
        lines=text.splitlines()
        chunk=[]; size=0; idx=0
        for line in lines:
            chunk.append(line); size+=len(line)+1
            if size>=8000:
                part='\n'.join(chunk)
                rows.append({"id":f"{p.relative_to(lib).as_posix()}#chunk{idx}","path":p.relative_to(lib).as_posix(),"text":part})
                idx+=1; chunk=[]; size=0
        if chunk:
            part='\n'.join(chunk)
            if len(part.strip())>=50:
                rows.append({"id":f"{p.relative_to(lib).as_posix()}#chunk{idx}","path":p.relative_to(lib).as_posix(),"text":part})
    else:
        rows.append({"id":p.relative_to(lib).as_posix(),"path":p.relative_to(lib).as_posix(),"text":text})

# dedup by normalized text sha256
seen=set(); deduped=[]
for r in rows:
    norm=' '.join(r['text'].split())
    h=hashlib.sha256(norm.encode('utf-8')).hexdigest()
    if h in seen: continue
    seen.add(h); r['sha256_norm']=h
    deduped.append(r)

# deterministic split by hash of path/id
train=[]; val=[]; test=[]
for r in deduped:
    h=hashlib.sha256(("split::"+r['id']).encode('utf-8')).hexdigest()
    bucket=int(h[:8],16) % 100
    if bucket < 80: train.append(r)
    elif bucket < 90: val.append(r)
    else: test.append(r)

# contamination exclusion vs GSM8K/MBPP test texts (exact normalized)
def norm(s): return ' '.join(s.split())
blocked=set()
for ds in [P5/'datasets_prepared'/'gsm8k'/'test.jsonl', P5/'datasets_prepared'/'mbpp'/'test.jsonl']:
    if ds.exists():
        for line in ds.open('r',encoding='utf-8'):
            obj=json.loads(line)
            t=obj.get('text') or (obj.get('question','')+'\n'+obj.get('answer',''))
            blocked.add(norm(t))
def filter_blocked(lst):
    out=[]
    for r in lst:
        if norm(r['text']) in blocked: continue
        out.append(r)
    return out
train,val,test = filter_blocked(train), filter_blocked(val), filter_blocked(test)

# cap for bounded run if huge (deterministic by sorted id)
train=sorted(train,key=lambda x:x['id'])
val=sorted(val,key=lambda x:x['id'])
test=sorted(test,key=lambda x:x['id'])
# keep manageable but sufficient
MAX_TRAIN=12000
MAX_VAL=1500
MAX_TEST=1500
train_cap=train[:MAX_TRAIN]
val_cap=val[:MAX_VAL]
test_cap=test[:MAX_TEST]

out=BASE/'datasets_prepared'/'python_stdlib'
write_jsonl(out/'train.jsonl', [{"text":r['text']} for r in train_cap])
write_jsonl(out/'validation.jsonl', [{"text":r['text']} for r in val_cap])
write_jsonl(out/'test.jsonl', [{"text":r['text']} for r in test_cap])
# manifests
def mrows(rows):
    return [{"id":r['id'],"path":r['path'],"sha256_norm":r['sha256_norm'],"bytes_utf8":len(r['text'].encode('utf-8'))} for r in rows]
summary={
 "dataset":"python_stdlib_cpython_3.12.10",
 "generated":now,
 "source":"C:/Users/Done m s/AppData/Local/Programs/Python/Python312/Lib",
 "role":"programming_primary",
 "license_note":"Python stdlib / CPython source files; PSF license context; local research use; manifests/hashes/scripts published, not redistributed as third-party corpus claim.",
 "total_files_scanned":len(py_files),
 "rows_after_chunking":len(rows),
 "rows_after_dedup":len(deduped),
 "split_counts_before_cap":{"train":len(train),"validation":len(val),"test":len(test)},
 "split_counts_after_cap":{"train":len(train_cap),"validation":len(val_cap),"test":len(test_cap)},
 "contamination_exclusion":"normalized exact match vs MBPP/GSM8K test texts",
 "split_method":"sha256('split::'+id) mod 100 => 0-79 train,80-89 val,90-99 test",
 "tokenizer_fit":"train_only",
 "files":{
   "train":"train.jsonl","validation":"validation.jsonl","test":"test.jsonl"
 }
}
(out/'manifest_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
for name,rows_ in [('train',train_cap),('validation',val_cap),('test',test_cap)]:
    man={"dataset":"python_stdlib_cpython_3.12.10","split":name,"n_docs":len(rows_),"utf8_bytes":sum(len(r['text'].encode('utf-8')) for r in rows_), "sha256_jsonl":sha256(out/f"{name}.jsonl"),"ids":[r['id'] for r in rows_]}
    (out/f"{name}_manifest.json").write_text(json.dumps(man,indent=2),encoding='utf-8')
summary['hashes']={n:sha256(out/f"{n}.jsonl") for n in ['train','validation','test']}
(BASE/'manifests'/'python_stdlib_dataset_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary['split_counts_after_cap']))
print('ok')
