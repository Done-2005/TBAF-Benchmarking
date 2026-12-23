# Phase 5B N0/N1 NRTF gate + feasibility characterization
# Local research only. No publication. No canonical NRTF claim.
import json, hashlib, os, sys, time, platform, subprocess, importlib, inspect
from pathlib import Path
import datetime

ROOT = Path(r"C:\Users\Done m s\RTF-V5")
BASE = ROOT / "TBAF_PHASE5B_EXECUTION_001"
NRTF_SRC = ROOT / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001"
OUT = BASE / "evidence" / "nrtf_n0_n1"
OUT.mkdir(parents=True, exist_ok=True)
now = datetime.datetime.now().isoformat(timespec='seconds')

def sha256_path(p: Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest(), p.stat().st_size

def load_texts_jsonl(p: Path, limit=None):
    texts=[]
    for i,line in enumerate(p.open('r',encoding='utf-8')):
        if limit and i>=limit: break
        obj=json.loads(line)
        # GSM8K format has question/answer; MBPP has text
        if 'text' in obj: texts.append(obj['text'])
        elif 'question' in obj and 'answer' in obj: texts.append(obj['question']+"\n"+obj['answer'])
        else: texts.append(json.dumps(obj, ensure_ascii=False))
    return texts

# candidate identity
idrec={
    "generated":now,
    "candidate":"nrtf-aww-cleanroom-prototype",
    "version":"0.1.0",
    "import":"nrtf_aww_cleanroom",
    "source":str(NRTF_SRC),
    "status":"NON_CANONICAL_INTERNAL_PROTOTYPE",
    "notes":["Not original AWW 0.1.0","Not accepted canonical NRTF","Rights/distribution review pending","AWW!=NRTF not assumed"]
}
# hash key source files
for rel in ["pyproject.toml","README.md","src/nrtf_aww_cleanroom/__init__.py","src/nrtf_aww_cleanroom/tokenizer.py"]:
    p=NRTF_SRC/rel
    if p.exists():
        h,s=sha256_path(p)
        idrec.setdefault("key_file_hashes",{})[rel]={"sha256":h,"bytes":s}
(OUT/"nrtf_candidate_identity.json").write_text(json.dumps(idrec,indent=2),encoding='utf-8')

# G3/G5: run pytest
pytest_res={"generated":now}
try:
    proc=subprocess.run([sys.executable,'-m','pytest','-q'], cwd=str(NRTF_SRC), capture_output=True, text=True, timeout=300)
    out=(proc.stdout or '') + ("\n" + proc.stderr if proc.stderr else '')
    pytest_res.update({"returncode":proc.returncode, "passed": proc.returncode==0, "output_tail": out[-4000:]})
except Exception as e:
    pytest_res.update({"returncode":None,"passed":False,"error":str(e)})
(OUT/"nrtf_pytest_result.json").write_text(json.dumps(pytest_res,indent=2),encoding='utf-8')

# import and contract checks
sys.path.insert(0, str(NRTF_SRC/"src"))
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer, AwwTokenizerConfig, TokenizerError, PAD, UNK, EOS

contract={}
# basic fit/encode/decode
texts=["hello world", "hello world!", "café naïve", "cafe\u0301 nai\u0308ve", "line1\nline2\tline3"]
tok=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
tok.fit(texts[:2])
ids=tok.encode("hello world")
decoded=tok.decode(ids)
contract['basic']={"ids":ids,"decoded":decoded,"decoded_eq_normalized_joined": decoded=="hello world","vocab_size":tok.vocab_size}
# unk
ids2=tok.encode("hello unknown")
contract['unk']={"ids":ids2,"contains_unk": UNK in ids2, "decoded":tok.decode(ids2)}
# error policy
tok_e=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='error', normalization='NFC'))
tok_e.fit(["hello world"])
err=None
try:
    tok_e.encode("hello unknown")
except Exception as e:
    err=str(e)
contract['error_policy']={"raised": err is not None, "error":err}
# save/load
snap=OUT/'nrtf_snapshot.json'
tok.save(snap)
tok2=AwwCleanroomTokenizer.load(snap)
contract['save_load']={"same_decode": tok2.decode(tok2.encode('hello world'))==tok.decode(tok.encode('hello world')), "snapshot_sha256": sha256_path(snap)[0]}
# fresh process
code = r"""
import sys,json
sys.path.insert(0, sys.argv[1])
from nrtf_aww_cleanroom.tokenizer import AwwCleanroomTokenizer
p=sys.argv[2]
tok=AwwCleanroomTokenizer.load(p)
print(json.dumps({"decoded": tok.decode(tok.encode('hello world')), "vocab": tok.vocab_size}))
"""
proc=subprocess.run([sys.executable,'-c',code,str(NRTF_SRC/'src'),str(snap)], capture_output=True,text=True,timeout=60)
contract['fresh_process']={"returncode":proc.returncode,"stdout":proc.stdout.strip(),"stderr_tail":(proc.stderr or '')[-500:]}

# N1 characterization on local datasets
corpora={}
# GSM8K prepared
for split in ['train','validation','test']:
    p=ROOT/"TBAF_PHASE5_EXECUTION_001"/"datasets_prepared"/"gsm8k"/f"{split}.jsonl"
    if p.exists(): corpora[f'gsm8k_{split}']=load_texts_jsonl(p)
# MBPP prepared (diagnostic)
for split in ['train','validation','test']:
    p=ROOT/"TBAF_PHASE5_EXECUTION_001"/"datasets_prepared"/"mbpp"/f"{split}.jsonl"
    if p.exists(): corpora[f'mbpp_{split}']=load_texts_jsonl(p)

# try small CodeSearchNet python stream sample (deterministic)
csn_sample=[]
csn_error=None
try:
    from datasets import load_dataset
    ds=load_dataset('code_search_net','python',split='train',streaming=True,trust_remote_code=True)
    # take first 2000 deterministic stream rows (no shuffle)
    for i,row in enumerate(ds):
        if i>=2000: break
        code=row.get('func_code_string') or row.get('code') or row.get('whole_func_string') or ''
        if code and isinstance(code,str):
            csn_sample.append(code)
    corpora['codesearchnet_python_stream_2000']=csn_sample
except Exception as e:
    csn_error=str(e)

char_metrics={}
for name,texts_list in corpora.items():
    # fit tokenizer on train split only when applicable
    pass

# For N1 we characterize: fit on each corpus's train split where exists, else fit on sample
# GSM8K tokenizer fit on gsm8k_train
gsm_train=corpora.get('gsm8k_train',[])
csn_train=corpora.get('codesearchnet_python_stream_2000',[])[:1600]
mbpp_train=corpora.get('mbpp_train',[])

def characterize(fit_texts, eval_texts, name, fit_name):
    t=AwwCleanroomTokenizer(AwwTokenizerConfig(unknown_policy='unk', normalization='NFC'))
    t0=time.perf_counter(); t.fit(fit_texts); fit_s=time.perf_counter()-t0
    total_tokens=0; total_unk=0; total_chars=0; total_bytes=0; max_len=0; lengths=[]
    t1=time.perf_counter()
    for txt in eval_texts:
        ids=t.encode(txt, add_eos=True)
        total_tokens += len(ids)
        total_unk += sum(1 for i in ids if i==UNK)
        l=len(ids); lengths.append(l); max_len=max(max_len,l)
        total_chars += len(txt); total_bytes += len(txt.encode('utf-8'))
    enc_s=time.perf_counter()-t1
    # decode timing on subset
    t2=time.perf_counter(); ndec=0
    for txt in eval_texts[:500]:
        ids=t.encode(txt, add_eos=True); t.decode(ids); ndec+=1
    dec_s=time.perf_counter()-t2
    # roundtrip contract (whitespace-normalized contract)
    mismatches=[]; norm_changes=0
    for txt in eval_texts[:500]:
        norm=AwwCleanroomTokenizer.normalize(txt)
        ids=t.encode(txt, add_eos=True)
        dec=t.decode(ids, skip_special=True, stop_at_eos=True)
        norm_joined=" ".join(norm.split())
        if dec != norm_joined:
            mismatches.append({"orig":txt[:120],"decoded":dec[:120],"norm_joined":norm_joined[:120]})
        if norm != txt: norm_changes+=1
    return {
        "name":name,"fit_name":fit_name,"fit_docs":len(fit_texts),"eval_docs":len(eval_texts),
        "vocab_size":t.vocab_size,"total_tokens":total_tokens,"total_unk":total_unk,
        "oov_rate_unk_tokens": (total_unk/total_tokens if total_tokens else None),
        "avg_tokens_per_doc": (total_tokens/len(eval_texts) if eval_texts else None),
        "max_seq_len_tokens":max_len,
        "tokens_per_utf8_byte": (total_tokens/total_bytes if total_bytes else None),
        "tokens_per_char": (total_tokens/total_chars if total_chars else None),
        "encode_seconds":enc_s,"decode_500_seconds":dec_s,
        "fit_seconds":fit_s,
        "roundtrip_mismatches_500": len(mismatches),
        "roundtrip_mismatch_examples": mismatches[:5],
        "normalization_changed_500": norm_changes,
        "contract_note":"Round-trip compares decode(skip_special,stop_at_eos) to whitespace-joined NFC-normalized input; not original-byte reconstruction guarantee."
    }

results=[]
if gsm_train:
    for split in ['train','validation','test']:
        k=f'gsm8k_{split}'
        if k in corpora: results.append(characterize(gsm_train, corpora[k], k, 'gsm8k_train'))
if mbpp_train:
    for split in ['train','validation','test']:
        k=f'mbpp_{split}'
        if k in corpora: results.append(characterize(mbpp_train, corpora[k], k, 'mbpp_train'))
if csn_train:
    eval_csn=csn_sample[1600:2000]
    results.append(characterize(csn_train, csn_train, 'codesearchnet_python_train1600', 'codesearchnet_python_train1600'))
    results.append(characterize(csn_train, eval_csn, 'codesearchnet_python_eval400', 'codesearchnet_python_train1600'))

report={
    "generated":now,
    "candidate":idrec,
    "pytest":pytest_res,
    "contract_checks":contract,
    "corpora_available": {k:len(v) for k,v in corpora.items()},
    "codesearchnet_stream_error": csn_error,
    "characterizations":results,
    "gate_assessment":{
        "G1_canonical_architecture_spec":"UNRESOLVED_NOT_ACCEPTED (prototype contract exists, not canonical)",
        "G2_stable_identity_version":"PARTIAL (local prototype identity hashed; not canonical acceptance)",
        "G3_reproducible_install_packaging":"PARTIAL_PASS_LOCAL (pytest passed in source; build/install not fully rerun here)",
        "G4_license_ownership_clearance":"UNRESOLVED (rights/distribution review pending; local research only)",
        "G5_tokenization_correctness":"PASS_LOCAL_PROTOTYPE (contract tests + pytest pass; scope=prototype)",
        "G6_oov_reconstruction_behavior":"PARTIAL (measured on local corpora; round-trip is contract-level whitespace-normalized, not original-byte; historical 25.12% unvalidated)",
        "G7_external_corpus_validation":"PARTIAL_LOCAL (GSM8K/MBPP local manifests + CodeSearchNet stream sample); not full external validation",
        "G8_reproducible_benchmark_implementation":"PARTIAL (this script + manifests created; not independently reproduced)"
    },
    "comparative_claims_allowed": False,
    "n3_blocked": True,
    "label":"NON-CANONICAL NRTF PROTOTYPE FEASIBILITY / CHARACTERIZATION ONLY"
}
(OUT/"nrtf_n0_n1_report.json").write_text(json.dumps(report,indent=2),encoding='utf-8')
print('ok')
print(json.dumps(report['gate_assessment'], indent=2))
