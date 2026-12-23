import argparse, json, os, sys, time, hashlib, importlib.metadata as md
from pathlib import Path

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(65536),b''): h.update(c)
    return h.hexdigest()

def prov(expected_dist, expected_wheel_sha):
    import rtf
    rec={}
    rec['module_file']=str(Path(rtf.__file__).resolve())
    rec['module_version_attr']=getattr(rtf,'__version__',None)
    rec['dist_name']=md.distribution(expected_dist).metadata.get('Name')
    rec['dist_version']=md.version(expected_dist)
    du=md.distribution(expected_dist).read_text('direct_url.json')
    rec['direct_url']=json.loads(du) if du else None
    sp=Path(sys.executable).resolve().parent.parent/'Lib'/'site-packages'
    rec['in_site_packages']=sp.resolve() in Path(rec['module_file']).resolve().parents
    if rec.get('direct_url',{}).get('url','').startswith('file:///'):
        import urllib.parse
        local=urllib.parse.unquote(rec['direct_url']['url'].replace('file:///','')).replace('/','\\')
        rec['wheel_path']=local
        rec['wheel_sha256']=sha256_file(local) if Path(local).exists() else None
        rec['wheel_sha256_ok']=rec['wheel_sha256'].lower()==expected_wheel_sha.lower()
    rec['ok']=rec['in_site_packages'] and rec.get('wheel_sha256_ok') is True
    if not rec['ok']: raise RuntimeError('PROVENANCE_FAIL '+json.dumps(rec))
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--corpus',required=True)
    ap.add_argument('--outdir',required=True)
    ap.add_argument('--expected-wheel-sha',required=True)
    ap.add_argument('--experiment-id',required=True)
    args=ap.parse_args()
    outdir=Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    p=prov('relational-token-framework', args.expected_wheel_sha)

    import rtf
    from rtf import CanonicalTokenizer, RTFTokenizer
    # D1 API inventory
    api={
      'experiment_id':args.experiment_id,
      'provenance':p,
      'rtf_version_attr':getattr(rtf,'__version__',None),
      'exports':sorted([x for x in dir(rtf) if not x.startswith('_')])[:200],
      'CanonicalTokenizer_methods':sorted([x for x in dir(CanonicalTokenizer) if not x.startswith('_')]),
      'RTFTokenizer_methods':sorted([x for x in dir(RTFTokenizer) if not x.startswith('_')]),
    }
    # diagnostics
    corpus=json.loads(Path(args.corpus).read_text(encoding='utf-8'))
    train=[d['text'] for d in corpus['docs'] if d['id'] in set(corpus['split']['train'])]
    tok=CanonicalTokenizer(); tok.fit_texts(train)
    sample=corpus['docs'][0]['text']
    ids=tok.encode_text(sample)
    dec=tok.decode(ids)
    diag={'experiment_id':args.experiment_id,'provenance':p,'sample':sample,'sample_ids':ids,'sample_decode':dec,'vocab_size':tok.vocab_size}
    # D2 revalidated interchange
    enc=[]
    t0=time.perf_counter()
    for d in corpus['docs']:
        ids=tok.encode_text(d['text'])
        enc.append({"id":d['id'],"text_hash":hashlib.sha256(d['text'].encode('utf-8')).hexdigest(),"ids":ids})
    t1=time.perf_counter()
    for e in enc:
        e['decoded']=tok.decode(e['ids'])
    t2=time.perf_counter()
    interchange={
      'experiment_id':args.experiment_id,
      'tokenizer':'relational_token_framework_canonical',
      'package':'relational_token_framework',
      'dist_version':p['dist_version'],
      'module_version_attr':p['module_version_attr'],
      'wheel_sha256':args.expected_wheel_sha,
      'module_file':p['module_file'],
      'vocab_size':tok.vocab_size,
      'encode_seconds':t1-t0,
      'decode_seconds':t2-t1,
      'encoded':enc,
      'note':'Regenerated with provenance verification; CanonicalTokenizer decode returns token strings, not raw text roundtrip.'
    }
    (outdir/'rtf_d1_api_inventory_cycle2.json').write_text(json.dumps(api,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    (outdir/'rtf_diagnostics_cycle2.json').write_text(json.dumps(diag,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    (outdir/'rtf_interchange_cycle2.json').write_text(json.dumps(interchange,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    manifest={'experiment_id':args.experiment_id,'provenance':p,'files':{f:sha256_file(outdir/f) for f in ['rtf_d1_api_inventory_cycle2.json','rtf_diagnostics_cycle2.json','rtf_interchange_cycle2.json']}}
    (outdir/'rtf_revalidation_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'ok':True,'outdir':str(outdir)}))

if __name__=='__main__':
    main()
