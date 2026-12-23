
import json, math, hashlib, csv, os, statistics, random
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5_EXECUTION_001")
run_root = root/'runs'
fig_root = root/'figures'
for d in ['01_Programming','02_Mathematics','03_Tokenizer_Comparison','04_Model_Performance','05_Statistical_Analysis']:
    (fig_root/d/'SVG').mkdir(parents=True, exist_ok=True)
    (fig_root/d/'PNG_300DPI').mkdir(parents=True, exist_ok=True)
    (fig_root/d/'Source_Data').mkdir(parents=True, exist_ok=True)

ARMS=['bpe_baseline','flat_rtf','factored_rtf']
ARM_LABEL={'bpe_baseline':'BPE Baseline','flat_rtf':'Flat RTF','factored_rtf':'Factored RTF (Experimental)'}
DS=['mbpp_sanitized','gsm8k_main']
DS_LABEL={'mbpp_sanitized':'Programming (MBPP sanitized)','gsm8k_main':'Mathematics (GSM8K main)'}
SEEDS=[20261221,20261222,20261223,20261224,20261225]
COLORS={'bpe_baseline':'#4C78A8','flat_rtf':'#F58518','factored_rtf':'#54A24B'}

runs=[]
for ds in DS:
    for arm in ARMS:
        for seed in SEEDS:
            rp=run_root/f"{ds}__{arm}__seed_{seed}"/'result.json'
            if rp.exists():
                runs.append(json.loads(rp.read_text(encoding='utf-8')))

# save raw aggregate
(root/'results').mkdir(exist_ok=True)
(root/'results'/'all_runs_raw.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')

# per-run CSV
fields=['run_id','dataset','arm','seed','status','trainable_params','total_params','embedding_params','non_embedding_params','buffer_params','vocab_size','test_bpt','test_bpb','test_bpb_status','test_avg_loss_nats_per_token','val_bpt','val_bpb','train_seconds','gpu_hours','peak_alloc_bytes','peak_reserved_bytes','tokens_per_utf8_byte','oov_rate','source_roundtrip_exact_rate','structured_roundtrip_exact_rate','checkpoint_sha256','checkpoint_bytes']
with (root/'results'/'per_run_results.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for r in runs:
        tm=r.get('test_metrics',{}); vm=r.get('val_metrics',{}); p=r.get('params',{}); tok=r.get('tokenizer',{}); tr=r.get('train',{}); mem=r.get('memory',{}); oov=r.get('oov',{}); eff=r.get('efficiency',{}); rt=r.get('roundtrip',{})
        w.writerow({
            'run_id':r.get('run_id'),'dataset':r.get('dataset'),'arm':r.get('arm'),'seed':r.get('seed'),'status':r.get('status'),
            'trainable_params':p.get('trainable_params'),'total_params':p.get('total_params'),'embedding_params':p.get('embedding_params'),'non_embedding_params':p.get('non_embedding_params'),'buffer_params':p.get('buffer_params'),
            'vocab_size':tok.get('vocab_size') or json.dumps(tok.get('vocab_sizes')),
            'test_bpt':tm.get('bpt'),'test_bpb':tm.get('bpb'),'test_bpb_status':tm.get('bpb_status'),'test_avg_loss_nats_per_token':tm.get('avg_loss_nats_per_token'),
            'val_bpt':vm.get('bpt'),'val_bpb':vm.get('bpb'),'train_seconds':tr.get('train_seconds'),'gpu_hours':tr.get('gpu_hours'),
            'peak_alloc_bytes':mem.get('peak_alloc_bytes'),'peak_reserved_bytes':mem.get('peak_reserved_bytes'),
            'tokens_per_utf8_byte':eff.get('tokens_per_utf8_byte'),'oov_rate':oov.get('oov_rate'),
            'source_roundtrip_exact_rate':rt.get('source_text',{}).get('exact_rate'),'structured_roundtrip_exact_rate':rt.get('structured',{}).get('exact_rate'),
            'checkpoint_sha256':r.get('checkpoint',{}).get('sha256'),'checkpoint_bytes':r.get('checkpoint',{}).get('bytes')
        })

def mean(xs): return sum(xs)/len(xs) if xs else None
def sd(xs): return statistics.pstdev(xs) if len(xs)>1 else (0.0 if len(xs)==1 else None)
def ci95_boot(xs, n=10000, seed=20261221):
    if not xs: return (None,None)
    if len(xs)==1: return (xs[0],xs[0])
    rng=random.Random(seed); means=[]
    for _ in range(n):
        samp=[rng.choice(xs) for _ in range(len(xs))]
        means.append(sum(samp)/len(samp))
    means.sort()
    lo=means[int(0.025*n)]; hi=means[int(0.975*n)]
    return (lo,hi)

def hedges_g(a,b):
    # a-b
    if len(a)<2 or len(b)<2: return None
    na,nb=len(a),len(b)
    ma,mb=mean(a),mean(b)
    sa, sb = statistics.stdev(a), statistics.stdev(b)
    sp = math.sqrt(((na-1)*sa*sa + (nb-1)*sb*sb)/(na+nb-2)) if (na+nb-2)>0 else None
    if not sp: return None
    d=(ma-mb)/sp
    J=1 - (3/(4*(na+nb)-9))
    return d*J

# aggregate
agg=[]
for ds in DS:
    for arm in ARMS:
        rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
        def vals(fn):
            v=[fn(r) for r in rs]
            return [x for x in v if x is not None]
        bpts=vals(lambda r:r['test_metrics'].get('bpt'))
        bpbs=vals(lambda r:r['test_metrics'].get('bpb'))
        oovs=vals(lambda r:r.get('oov',{}).get('oov_rate'))
        toks=vals(lambda r:r.get('efficiency',{}).get('tokens_per_utf8_byte'))
        trt=vals(lambda r:r.get('train',{}).get('train_seconds'))
        mem=vals(lambda r:r.get('memory',{}).get('peak_alloc_bytes'))
        row={'dataset':ds,'arm':arm,'n':len(rs),'seeds':[r['seed'] for r in rs]}
        for name,arr in [('test_bpt',bpts),('test_bpb',bpbs),('oov_rate',oovs),('tokens_per_utf8_byte',toks),('train_seconds',trt),('peak_alloc_bytes',mem)]:
            row[name]={'mean':mean(arr),'sd':sd(arr),'ci95_boot':ci95_boot(arr),'values':arr}
        agg.append(row)
(root/'results'/'aggregate_stats.json').write_text(json.dumps(agg, indent=2), encoding='utf-8')

# pairwise vs BPE
pairwise=[]
for ds in DS:
    base=[r for r in runs if r['dataset']==ds and r['arm']=='bpe_baseline' and r.get('status')=='COMPLETED']
    base_bpt=[r['test_metrics']['bpt'] for r in base if r['test_metrics'].get('bpt') is not None]
    for arm in ['flat_rtf','factored_rtf']:
        rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
        bpts=[r['test_metrics']['bpt'] for r in rs if r['test_metrics'].get('bpt') is not None]
        diff = (mean(bpts)-mean(base_bpt)) if bpts and base_bpt else None
        pairwise.append({'dataset':ds,'arm':arm,'baseline':'bpe_baseline','metric':'test_bpt','mean_diff_arm_minus_bpe':diff,'hedges_g':hedges_g(bpts,base_bpt),'n_arm':len(bpts),'n_bpe':len(base_bpt)})
(root/'results'/'pairwise_vs_bpe.json').write_text(json.dumps(pairwise, indent=2), encoding='utf-8')
print('runs',len(runs),'agg rows',len(agg))
