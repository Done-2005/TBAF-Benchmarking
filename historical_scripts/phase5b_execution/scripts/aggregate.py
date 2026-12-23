import json, math, hashlib, datetime, statistics, csv
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
runs_path=base/'results'/'batch_runs.jsonl'
run_rows=[]
if runs_path.exists():
    for line in runs_path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try: run_rows.append(json.loads(line))
            except: pass
# load per-run result.json
results=[]
for rr in run_rows:
    rid=rr.get('run_id')
    # find result file
    matches=list((base/'runs').glob(f"{rid}_*/result.json"))
    if matches:
        try:
            d=json.loads(matches[0].read_text(encoding='utf-8'))
            d['_result_path']=str(matches[0])
            results.append(d)
        except Exception as e:
            rr['load_error']=str(e)
    else:
        # maybe in batch row
        pass
# also include any result.json not in batch
for p in (base/'runs').glob('B*/result.json'):
    try:
        d=json.loads(p.read_text(encoding='utf-8'))
        if not any(x.get('run_id')==d.get('run_id') for x in results):
            d['_result_path']=str(p); results.append(d)
    except: pass

# aggregate
by={}
for r in results:
    if r.get('status')!='COMPLETED': continue
    key=(r['arm'],r['dataset'])
    by.setdefault(key,[]).append(r)

def mean_sd_ci(vals):
    vals=[v for v in vals if v is not None and not (isinstance(v,float) and (math.isnan(v) or math.isinf(v)))]
    if not vals: return {'n':0,'mean':None,'sd':None,'ci95':None}
    m=statistics.mean(vals)
    sd=statistics.stdev(vals) if len(vals)>1 else 0.0
    ci=1.96*sd/math.sqrt(len(vals)) if len(vals)>1 else 0.0
    return {'n':len(vals),'mean':m,'sd':sd,'ci95':ci,'values':vals}

agg={}
for k,rs in by.items():
    arm,ds=k
    agg[f'{arm}::{ds}']={
        'arm':arm,'dataset':ds,'n':len(rs),
        'test_loss_nats_per_token': mean_sd_ci([x['eval']['test'].get('avg_loss_nats_per_token') for x in rs]),
        'test_bpt': mean_sd_ci([x['eval']['test'].get('bpt') for x in rs]),
        'train_test_gap': mean_sd_ci([x['eval'].get('overfit_gap_test_minus_train_nats_per_token') for x in rs]),
        'bpb_status': rs[0]['eval']['bpb']['test'].get('status') if rs else None,
        'bpb_test': mean_sd_ci([x['eval']['bpb']['test'].get('value') for x in rs]) if rs and rs[0]['eval']['bpb']['test'].get('status')=='MEASURED' else {'status':'NOT_COMPARABLE_OR_NOT_MEASURED'},
        'tokens_per_byte': mean_sd_ci([x['tokenizer_metrics']['test']['tokens_per_byte'].get('tokens_per_byte') for x in rs]),
        'oov_rate': mean_sd_ci([x['tokenizer_metrics']['test']['oov'].get('oov_rate') for x in rs]),
        'train_time_s': mean_sd_ci([x['train'].get('train_time_seconds') for x in rs]),
        'run_ids':[x['run_id'] for x in rs],
    }

# pairwise (descriptive, small n)
def paired_diff(a,b,metric):
    # match by seed
    am={x['seed']:x for x in a}
    bm={x['seed']:x for x in b}
    common=sorted(set(am)&set(bm))
    diffs=[]
    for s in common:
        va=metric(am[s]); vb=metric(bm[s])
        if va is None or vb is None: continue
        diffs.append(vb-va) # b-a
    return mean_sd_ci(diffs), common

pairwise=[]
for ds in ['gsm8k_main','python_stdlib']:
    arms_present=[a for a in ['A0','A1','A2','N2'] if (a,ds) in by]
    for i in range(len(arms_present)):
        for j in range(i+1,len(arms_present)):
            a1,a2=arms_present[i],arms_present[j]
            diff,common=paired_diff(by[(a1,ds)],by[(a2,ds)], lambda r:r['eval']['test'].get('avg_loss_nats_per_token'))
            pairwise.append({'dataset':ds,'arm_a':a1,'arm_b':a2,'metric':'test_loss_nats_per_token (b-a)','n_common_seeds':len(common),'diff':diff,'label':'DESCRIPTIVE_ONLY_SMALL_N'})

out={'generated':now,'n_result_files':len(results),'n_completed':sum(1 for r in results if r.get('status')=='COMPLETED'),'aggregates':agg,'pairwise_descriptive':pairwise,
     'notes':['Small-n bounded run (max 3 seeds/cell). Descriptive only; not confirmatory.','BPT is tokenizer-stream dependent and NOT byte-comparable across tokenizers.','Only A0 BPB is MEASURED (byte baseline). RTF/NRTF BPB NOT COMPARABLE.','N2 is NON-CANONICAL prototype feasibility only.']}
(base/'results'/'phase5b_aggregate.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

# CSV
csvp=base/'results'/'phase5b_runs.csv'
with csvp.open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow(['run_id','arm','dataset','seed','status','test_loss_nats_per_token','test_bpt','bpb_status','bpb_test','train_test_gap','tokens_per_byte_test','oov_rate_test','train_time_s','max_steps','best_step'])
    for r in results:
        w.writerow([r.get('run_id'),r.get('arm'),r.get('dataset'),r.get('seed'),r.get('status'),
                    r.get('eval',{}).get('test',{}).get('avg_loss_nats_per_token'),
                    r.get('eval',{}).get('test',{}).get('bpt'),
                    r.get('eval',{}).get('bpb',{}).get('test',{}).get('status'),
                    r.get('eval',{}).get('bpb',{}).get('test',{}).get('value'),
                    r.get('eval',{}).get('overfit_gap_test_minus_train_nats_per_token'),
                    r.get('tokenizer_metrics',{}).get('test',{}).get('tokens_per_byte',{}).get('tokens_per_byte'),
                    r.get('tokenizer_metrics',{}).get('test',{}).get('oov',{}).get('oov_rate'),
                    r.get('train',{}).get('train_time_seconds'),
                    r.get('config',{}).get('max_steps'),
                    r.get('train',{}).get('best_step')])
print('ok', len(results))
