import json, os, sys, subprocess, time, hashlib
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
matrix=json.loads((base/"configs"/"EXPERIMENT_MATRIX_FINAL.json").read_text(encoding='utf-8'))
runs=matrix['amendment_002']['planned_runs']
# settings per dataset
settings={
    'gsm8k_main': {'max_steps':400,'eval_every':100,'batch_size':8,'grad_accum':4},
    'python_stdlib': {'max_steps':600,'eval_every':100,'batch_size':4,'grad_accum':8},
}
out=base/'results'/'batch_runs.jsonl'
out.parent.mkdir(parents=True, exist_ok=True)
done=set()
if out.exists():
    for line in out.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                r=json.loads(line); 
                if r.get('status')=='COMPLETED': done.add(r['run_id'])
            except: pass
print('already_done', len(done))
for r in runs:
    rid=r['run_id']
    if rid in done:
        print('SKIP', rid); continue
    ds=r['dataset']; arm=r['arm']; seed=r['seed']
    s=settings[ds]
    cmd=[sys.executable, str(base/'scripts'/'run_phase5b.py'),
         '--run-id',rid,'--arm',arm,'--dataset',ds,'--seed',str(seed),
         '--out-root',str(base),'--max-steps',str(s['max_steps']),'--eval-every',str(s['eval_every']),
         '--batch-size',str(s['batch_size']),'--grad-accum',str(s['grad_accum'])]
    print('RUN', rid, arm, ds, seed)
    t0=time.time()
    proc=subprocess.run(cmd, capture_output=True, text=True)
    elapsed=time.time()-t0
    rec={'run_id':rid,'arm':arm,'dataset':ds,'seed':seed,'returncode':proc.returncode,'elapsed_s':elapsed,'stdout_tail':proc.stdout[-1000:],'stderr_tail':proc.stderr[-1000:]}
    if proc.returncode==0:
        # parse last json line
        lines=[l for l in proc.stdout.splitlines() if l.strip().startswith('{')]
        if lines:
            try: rec.update(json.loads(lines[-1]))
            except: pass
        rec['status']=rec.get('status','COMPLETED')
    else:
        rec['status']='FAILED'
    with out.open('a',encoding='utf-8') as f: f.write(json.dumps(rec)+'\n')
    print('  ->', rec.get('status'), 'elapsed', round(elapsed,1))
    if proc.returncode!=0:
        print('  STDERR:', proc.stderr[-500:])
        # continue to next run (do not halt whole campaign)
print('batch_done')
