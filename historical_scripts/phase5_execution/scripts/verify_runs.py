
import json, hashlib, csv
from pathlib import Path
root=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5_EXECUTION_001")
matrix=json.loads((root/'configs'/'run_matrix.json').read_text(encoding='utf-8'))['runs']
rows=[]
for r in matrix:
    rd=root/'runs'/r['run_id']
    cfgp=rd/'config.json'; resp=rd/'result.json'; ckp=rd/'checkpoint.pt'; logp=rd/'train.log'
    row={'run_id':r['run_id'],'expected_arm':r['arm'],'expected_dataset':r['dataset'],'expected_seed':r['seed'],
         'has_config':cfgp.exists(),'has_log':logp.exists(),'has_result':resp.exists(),'has_checkpoint':ckp.exists()}
    if resp.exists():
        try:
            obj=json.loads(resp.read_text(encoding='utf-8'))
            row['status']=obj.get('status')
            row['arm']=obj.get('arm'); row['dataset']=obj.get('dataset'); row['seed']=obj.get('seed')
            row['trainable_params']=obj.get('params',{}).get('trainable_params')
            row['total_params']=obj.get('params',{}).get('total_params')
            row['test_bpt']=obj.get('test_metrics',{}).get('bpt')
            row['test_bpb']=obj.get('test_metrics',{}).get('bpb')
            row['test_bpb_status']=obj.get('test_metrics',{}).get('bpb_status')
            row['oov_rate']=obj.get('oov',{}).get('oov_rate')
            row['tokens_per_utf8_byte']=obj.get('efficiency',{}).get('tokens_per_utf8_byte')
            row['train_seconds']=obj.get('train',{}).get('train_seconds')
            row['peak_alloc_bytes']=obj.get('memory',{}).get('peak_alloc_bytes')
            row['ck_sha256_recorded']=obj.get('checkpoint',{}).get('sha256')
            row['ck_bytes_recorded']=obj.get('checkpoint',{}).get('bytes')
            row['ck_bytes_actual']=ckp.stat().st_size if ckp.exists() else None
            if ckp.exists():
                h=hashlib.sha256(ckp.read_bytes()).hexdigest()
                row['ck_sha256_actual']=h
                row['ck_hash_match']=(h==row['ck_sha256_recorded'])
                row['ck_size_match']=(ckp.stat().st_size==row['ck_bytes_recorded'])
            else:
                row['ck_sha256_actual']=None; row['ck_hash_match']=None; row['ck_size_match']=None
            row['identity_match']=(row['arm']==row['expected_arm'] and row['dataset']==row['expected_dataset'] and int(row['seed'])==int(row['expected_seed']))
            row['config_present_and_valid']=cfgp.exists()
        except Exception as e:
            row['status']='INVALID_RESULT_JSON'; row['error']=str(e)
    else:
        row['status']='INCOMPLETE_OR_MISSING_RESULT'
    rows.append(row)
out=root/'results'/'run_completion_matrix.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({'total_expected':len(rows),'completed':sum(1 for r in rows if r.get('status')=='COMPLETED'),'rows':rows}, indent=2), encoding='utf-8')
# csv
with (root/'results'/'run_completion_matrix.csv').open('w',newline='',encoding='utf-8') as f:
    cols=list({k for row in rows for k in row.keys()})
    pref=['run_id','status','expected_dataset','expected_arm','expected_seed','identity_match','has_config','has_log','has_result','has_checkpoint','ck_hash_match','trainable_params','test_bpt','test_bpb','test_bpb_status']
    cols=pref+[c for c in cols if c not in pref]
    w=csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print('written', out)
print('completed', sum(1 for r in rows if r.get('status')=='COMPLETED'))
print('invalid', [r['run_id'] for r in rows if r.get('status') not in ('COMPLETED','INCOMPLETE_OR_MISSING_RESULT')])
