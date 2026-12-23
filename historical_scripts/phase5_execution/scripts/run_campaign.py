
import json, subprocess, sys, time
from pathlib import Path
root = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5_EXECUTION_001")
runs = json.loads((root/'configs'/'run_matrix.json').read_text())['runs']
run_root = root/'runs'
py = sys.executable
for i,r in enumerate(runs,1):
    result = run_root/r['run_id']/'result.json'
    if result.exists():
        try:
            obj=json.loads(result.read_text(encoding='utf-8'))
            if obj.get('status')=='COMPLETED':
                print(f"[{i}/30] SKIP {r['run_id']}")
                continue
        except Exception:
            pass
    print(f"[{i}/30] RUN {r['run_id']}")
    cmd=[py, str(root/'scripts'/'run_phase5.py'), '--arm', r['arm'], '--dataset', r['dataset'], '--seed', str(r['seed']), '--run-root', str(run_root), '--dataset-root', r['dataset_root']]
    proc=subprocess.run(cmd, cwd=str(root))
    if proc.returncode != 0:
        print(f"FAILED {r['run_id']} rc={proc.returncode}")
        # continue to next run (no silent hiding; failure will be visible in missing result)
    else:
        print(f"DONE {r['run_id']}")
print('CAMPAIGN LOOP FINISHED')
