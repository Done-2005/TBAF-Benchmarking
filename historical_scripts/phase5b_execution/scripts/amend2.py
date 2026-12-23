import json, hashlib, datetime
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
# amendment 002 - bounded executable matrix
txt=f"""# DECISION AMENDMENT 002 — Bounded executable matrix

Generated: {now}
Amends: D11/D13/D10 execution matrix sizing (delegated)

## Previous setting
Core matrix A0-A2 x 2 datasets x 10 seeds = 60 runs; A3 optional 5; N2 3.

## New setting (compute-bounded, authorized by D14 budget)
- Core confirmatory-minimum: A0-A2 x 2 datasets (gsm8k_main, python_stdlib) x 3 seeds (20261221-20261223) = 18 runs.
- N2 feasibility (conditional, non-canonical): N2 x gsm8k_main x 3 seeds = 3 runs.
- A3 optional: only if budget remains (not required).
Total planned executable now: 21 runs.

## Reason
RTX 3050 6GB + single-GPU local session; Phase 5 showed ~2.4 GPU-hours for 30 runs but python_stdlib is larger (12k train docs) increasing runtime. Bounded matrix preserves validity controls (3 arms, 2 datasets, multi-seed, same protocol) while completing within session/budget. Results will be reported as LIMITED POWER / FEASIBILITY+BOUNDED CONFIRMATORY, not full n=10/n=20 campaign.

## Impact
- Reduces statistical power; CIs/effect sizes labeled descriptive.
- Still includes both RTF and NRTF (N0/N1 done; N2 feasibility planned).
- Any claim limited accordingly.
"""
(base/"decisions"/"DECISION_AMENDMENT_002_BOUNDED_MATRIX.md").write_text(txt,encoding='utf-8')
# update matrix
m=json.loads((base/"configs"/"EXPERIMENT_MATRIX_FINAL.json").read_text(encoding='utf-8'))
m['amendment_002']={'generated':now,'core_seeds':[20261221,20261222,20261223],'n2_seeds':[20261221,20261222,20261223],'planned_runs':[]}
run_id=1
for ds in ["gsm8k_main","python_stdlib"]:
    for arm in ["A0","A1","A2"]:
        for seed in [20261221,20261222,20261223]:
            m['amendment_002']['planned_runs'].append({"run_id":f"B{run_id:03d}","arm":arm,"dataset":ds,"seed":seed,"track":"CORE_BOUNDED"})
            run_id+=1
for seed in [20261221,20261222,20261223]:
    m['amendment_002']['planned_runs'].append({"run_id":f"B{run_id:03d}","arm":"N2","dataset":"gsm8k_main","seed":seed,"track":"NRTF_FEASIBILITY_NON_CONFIRMATORY"})
    run_id+=1
m['amendment_002']['total_runs']=len(m['amendment_002']['planned_runs'])
(base/"configs"/"EXPERIMENT_MATRIX_FINAL.json").write_text(json.dumps(m,indent=2),encoding='utf-8')
print('ok', m['amendment_002']['total_runs'])
