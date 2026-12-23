# create analysis/figure script (to run after batch completes)
import json
from pathlib import Path
base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
s = r"""
import json, math, hashlib, datetime, statistics, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5B_EXECUTION_001")
now=datetime.datetime.now().isoformat(timespec='seconds')
agg=json.loads((base/'results'/'phase5b_aggregate.json').read_text(encoding='utf-8'))
res=[]
for p in (base/'runs').glob('B*/result.json'):
    try: res.append(json.loads(p.read_text(encoding='utf-8')))
    except: pass
res=[r for r in res if r.get('status')=='COMPLETED']
# figure 1: test loss by arm/dataset
fig, ax = plt.subplots(figsize=(10,5))
labels=[]; means=[]; errs=[]; colors=[]
color_map={'A0':'#4C78A8','A1':'#F58518','A2':'#54A24B','N2':'#B279A2'}
for ds in ['gsm8k_main','python_stdlib']:
    for arm in ['A0','A1','A2','N2']:
        k=f'{arm}::{ds}'
        if k not in agg['aggregates']: continue
        a=agg['aggregates'][k]['test_loss_nats_per_token']
        if a['mean'] is None: continue
        labels.append(f'{arm}\n{ds.replace("_main","").replace("python_stdlib","py_stdlib")}')
        means.append(a['mean']); errs.append(a.get('ci95') or 0); colors.append(color_map.get(arm,'gray'))
x=list(range(len(labels)))
ax.bar(x, means, yerr=errs, capsize=4, color=colors)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('Test loss (nats/token)')
ax.set_title('Phase 5B bounded: test loss by arm/dataset (mean ±95% CI, n<=3)\nDescriptive only; A0=UTF-8 byte baseline; N2=NON-CANONICAL NRTF prototype')
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(base/'figures'/'test_loss_by_arm.png', dpi=300)
fig.savefig(base/'figures'/'test_loss_by_arm.svg')
plt.close(fig)
# figure 2: tokens/byte
fig, ax = plt.subplots(figsize=(10,5))
labels=[]; means=[]; errs=[]; colors=[]
for ds in ['gsm8k_main','python_stdlib']:
    for arm in ['A0','A1','A2','N2']:
        k=f'{arm}::{ds}'
        if k not in agg['aggregates']: continue
        a=agg['aggregates'][k]['tokens_per_byte']
        if a['mean'] is None: continue
        labels.append(f'{arm}\n{ds.replace("_main","").replace("python_stdlib","py_stdlib")}')
        means.append(a['mean']); errs.append(a.get('ci95') or 0); colors.append(color_map.get(arm,'gray'))
x=list(range(len(labels)))
ax.bar(x, means, yerr=errs, capsize=4, color=colors)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('Tokens per UTF-8 byte (sampled)')
ax.set_title('Phase 5B bounded: tokenizer efficiency (tokens/byte)\nA0 byte baseline ~1.0 by definition; others tokenizer-stream units')
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(base/'figures'/'tokens_per_byte_by_arm.png', dpi=300)
fig.savefig(base/'figures'/'tokens_per_byte_by_arm.svg')
plt.close(fig)
# figure 3: bpb (A0 only)
fig, ax = plt.subplots(figsize=(7,4))
labels=[]; means=[]; errs=[]
for ds in ['gsm8k_main','python_stdlib']:
    k=f'A0::{ds}'
    if k not in agg['aggregates']: continue
    a=agg['aggregates'][k].get('bpb_test',{})
    if a.get('mean') is None: continue
    labels.append(ds)
    means.append(a['mean']); errs.append(a.get('ci95') or 0)
if labels:
    x=list(range(len(labels)))
    ax.bar(x, means, yerr=errs, capsize=4, color='#4C78A8')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('BPB (bits per UTF-8 byte)')
    ax.set_title('Phase 5B bounded: A0 byte baseline BPB (MEASURED)\nRTF/NRTF BPB NOT COMPARABLE (no proven lossless byte-likelihood mapping)')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(base/'figures'/'a0_bpb.png', dpi=300)
    fig.savefig(base/'figures'/'a0_bpb.svg')
plt.close(fig)
# source data
src={'generated':now,'aggregates':agg['aggregates'],'notes':agg.get('notes',[])}
(base/'figures'/'figure_source_data.json').write_text(json.dumps(src,indent=2),encoding='utf-8')
print('ok')
"""
(base/'scripts'/'make_figures.py').write_text(s, encoding='utf-8')
print('ok')
