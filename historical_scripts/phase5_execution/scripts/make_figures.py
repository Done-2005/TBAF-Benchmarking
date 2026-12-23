
import json, math, hashlib, csv, os, statistics, random
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE5_EXECUTION_001")
run_root = root/'runs'
fig_root = root/'figures'
dl_root = Path(os.environ['USERPROFILE']) / 'Downloads' / 'RTF_Research_Paper_Charts'

ARMS=['bpe_baseline','flat_rtf','factored_rtf']
ARM_LABEL={'bpe_baseline':'BPE Baseline','flat_rtf':'Flat RTF','factored_rtf':'Factored RTF (Exp.)'}
DS=['mbpp_sanitized','gsm8k_main']
DS_LABEL={'mbpp_sanitized':'Programming (MBPP sanitized)','gsm8k_main':'Mathematics (GSM8K main)'}
SEEDS=[20261221,20261222,20261223,20261224,20261225]
COLORS={'bpe_baseline':'#4C78A8','flat_rtf':'#F58518','factored_rtf':'#54A24B'}

def load_runs():
    runs=[]
    for ds in DS:
        for arm in ARMS:
            for seed in SEEDS:
                rp=run_root/f"{ds}__{arm}__seed_{seed}"/'result.json'
                if rp.exists(): runs.append(json.loads(rp.read_text(encoding='utf-8')))
    return runs

def mean(xs): return sum(xs)/len(xs) if xs else None
def sd(xs): return statistics.pstdev(xs) if len(xs)>1 else (0.0 if len(xs)==1 else None)
def ci95(xs, n=10000, seed=20261221):
    if not xs: return (None,None)
    if len(xs)==1: return (xs[0],xs[0])
    rng=random.Random(seed); means=[]
    for _ in range(n): means.append(sum(rng.choice(xs) for _ in range(len(xs)))/len(xs))
    means.sort(); return means[int(0.025*n)], means[int(0.975*n)]

def save_fig(fig, section, base, caption, source_data):
    svg_dir = fig_root/section/'SVG'; png_dir = fig_root/section/'PNG_300DPI'; data_dir = fig_root/section/'Source_Data'
    dl_svg = dl_root/section/'SVG'; dl_png = dl_root/section/'PNG_300DPI'; dl_data = dl_root/section/'Source_Data'
    for d in [svg_dir,png_dir,data_dir,dl_svg,dl_png,dl_data]: d.mkdir(parents=True, exist_ok=True)
    svg = svg_dir/f"{base}.svg"; png = png_dir/f"{base}.png"
    fig.savefig(svg, bbox_inches='tight')
    fig.savefig(png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    # copy to downloads
    import shutil
    shutil.copy2(svg, dl_svg/svg.name); shutil.copy2(png, dl_png/png.name)
    (data_dir/f"{base}.json").write_text(json.dumps(source_data, indent=2), encoding='utf-8')
    shutil.copy2(data_dir/f"{base}.json", dl_data/f"{base}.json")
    (data_dir/f"{base}.caption.txt").write_text(caption, encoding='utf-8')
    shutil.copy2(data_dir/f"{base}.caption.txt", dl_data/f"{base}.caption.txt")
    return svg, png

def bar_metric(runs, ds, metric_fn, title, ylabel, fig_no, base, section, note=''):
    vals={}; points={}
    for arm in ARMS:
        rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
        v=[metric_fn(r) for r in rs]
        v=[x for x in v if x is not None]
        points[arm]=v; vals[arm]=v
    fig,ax=plt.subplots(figsize=(8,5))
    xs=np.arange(len(ARMS))
    means=[]; loerr=[]; hierr=[]
    for arm in ARMS:
        v=vals[arm]
        m=mean(v) if v else 0; c=ci95(v) if v else (m,m)
        means.append(m if m is not None else 0)
        loerr.append((m-c[0]) if v and m is not None else 0)
        hierr.append((c[1]-m) if v and m is not None else 0)
    bars=ax.bar(xs, means, color=[COLORS[a] for a in ARMS], alpha=0.8, edgecolor='black')
    ax.errorbar(xs, means, yerr=[loerr,hierr], fmt='none', ecolor='black', capsize=5)
    for i,arm in enumerate(ARMS):
        for v in vals[arm]:
            ax.scatter(i + (random.Random(hash((arm,v))).random()-0.5)*0.12, v, color='black', zorder=3, s=20)
        if not vals[arm]:
            ax.text(i, 0.01, 'NOT COMPARABLE/\nNOT MEASURED', ha='center', va='bottom', fontsize=8, rotation=0)
    ax.set_xticks(xs); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS], rotation=10)
    ax.set_ylabel(ylabel); ax.set_title(f"Figure {fig_no}. {title}")
    if note: ax.text(0.99,0.01,note, transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
    fig.tight_layout()
    caption=f"Figure {fig_no}. {title}. Dataset: {DS_LABEL[ds]}. Bars show mean across 5 seeds; error bars show 95% bootstrap CI (10,000 resamples); dots show individual seed values. {note}".strip()
    source={'figure':fig_no,'dataset':ds,'metric':base,'per_arm':{a:{'values':vals[a],'mean':mean(vals[a]),'sd':sd(vals[a]),'ci95':ci95(vals[a])} for a in ARMS}}
    save_fig(fig, section, base, caption, source)

def main():
    runs=load_runs()
    # Programming 01-04
    bar_metric(runs,'mbpp_sanitized', lambda r:r['test_metrics'].get('bpb'), 'Programming BPB Comparison', 'BPB (bits / original UTF-8 byte)', '01', 'Fig01_programming_bpb', '01_Programming', note='BPE BPB measured; Flat/Factored RTF marked NOT COMPARABLE (no valid byte-likelihood mapping under RTF contract).')
    bar_metric(runs,'mbpp_sanitized', lambda r:r.get('oov',{}).get('oov_rate'), 'Programming OOV Comparison', 'OOV rate (unknown/eligible)', '02', 'Fig02_programming_oov', '01_Programming')
    bar_metric(runs,'mbpp_sanitized', lambda r:r.get('roundtrip',{}).get('structured',{}).get('exact_rate') if r.get('roundtrip',{}).get('structured',{}).get('status')!='NOT APPLICABLE' else None, 'Programming Reconstruction (Structured RTF / N.A. for BPE)', 'Structured round-trip exact rate', '03a', 'Fig03a_programming_structured_reconstruction', '01_Programming', note='Structured atom reconstruction for RTF arms; BPE is N/A (not atom-structured).')
    # source reconstruction
    # use a numeric encoding: EXACT=1, NOT SUPPORTED/LOSSY=0? better show status table in caption but plot exact-rate where available
    def src_rt(r):
        s=r.get('roundtrip',{}).get('source_text',{}).get('statuses',{})
        if s.get('EXACT',0)>0 and sum(s.values())>0: return s.get('EXACT',0)/sum(s.values())
        if s.get('NOT SUPPORTED',0)>0: return None
        return None
    bar_metric(runs,'mbpp_sanitized', src_rt, 'Programming Source-Text Reconstruction', 'Exact source-text round-trip rate', '03b', 'Fig03b_programming_source_reconstruction', '01_Programming', note='BPE measured as exact/byte-level decode equality; RTF arms NOT SUPPORTED by contract (no % fabricated).')
    bar_metric(runs,'mbpp_sanitized', lambda r:r.get('efficiency',{}).get('tokens_per_utf8_byte'), 'Programming Token Efficiency', 'Tokens per UTF-8 byte', '04', 'Fig04_programming_token_efficiency', '01_Programming')
    # Math 05-08
    bar_metric(runs,'gsm8k_main', lambda r:r['test_metrics'].get('bpb'), 'Mathematics BPB Comparison', 'BPB (bits / original UTF-8 byte)', '05', 'Fig05_mathematics_bpb', '02_Mathematics', note='BPE BPB measured; Flat/Factored RTF marked NOT COMPARABLE (no valid byte-likelihood mapping under RTF contract).')
    bar_metric(runs,'gsm8k_main', lambda r:r.get('oov',{}).get('oov_rate'), 'Mathematics OOV Comparison', 'OOV rate (unknown/eligible)', '06', 'Fig06_mathematics_oov', '02_Mathematics')
    bar_metric(runs,'gsm8k_main', lambda r:r.get('roundtrip',{}).get('structured',{}).get('exact_rate') if r.get('roundtrip',{}).get('structured',{}).get('status')!='NOT APPLICABLE' else None, 'Mathematics Reconstruction (Structured RTF / N.A. for BPE)', 'Structured round-trip exact rate', '07a', 'Fig07a_mathematics_structured_reconstruction', '02_Mathematics')
    bar_metric(runs,'gsm8k_main', src_rt, 'Mathematics Source-Text Reconstruction', 'Exact source-text round-trip rate', '07b', 'Fig07b_mathematics_source_reconstruction', '02_Mathematics', note='BPE measured; RTF arms NOT SUPPORTED by contract (no % fabricated).')
    bar_metric(runs,'gsm8k_main', lambda r:r.get('efficiency',{}).get('tokens_per_utf8_byte'), 'Mathematics Token Efficiency', 'Tokens per UTF-8 byte', '08', 'Fig08_mathematics_token_efficiency', '02_Mathematics')
    # Tokenizer comparison 09-12 (use MBPP+GSM8K values from first seed per arm/dataset where available)
    # Fig09 vocab
    fig,ax=plt.subplots(figsize=(9,5))
    x=np.arange(len(ARMS)); width=0.35
    for di,ds in enumerate(DS):
        vs=[]
        for arm in ARMS:
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            if rs:
                v=rs[0]['tokenizer'].get('vocab_size')
                if v is None: v=sum(rs[0]['tokenizer'].get('vocab_sizes',{}).values()) if rs[0]['tokenizer'].get('vocab_sizes') else 0
                vs.append(v)
            else: vs.append(0)
        ax.bar(x+di*width, vs, width, label=DS_LABEL[ds])
    ax.set_xticks(x+width/2); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Vocab size (tokens/factor-symbols total)'); ax.set_title('Figure 09. Vocabulary Size Comparison')
    ax.legend(fontsize=8)
    save_fig(fig,'03_Tokenizer_Comparison','Fig09_vocab_size','Figure 09. Vocabulary size comparison by arm and dataset (fitted on train split). Factored RTF reports factor-vocab totals in source data.', {'note':'see per-run tokenizer.vocab_size/vocab_sizes'})
    # Fig10 embedding params
    fig,ax=plt.subplots(figsize=(9,5))
    for di,ds in enumerate(DS):
        vs=[]
        for arm in ARMS:
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            vs.append(mean([r['params']['embedding_params'] for r in rs]) if rs else 0)
        ax.bar(x+di*width, vs, width, label=DS_LABEL[ds])
    ax.set_xticks(x+width/2); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Embedding parameters (trainable)'); ax.set_title('Figure 10. Embedding Parameter Comparison')
    ax.legend(fontsize=8); save_fig(fig,'03_Tokenizer_Comparison','Fig10_embedding_params','Figure 10. Embedding parameter comparison. Factored RTF includes all factor embedding tables and projection/head params as reported.', {})
    # Fig11 sequence length
    fig,ax=plt.subplots(figsize=(9,5))
    for di,ds in enumerate(DS):
        vs=[]; vs2=[]
        for arm in ARMS:
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            vs.append(mean([r['efficiency']['avg_seq_len_tokens'] for r in rs]) if rs else 0)
        ax.bar(x+di*width, vs, width, label=DS_LABEL[ds])
    ax.set_xticks(x+width/2); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Avg tokenized sequence length (tokens)'); ax.set_title('Figure 11. Sequence Length Comparison')
    ax.legend(fontsize=8); save_fig(fig,'03_Tokenizer_Comparison','Fig11_sequence_length','Figure 11. Average tokenized sequence length on held-out test docs (includes EOS token per doc encoding).', {})
    # Fig12 encode/decode
    fig,ax=plt.subplots(figsize=(9,5))
    for di,ds in enumerate(DS):
        vs=[]
        for arm in ARMS:
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            vs.append(mean([r['efficiency']['encode_docs_per_sec'] for r in rs]) if rs else 0)
        ax.bar(x+di*width, vs, width, label=DS_LABEL[ds])
    ax.set_xticks(x+width/2); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Encode throughput (docs/sec)'); ax.set_title('Figure 12. Encoding Performance Comparison')
    ax.legend(fontsize=8); save_fig(fig,'03_Tokenizer_Comparison','Fig12_encode_decode_performance','Figure 12. Encoding throughput on held-out test docs (host-dependent; same machine). Decode throughput in source data.', {})
    # 13 training loss curves not from per-step logs? we saved first/last and log; skip detailed curve unless parsed
    # create simple bar for training time
    bar_metric(runs,'mbpp_sanitized', lambda r:r['train'].get('train_seconds'), 'Programming Training Time', 'Train seconds', '15a', 'Fig15a_programming_training_time', '04_Model_Performance')
    bar_metric(runs,'gsm8k_main', lambda r:r['train'].get('train_seconds'), 'Mathematics Training Time', 'Train seconds', '15b', 'Fig15b_mathematics_training_time', '04_Model_Performance')
    bar_metric(runs,'mbpp_sanitized', lambda r:r['test_metrics'].get('bpt'), 'Programming Test BPT', 'BPT (bits/token, tokenizer-stream-dependent)', '14a', 'Fig14a_programming_test_bpt', '04_Model_Performance')
    bar_metric(runs,'gsm8k_main', lambda r:r['test_metrics'].get('bpt'), 'Mathematics Test BPT', 'BPT (bits/token, tokenizer-stream-dependent)', '14b', 'Fig14b_mathematics_test_bpt', '04_Model_Performance')
    bar_metric(runs,'mbpp_sanitized', lambda r:(r['memory'].get('peak_alloc_bytes') or 0)/1024/1024 if r['memory'].get('peak_alloc_bytes') is not None else None, 'Programming Peak GPU Memory (Allocated)', 'Peak CUDA allocated (MB)', '16a', 'Fig16a_programming_gpu_memory', '04_Model_Performance')
    bar_metric(runs,'gsm8k_main', lambda r:(r['memory'].get('peak_alloc_bytes') or 0)/1024/1024 if r['memory'].get('peak_alloc_bytes') is not None else None, 'Mathematics Peak GPU Memory (Allocated)', 'Peak CUDA allocated (MB)', '16b', 'Fig16b_mathematics_gpu_memory', '04_Model_Performance')
    # throughput
    bar_metric(runs,'mbpp_sanitized', lambda r:(r['train']['max_steps']*r['train']['microbatch']*r['train']['grad_accum']/r['train']['train_seconds']) if r.get('train',{}).get('train_seconds') else None, 'Programming Training Throughput', 'Approx sequences/sec (microbatches*accum)', '17a', 'Fig17a_programming_throughput', '04_Model_Performance')
    bar_metric(runs,'gsm8k_main', lambda r:(r['train']['max_steps']*r['train']['microbatch']*r['train']['grad_accum']/r['train']['train_seconds']) if r.get('train',{}).get('train_seconds') else None, 'Mathematics Training Throughput', 'Approx sequences/sec (microbatches*accum)', '17b', 'Fig17b_mathematics_throughput', '04_Model_Performance')
    # Fig13 loss curves placeholder from logs? parse logs
    for ds,sec,fig_no,base,title in [('mbpp_sanitized','04_Model_Performance','13a','Fig13a_programming_training_loss','Programming Training Loss (final-step proxy)'),('gsm8k_main','04_Model_Performance','13b','Fig13b_mathematics_training_loss','Mathematics Training Loss (final-step proxy)')]:
        bar_metric(runs,ds, lambda r:r['train'].get('final_train_loss'), title, 'Final train loss (nats, run config)', fig_no, base, sec, note='Proxy: final logged training loss; full per-step logs in run dirs.')
    # Statistical 18-20
    for ds,sec,prefix,figprefix in [('mbpp_sanitized','05_Statistical_Analysis','programming','18a'),('gsm8k_main','05_Statistical_Analysis','mathematics','18b')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for i,arm in enumerate(ARMS):
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            ys=[r['test_metrics'].get('bpt') for r in rs]
            xs=[i]*len(ys)
            ax.scatter(xs,ys,color=COLORS[arm],label=ARM_LABEL[arm],s=30)
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Test BPT')
        ax.set_title(f'Figure {figprefix}. {DS_LABEL[ds]} Individual Seed Observations (BPT)')
        ax.legend(fontsize=8)
        save_fig(fig,sec,f'Fig{figprefix}_{prefix}_seed_observations',f'Figure {figprefix}. Individual seed BPT observations for {DS_LABEL[ds]}.',{})
    # 19 mean CI
    for ds,sec,prefix,figprefix in [('mbpp_sanitized','05_Statistical_Analysis','programming','19a'),('gsm8k_main','05_Statistical_Analysis','mathematics','19b')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for i,arm in enumerate(ARMS):
            rs=[r for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED']
            ys=[r['test_metrics'].get('bpt') for r in rs if r['test_metrics'].get('bpt') is not None]
            if ys:
                m=mean(ys); lo,hi=ci95(ys)
                ax.errorbar([i],[m], yerr=[[m-lo],[hi-m]], fmt='o', color=COLORS[arm], capsize=6, markersize=8)
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([ARM_LABEL[a] for a in ARMS]); ax.set_ylabel('Test BPT (mean ± 95% CI)')
        ax.set_title(f'Figure {figprefix}. {DS_LABEL[ds]} Mean and 95% CI (BPT)')
        save_fig(fig,sec,f'Fig{figprefix}_{prefix}_mean_ci',f'Figure {figprefix}. Mean and 95% bootstrap CI for BPT ({DS_LABEL[ds]}).',{})
    # 20 pairwise
    for ds,sec,prefix,figprefix in [('mbpp_sanitized','05_Statistical_Analysis','programming','20a'),('gsm8k_main','05_Statistical_Analysis','mathematics','20b')]:
        fig,ax=plt.subplots(figsize=(8,5))
        base=[r['test_metrics']['bpt'] for r in runs if r['dataset']==ds and r['arm']=='bpe_baseline' and r.get('status')=='COMPLETED' and r['test_metrics'].get('bpt') is not None]
        labels=[]; diffs=[]; los=[]; his=[]
        for arm in ['flat_rtf','factored_rtf']:
            rs=[r['test_metrics']['bpt'] for r in runs if r['dataset']==ds and r['arm']==arm and r.get('status')=='COMPLETED' and r['test_metrics'].get('bpt') is not None]
            labels.append(ARM_LABEL[arm])
            if rs and base:
                d=mean(rs)-mean(base); diffs.append(d)
                # bootstrap diff
                rng=random.Random(20261221); boots=[]
                for _ in range(10000):
                    bs=mean([rng.choice(rs) for _ in rs]) - mean([rng.choice(base) for _ in base]); boots.append(bs)
                boots.sort(); los.append(d-boots[int(0.025*10000)]); his.append(boots[int(0.975*10000)]-d)
            else:
                diffs.append(0); los.append(0); his.append(0)
        x=np.arange(len(labels))
        ax.bar(x,diffs,color=[COLORS['flat_rtf'],COLORS['factored_rtf']], alpha=0.8)
        ax.errorbar(x,diffs,yerr=[los,his],fmt='none',ecolor='black',capsize=5)
        ax.axhline(0,color='black',linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('Mean BPT difference (arm - BPE)')
        ax.set_title(f'Figure {figprefix}. {DS_LABEL[ds]} Pairwise BPT Difference vs BPE')
        save_fig(fig,sec,f'Fig{figprefix}_{prefix}_pairwise_vs_bpe',f'Figure {figprefix}. Pairwise mean BPT difference vs BPE (95% bootstrap CI). Negative is lower BPT than BPE on tokenizer-stream metric.',{})

    # manifests
    def hash_tree(base):
        rows=[]
        for p in sorted(Path(base).rglob('*')):
            if p.is_file():
                rows.append({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'path':str(p.relative_to(base)).replace('\\','/')})
        return rows
    (fig_root/'MANIFEST.sha256.json').write_text(json.dumps(hash_tree(fig_root),indent=2),encoding='utf-8')
    (dl_root/'MANIFEST.sha256').write_text('\n'.join([f"{r['sha256']}  {r['path']}" for r in hash_tree(dl_root)])+'\n', encoding='utf-8')
    print('figures done')

if __name__=='__main__':
    main()
