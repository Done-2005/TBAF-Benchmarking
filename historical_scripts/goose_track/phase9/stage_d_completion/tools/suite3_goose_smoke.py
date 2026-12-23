import json, os, re, time, subprocess, hashlib, datetime, shutil, sys
from pathlib import Path

ROOT=Path(r"C:\Users\Done m s\RTF-V5")
WS=ROOT/"NRTF_GOOSE_MODEL_RESEARCH_001"
STAGE=WS/"evidence/phase9/stage_d"
COMP=WS/"evidence/phase9/stage_d_completion"
GOOSE=WS/"evidence/phase9/continuation/compiler/install/goose-v2026.5-windows-x64/goose.exe"
SRC=STAGE/"source_snapshots/stage_c_src"

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(65536),b''): h.update(c)
    return h.hexdigest()

def assemble(parts, out_path):
    imports=[]; body=[]; seen=set()
    for p in parts:
        text=Path(p).read_text(encoding='utf-8')
        for line in text.splitlines():
            s=line.strip()
            if s.startswith('import ') and s.endswith(';'):
                if s not in seen:
                    seen.add(s); imports.append(s)
            else:
                body.append(line)
    for base in ['import std;','import math;']:
        if base not in seen: imports.insert(0,base)
    out='\n'.join(imports)+'\n\n'+'\n'.join(body)+'\n'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(out,encoding='utf-8',newline='\n')
    return out_path

def emit_data(name, seqs):
    lines=[f"fn {name}_n() -> i64 {{ return {len(seqs)}; }}"]
    flat=[]; offs=[]; o=0
    for s in seqs:
        offs.append(o); flat.extend(s); o+=len(s)
    lines.append(f"fn {name}_total() -> i64 {{ return {len(flat)}; }}")
    lines.append(f"fn {name}_off(i:i64) -> i64 {{")
    lines.append("  var a:i64[>..]=[];")
    for v in offs: lines.append(f"  a.push({v});")
    lines.append("  return a[i as i32]; }")
    lines.append(f"fn {name}_len(i:i64) -> i64 {{ var a:i64[>..]=[];")
    for s in seqs: lines.append(f"  a.push({len(s)});")
    lines.append("  return a[i as i32]; }")
    lines.append(f"fn {name}_tok(i:i64) -> i64 {{ var a:i64[>..]=[];")
    for v in flat: lines.append(f"  a.push({v});")
    lines.append("  return a[i as i32]; }")
    return "\n".join(lines)

def build_train_script(out_goose, cfg, seed, steps, train_seqs, val_seqs, test_seqs):
    parts=[SRC/"tensor/tensor.goose",SRC/"ops/ops.goose",SRC/"ops/backward.goose",SRC/"nn/activations.goose",SRC/"nn/loss.goose",SRC/"model/linear.goose",SRC/"model/embedding.goose",SRC/"model/attention.goose",SRC/"model/model_helpers.goose",SRC/"model/transformer.goose",SRC/"model/transformer_forward.goose",SRC/"model/transformer_backward.goose",SRC/"model/optim_flat.goose"]
    p=assemble(parts, out_goose)
    data = emit_data("tr", train_seqs) + "\n" + emit_data("va", val_seqs) + "\n" + emit_data("te", test_seqs)
    main=r'''
fn absf(x:f64)->f64 { if x<0.0 { return -x; } return x; }
fn grad_l2(g: TFParams&) -> f64 {
    var s:f64=0.0;
    for i in 0..g.n { let v=g.buf[i as i32]; s=s+v*v; }
    return sqrt(s);
}

fn eval_split(prefix:i64, nseq:i64, cfg: TFConfig&, p: TFParams&) -> f64, f64 {
    var total_loss:f64=0.0; var total_tok:i64=0; var correct:i64=0;
    for si in 0..nseq {
        var sl:i64=0;
        if prefix==0 { sl=tr_len(si); } else if prefix==1 { sl=va_len(si); } else { sl=te_len(si); }
        if sl < 2 { continue; }
        var tokens:i64[>..]=[]; var targets:i64[>..]=[];
        for j in 0..(sl-1) {
            var tok:i64=0;
            if prefix==0 { tok=tr_tok(tr_off(si)+j); } else if prefix==1 { tok=va_tok(va_off(si)+j); } else { tok=te_tok(te_off(si)+j); }
            tokens.push(tok);
        }
        for j in 1..sl {
            var tok:i64=0;
            if prefix==0 { tok=tr_tok(tr_off(si)+j); } else if prefix==1 { tok=va_tok(va_off(si)+j); } else { tok=te_tok(te_off(si)+j); }
            targets.push(tok);
        }
        let c,ok = tf_forward(tokens, sl-1, cfg, p);
        if !ok { continue; }
        for i in 0..(sl-1) {
            let tgt=targets[i as i32];
            var mval:f64=-1000000000.0;
            for j in 0..cfg.vocab { let lv=c.buf[(c.o_logits+i*cfg.vocab+j) as i32]; if lv>mval { mval=lv; } }
            var se:f64=0.0;
            for j in 0..cfg.vocab { se=se+exp(c.buf[(c.o_logits+i*cfg.vocab+j) as i32]-mval); }
            total_loss = total_loss + (mval+log(se) - c.buf[(c.o_logits+i*cfg.vocab+tgt) as i32]);
            var bi:i64=0; var bv:f64=-1000000000.0;
            for j in 0..cfg.vocab { let lv=c.buf[(c.o_logits+i*cfg.vocab+j) as i32]; if lv>bv { bv=lv; bi=j; } }
            if bi==tgt { correct=correct+1; }
            total_tok=total_tok+1;
        }
    }
    if total_tok>0 { return total_loss/(total_tok as f64), (correct as f64)/(total_tok as f64); }
    return 0.0,0.0;
}

fn main() {
    let cfg = TFConfig { vocab:__VOCAB__, seq:__SEQ__, d_model:__D_MODEL__, n_heads:__N_HEADS__, d_ff:__D_FF__ };
    var p = tf_init_params(cfg, __SEED__);
    var v = tf_zero_grads_like(p);
    let lr:f64=__LR__; let mom:f64=__MOM__; let wd:f64=0.0;
    let steps:i64=__STEPS__;
    let train_n:i64=tr_n(); let val_n:i64=va_n(); let test_n:i64=te_n();
    let init_tl, init_ta = eval_split(0, train_n, cfg, p);
    print("init_train_loss=", init_tl, " init_train_acc=", init_ta);
    var grad_clip_count:i64=0;
    for step in 0..steps {
        let si = step % train_n;
        let sl = tr_len(si);
        if sl < 2 { continue; }
        var tokens:i64[>..]=[]; var targets:i64[>..]=[];
        for j in 0..(sl-1) { tokens.push(tr_tok(tr_off(si)+j)); }
        for j in 1..sl { targets.push(tr_tok(tr_off(si)+j)); }
        var g = tf_zero_grads_like(p);
        let c,okf = tf_forward(tokens, sl-1, cfg, p);
        let loss,okb = tf_backward(tokens, targets, sl-1, cfg, p, c, g);
        if !okf || !okb { print("FAIL_STEP", step); }
        let gn = grad_l2(g);
        let clipped = clip_grad_flat(g, 1.0);
        if clipped > 0.0 { grad_clip_count = grad_clip_count + 1; }
        sgd_step_flat(lr, mom, wd, p, g, v);
        if step==0 || step==49 || step==99 || step==149 || step==199 || step==299 || step==steps-1 {
            let tl, ta = eval_split(0, 64, cfg, p);
            let vl, va = eval_split(1, val_n, cfg, p);
            print("step=", step+1, " sample_loss=", loss, " train_loss=", tl, " train_acc=", ta, " val_loss=", vl, " val_acc=", va, " grad_l2=", gn, " grad_clipped=", clipped, " clip_count=", grad_clip_count);
        }
    }
    let ftl, fta = eval_split(0, train_n, cfg, p);
    let fvl, fva = eval_split(1, val_n, cfg, p);
    let tel, tea = eval_split(2, test_n, cfg, p);
    print("final_train_loss=", ftl, " final_train_acc=", fta);
    print("final_val_loss=", fvl, " final_val_acc=", fva);
    print("final_test_loss=", tel, " final_test_acc=", tea);
    print("grad_clip_count=", grad_clip_count);
    print("CKPT_BEGIN");
    print("ckpt.vocab=__VOCAB__");
    print("ckpt.seq=__SEQ__");
    print("ckpt.d_model=__D_MODEL__");
    print("ckpt.n_heads=__N_HEADS__");
    print("ckpt.d_ff=__D_FF__");
    print("ckpt.seed=__SEED__");
    print("ckpt.steps=__STEPS__");
    print("ckpt.n=", p.n);
    for i in 0..p.n { print("p.", i, "=", p.buf[i as i32]); }
    print("CKPT_END");
}
'''
    for k,v in {
        '__VOCAB__':str(cfg['vocab']),'__SEQ__':str(cfg['seq']),'__D_MODEL__':str(cfg['d_model']),
        '__N_HEADS__':str(cfg['n_heads']),'__D_FF__':str(cfg['d_ff']),'__SEED__':str(seed),
        '__STEPS__':str(steps),'__LR__':str(cfg['lr']),'__MOM__':str(cfg['momentum'])
    }.items(): main=main.replace(k,v)
    full=Path(p).read_text(encoding='utf-8') + "\n" + data + "\n" + main
    Path(p).write_text(full,encoding='utf-8',newline='\n')
    return p

def run_goose(src, timeout=1800):
    t0=time.time()
    r=subprocess.run([str(GOOSE), str(src)],capture_output=True,text=True,encoding='utf-8',errors='replace',cwd=str(src.parent),timeout=timeout)
    return {'rc':r.returncode,'seconds':time.time()-t0,'stdout':r.stdout,'stderr':r.stderr}

def parse_stdout(text):
    m={}
    for pat,k in [(r'init_train_loss=([^\s]+) init_train_acc=([^\s]+)','init'),(r'final_train_loss=([^\s]+) final_train_acc=([^\s]+)','train'),(r'final_val_loss=([^\s]+) final_val_acc=([^\s]+)','val'),(r'final_test_loss=([^\s]+) final_test_acc=([^\s]+)','test')]:
        mm=re.search(pat,text)
        if mm: m[k+'_loss']=float(mm.group(1)); m[k+'_acc']=float(mm.group(2))
    mm=re.search(r'grad_clip_count=([0-9]+)',text)
    if mm: m['grad_clip_count']=int(mm.group(1))
    hist=[]
    for line in text.splitlines():
        if line.startswith('step='):
            kv=dict(re.findall(r'(\w+)=([^\s]+)',line))
            try:
                row={}
                for k,v in kv.items():
                    row[k]=int(float(v)) if k in ('step','clip_count') else float(v)
                hist.append(row)
            except: pass
    m['history']=hist
    m['has_ckpt']=('CKPT_BEGIN' in text and 'CKPT_END' in text)
    m['fail_steps']=re.findall(r'FAIL_STEP\s+(\d+)',text)
    return m

def extract_ckpt(stdout, pipeline, cfg, seed, steps):
    params=[]
    for m in re.finditer(r'^p\.\s*(\d+)\s*=\s*([^\s]+)', stdout, flags=re.M):
        params.append((int(m.group(1)), float(m.group(2))))
    params.sort()
    vals=[v for _,v in params]
    return {'format':'stage_d_completion_flat_f64_v1','pipeline':pipeline,'vocab':cfg['vocab'],'seq':cfg['seq'],'d_model':cfg['d_model'],'n_heads':cfg['n_heads'],'d_ff':cfg['d_ff'],'seed':seed,'steps':steps,'n':len(vals),'params':vals}

def build_infer_script(out_goose, cfg, ckpt, prompt_ids):
    parts=[SRC/"tensor/tensor.goose",SRC/"ops/ops.goose",SRC/"ops/backward.goose",SRC/"nn/activations.goose",SRC/"nn/loss.goose",SRC/"model/linear.goose",SRC/"model/embedding.goose",SRC/"model/attention.goose",SRC/"model/model_helpers.goose",SRC/"model/transformer.goose",SRC/"model/transformer_forward.goose",SRC/"model/transformer_backward.goose",SRC/"model/optim_flat.goose"]
    p=assemble(parts, out_goose)
    loader=["fn load_ckpt(p: TFParams&) {"]
    for i,v in enumerate(ckpt['params']):
        loader.append(f"p.buf[{i} as i32]={repr(v)};")
    loader.append("}")
    prompt_push="\n".join([f"tokens.push({x});" for x in prompt_ids])
    main=r'''
fn argmax_logits(c: TFCache&, pos:i64, vocab:i64) -> i64 {
    var bi:i64=0; var bv:f64=-1000000000.0;
    for j in 0..vocab { let lv=c.buf[(c.o_logits+pos*vocab+j) as i32]; if lv>bv { bv=lv; bi=j; } }
    return bi;
}
fn main() {
    let cfg = TFConfig { vocab:__VOCAB__, seq:__SEQ__, d_model:__D_MODEL__, n_heads:__N_HEADS__, d_ff:__D_FF__ };
    var p = tf_init_params(cfg, 42);
    load_ckpt(p);
    var tokens:i64[>..]=[];
__PROMPT__
    let c,ok = tf_forward(tokens, tokens.len as i64, cfg, p);
    print("ok=", ok);
    print("pred=", argmax_logits(c, (tokens.len as i64)-1, __VOCAB__));
    for step in 0..4 {
        let cg,okg = tf_forward(tokens, tokens.len as i64, cfg, p);
        let nx = argmax_logits(cg, (tokens.len as i64)-1, __VOCAB__);
        print("gen.", step, "=", nx);
        tokens.push(nx);
    }
    print("GEN_DONE");
}
'''
    for k,v in {'__VOCAB__':str(cfg['vocab']),'__SEQ__':str(cfg['seq']),'__D_MODEL__':str(cfg['d_model']),'__N_HEADS__':str(cfg['n_heads']),'__D_FF__':str(cfg['d_ff']),'__PROMPT__':prompt_push}.items(): main=main.replace(k,v)
    full=Path(p).read_text(encoding='utf-8')+"\n"+"\n".join(loader)+"\n"+main
    Path(p).write_text(full,encoding='utf-8',newline='\n')
    return p

def main():
    smoke_steps=20
    base_cfg={'d_model':16,'n_heads':2,'d_ff':32,'seq':48,'lr':0.03,'momentum':0.9}
    out={}
    for pipeline in ['nrtf','rtf']:
        train=json.loads((STAGE/f'datasets/{pipeline}_train.json').read_text(encoding='utf-8'))
        val=json.loads((STAGE/f'datasets/{pipeline}_val.json').read_text(encoding='utf-8'))
        test=json.loads((STAGE/f'datasets/{pipeline}_test.json').read_text(encoding='utf-8'))
        cfg=dict(base_cfg); cfg['vocab']=train['vocab_size']
        run_dir=COMP/f'logs/goose/smoke/{pipeline}'
        if run_dir.exists(): shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        src=run_dir/'train.goose'
        build_train_script(src,cfg,42,smoke_steps,train['seqs'],val['seqs'],test['seqs'])
        rec=run_goose(src,timeout=900)
        (run_dir/'stdout.txt').write_text(rec['stdout'],encoding='utf-8',newline='\n')
        (run_dir/'stderr.txt').write_text(rec['stderr'],encoding='utf-8',newline='\n')
        (run_dir/'result.json').write_text(json.dumps({'rc':rec['rc'],'seconds':rec['seconds'],'seed':42,'steps':smoke_steps,'pipeline':pipeline},indent=2),encoding='utf-8',newline='\n')
        parsed=parse_stdout(rec['stdout'])
        ckpt=extract_ckpt(rec['stdout'],pipeline,cfg,42,smoke_steps)
        ckpt_path=run_dir/'ckpt.json'
        ckpt_path.write_text(json.dumps(ckpt),encoding='utf-8',newline='\n')
        prompt=test['seqs'][0][:6]
        infer_src=run_dir/'infer.goose'
        build_infer_script(infer_src,cfg,ckpt,prompt)
        ir=run_goose(infer_src,timeout=300)
        (run_dir/'infer_stdout.txt').write_text(ir['stdout'],encoding='utf-8',newline='\n')
        (run_dir/'infer_stderr.txt').write_text(ir['stderr'],encoding='utf-8',newline='\n')
        out[pipeline]={'train':{'rc':rec['rc'],'seconds':rec['seconds'],'parsed':parsed,'ckpt_n':ckpt['n'],'ckpt_sha256':sha256(ckpt_path)},'infer':{'rc':ir['rc'],'seconds':ir['seconds'],'stdout':[l for l in ir['stdout'].splitlines() if l.startswith(('ok=','pred=','gen.','GEN_DONE'))]}}
        print(json.dumps({pipeline:out[pipeline]['train']['rc'], 'test':parsed.get('test_loss'), 'infer_rc':ir['rc']}))
    (COMP/'results/goose_smoke.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8',newline='\n')
    print('done')

if __name__=='__main__':
    main()
