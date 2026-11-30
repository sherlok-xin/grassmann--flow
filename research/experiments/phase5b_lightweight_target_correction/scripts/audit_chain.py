"""One-GPU bounded equivalence/cost chain; no test access or method selection."""
import json, subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent;PHASE=HERE.parent
OUT=ROOT/'outputs/phase5b';LOGS=OUT/'launcher_logs';LOGS.mkdir(exist_ok=True)
def run(name,mode,extra=(),audit=False):
    existing=OUT/'modern_runs'/name/'summary.json'
    if existing.exists():return json.loads(existing.read_text())
    cmd=[sys.executable,'-u',str(HERE/'train_modern.py'),'--gpu','0','--name',name,'--role','continuation','--mode',mode,'--targets','1000000','--lr','5e-6','--lam','1','--seed','42','--s0-run','qwen_s42_S0','--teacher-run','qwen_teacher_s42','--smoke-steps','8' if audit else '16','--max-hours','.35']+list(extra)
    if audit:cmd+=['--audit-equivalence']
    with (LOGS/(name+'.log')).open('a') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    return json.loads((OUT/'modern_runs'/name/'summary.json').read_text())
old=run('audit_old_current8','current',['--legacy-current'],True)
new=run('audit_fast_current8','current',audit=True)
def metrics(name):return [json.loads(l) for l in (OUT/'modern_runs'/name/'metrics.jsonl').read_text().splitlines()]
a,b=metrics('audit_old_current8'),metrics('audit_fast_current8')
keys=['audit_sha256','loss','ce','kd','beta','preclip_norm','update_norm']
checks={k:all(x[k]==y[k] for x,y in zip(a,b)) for k in keys}
report=dict(exact_equivalent=len(a)==len(b)==8 and all(checks.values()),checks=checks,
    old_attention_dropout=old['config']['attention_dropout'],new_attention_dropout=new['config']['attention_dropout'],
    dropout_modules=new['config']['dropout_modules'],old_run=old['config']['name'],new_run=new['config']['name'],
    tested='8 actual paired AdamW updates; hashes concatenate valid logits, per-token losses/beta, full preclip gradients, full updated parameters and CPU/CUDA RNG',
    max_abs_differences={k:max(abs(x[k]-y[k]) for x,y in zip(a,b)) for k in keys if k!='audit_sha256'},
    seed42_reuse_allowed=len(a)==len(b)==8 and all(checks.values()))
(PHASE/'equivalence_audit.json').write_text(json.dumps(report,indent=2)+'\n')
# Cost logging excludes audit hashing, same device and paired data for all modes.
for name,mode,extra in [('cost_ce16','ce',['--cache-gold']),('cost_A16','reference',['--reference-run','cost_ce16']),('cost_current16','current',[]),('cost_old_current16','current',['--legacy-current']),('smoke_atkd16','atkd',[]),('smoke_todi16','todi',[]),('smoke_weighted_ce16','weighted_ce',[])]:run(name,mode,extra)
if not (OUT/'dev_eval_probe/qwen_s42_full_ce_best/summary.json').exists():
    with (LOGS/'dev_evaluation_probe.log').open('w') as f:subprocess.run([sys.executable,'-u',str(HERE/'evaluate_modern.py'),'--gpu','0','--run','qwen_s42_full_ce','--probe','--max-hours','.35'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
(PHASE/'smoke_chain_complete.json').write_text(json.dumps({'complete':True,'equivalence':report,'test_access':False},indent=2)+'\n')
