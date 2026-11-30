"""Logging-only equivalence and matched-GPU cost validation, before core training."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent;PHASE=HERE.parent;OUT=ROOT/'outputs/phase5b';LOGS=OUT/'launcher_logs'
while not (PHASE/'smoke_chain_complete.json').exists():time.sleep(20)
def run(name,mode,device='cuda',extra=(),audit=False):
    cmd=[sys.executable,'-u',str(HERE/'train_modern.py'),'--gpu','0','--name',name,'--role','continuation','--mode',mode,'--targets','1000000','--lr','5e-6','--lam','1','--seed','42','--s0-run','qwen_s42_S0','--teacher-run','qwen_teacher_s42','--smoke-steps','8' if audit else '16','--max-hours','.4','--snapshot-device',device]+list(extra)
    if audit:cmd+=['--audit-equivalence','--deterministic-audit']
    with (LOGS/(name+'.log')).open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    return json.loads((OUT/'modern_runs'/name/'summary.json').read_text())
a=run('logging_audit_cpu8','current','cpu',audit=True);b=run('logging_audit_cuda8','current',audit=True)
def metrics(name):return [json.loads(l) for l in (OUT/'modern_runs'/name/'metrics.jsonl').read_text().splitlines()]
x,y=metrics('logging_audit_cpu8'),metrics('logging_audit_cuda8');keys=['audit_sha256','loss','ce','kd','beta','preclip_norm','update_norm']
checks={k:all(a[k]==b[k] for a,b in zip(x,y)) for k in keys};passed=len(x)==len(y)==8 and all(checks.values())
report=dict(passed=passed,checks=checks,scope='CPU vs CUDA read-only parameter snapshots; 8 exact real AdamW updates with deterministic math SDPA to isolate logging from known nondeterministic SDPA backward. Formal runs retain original automatic SDPA selection.',frequency='every step unchanged',rng_hashed=True,cuda_snapshot_peak_GiB=b['peak_memory_GiB'])
(PHASE/'logging_equivalence_audit.json').write_text(json.dumps(report,indent=2)+'\n')
if not passed:raise RuntimeError('Logging equivalence failed; do not release formal training')
for name,mode,extra in [('cost_gpu_ce16','ce',['--cache-gold']),('cost_gpu_A16','reference',['--reference-run','cost_gpu_ce16']),('cost_gpu_current16','current',[]),('cost_gpu_old_current16','current',['--legacy-current']),('smoke_gpu_atkd16','atkd',[]),('smoke_gpu_todi16','todi',[]),('smoke_gpu_weighted_ce16','weighted_ce',[])]:run(name,mode,extra=extra)
(PHASE/'logging_smoke_complete.json').write_text(json.dumps(dict(complete=True,formal_snapshot_device='cuda',test_access=False),indent=2)+'\n')
