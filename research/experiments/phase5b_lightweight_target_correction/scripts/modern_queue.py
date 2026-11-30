"""Finite Phase 5B dispatcher: idle GPUs only, dev-only selection, then locked test.

No Git operations on the server. Compact exports are handled after this queue.
"""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent;PHASE=HERE.parent
OUT=ROOT/'outputs/phase5b';RUNS=OUT/'modern_runs';OLD=ROOT/'outputs/phase5/modern_runs';LOGS=OUT/'launcher_logs'
from prepare_modern import sha

def write(name,data):
    p=PHASE/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)
def available():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    return [int(x[0]) for line in lines if (x:=line.split(', ')) and int(x[0]) in [0,1,2] and int(x[1])<=256 and int(x[2])<65]
def budget_remaining():
    d=json.loads((OUT/'accounting.json').read_text())
    return 39.8-sum(r.get('gpu_hours',r['reservation']) for r in d['runs'].values())
def spec(name,mode,seed=42,lam=1.,targets=1000000):return dict(name=name,mode=mode,seed=seed,lam=lam,targets=targets)
def summary(j):return json.loads((RUNS/j['name']/'summary.json').read_text())
def batch(jobs,evaluation=False):
    pending=list(jobs);active={};finished=[]
    while pending or active:
        for gpu,(proc,f,j,start) in list(active.items()):
            status=proc.poll()
            if status is not None:
                f.close();del active[gpu]
                if status:raise RuntimeError(f"Failed job {j}; retained artifacts, exit {status}; no automatic retries/tuning")
                finished.append(j)
        if pending:
            free=[g for g in available() if g not in active]
            for gpu in free:
                if not pending:break
                j=pending[0]
                reservation=eval_limit if evaluation else (1.7 if j['targets']==250000 else 4.8)
                # Existing live jobs may not have entered their ledger yet; count local reservations too.
                ledger=json.loads((OUT/'accounting.json').read_text())
                not_entered=sum(x[2]['_reservation'] for x in active.values() if x[2]['_ledger_name'] not in ledger['runs'])
                reserve=0 if evaluation else 5.
                if budget_remaining()-not_entered<reservation+reserve:
                    if not active:raise RuntimeError('Fixed core cannot fit remaining budget and evaluation reserve; stop without reducing protocol')
                    break
                pending.pop(0);name=j['name'];j['_reservation']=reservation
                if evaluation:
                    j['_ledger_name']='eval_'+name+'_best'
                    cmd=[sys.executable,'-u',str(HERE/'evaluate_modern.py'),'--gpu',str(gpu),'--run',name,'--max-hours',str(reservation)]
                else:
                    j['_ledger_name']=name
                    cmd=[sys.executable,'-u',str(HERE/'train_modern.py'),'--gpu',str(gpu),'--name',name,'--role','continuation','--mode',j['mode'],'--seed',str(j['seed']),'--targets',str(j['targets']),'--lr','5e-6','--lam',str(j['lam']),'--s0-run',f"qwen_s{j['seed']}_S0",'--teacher-run','qwen_teacher_s42','--max-hours',str(reservation),'--snapshot-device','cuda']
                f=(LOGS/(('eval_' if evaluation else '')+name+'.log')).open('w')
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                active[gpu]=(proc,f,j,time.time())
                # Give the process time to enter its atomic ledger; local reservations cover this gap.
                time.sleep(2)
        write('queue_status.json',dict(stage='evaluation' if evaluation else 'training',pending=pending,running=[dict(gpu=g,pid=p.pid,job=j,started=start) for g,(p,f,j,start) in active.items()],finished=finished,budget_remaining_including_reservations=budget_remaining(),updated_unix=time.time()))
        if pending or active:time.sleep(30)
    return finished

def main():
    global eval_limit
    # Do not start full jobs until all numerical/cost/memory smokes finish.
    complete=PHASE/'logging_smoke_complete.json'
    while not complete.exists():time.sleep(30)
    if json.loads((PHASE/'core_test_results.json').read_text())['status']!='PASS':raise RuntimeError('core tests failed')
    eq=json.loads((PHASE/'equivalence_audit.json').read_text())
    probe=json.loads((OUT/'dev_eval_probe/qwen_s42_full_ce_best/summary.json').read_text())
    predicted=(probe['nll_seconds']/probe['test_documents']*3322+probe['generation_seconds']/probe['generation_documents']*512+(probe['wall_seconds']-probe['nll_seconds']-probe['generation_seconds']))/3600
    # Throughput-based bound, never endpoint metrics. Measured pre-formal reserve is 5h.
    eval_limit=max(.6,min(1.0,predicted*1.6+.08))
    if predicted*1.3*16>5:raise RuntimeError('Measured final-evaluation cost exceeds reserved budget; no core launch')
    names=['cost_gpu_ce16','cost_gpu_A16','cost_gpu_current16','cost_gpu_old_current16','smoke_gpu_atkd16','smoke_gpu_todi16','smoke_gpu_weighted_ce16']
    costs=[]
    for name in names:
        s=json.loads((RUNS/name/'summary.json').read_text());ms=[json.loads(l) for l in (RUNS/name/'metrics.jsonl').read_text().splitlines()]
        rows=ms[len(ms)//2:]
        costs.append(dict(name=name,gpu=0,mode=s['config']['mode'],rate=s['steady_response_targets_per_second'],peak_memory_GiB=s['peak_memory_GiB'],step_seconds=sum(r['update_seconds'] for r in rows)/len(rows),parameter_snapshot_seconds=sum(r['parameter_snapshot_seconds'] for r in rows)/len(rows),update_norm_seconds=sum(r['update_norm_seconds'] for r in rows)/len(rows),allocated_gpu_hours=s['gpu_hours']))
    write('resource_gate.json',dict(evaluation_probe=probe,estimated_gpu_hours_per_evaluation=predicted,per_eval_reservation=eval_limit,evaluation_reserve=5,costs=costs,seed42_reuse=eq['seed42_reuse_allowed'],optional_teacher='deferred: core and final evaluation take precedence; no resources allocated',test_access=False))
    screens=[spec(f'screen_{m}_l{lam}',m,lam=lam,targets=250000) for m in ['atkd','todi'] for lam in [.25,1.]]
    core=[spec(f'current_s{s}','current',seed=s) for s in [123,456]]+[spec('weighted_ce_s42','weighted_ce')]
    if not eq['seed42_reuse_allowed']:core.insert(0,spec('current_s42','current'))
    # Screens first, then other core jobs; all use independent paired S0 without waiting for each other.
    batch(screens+core)
    selection=min([summary(j) for j in screens],key=lambda r:(r['final_dev_nll'],r['config']['lam'],r['config']['mode']))
    w=selection['config']
    write('literature_selection.json',dict(method=w['mode'],lam=w['lam'],temperature=1,rule='minimum final 250k-target dev NLL, ties lambda then method',screens=[dict(name=j['name'],final_dev_nll=summary(j)['final_dev_nll']) for j in screens],test_access=False))
    literature=[spec(f'literature_s{s}',w['mode'],seed=s,lam=w['lam']) for s in [42,123,456]]
    batch(literature)
    chosen=[]
    for seed in [42,123,456]:
        for method,name in [('ce',f'qwen_s{seed}_full_ce'),('kd',f'qwen_s{seed}_full_kd'),('A',f'qwen_s{seed}_full_reference'),('current','qwen_s42_ablation_current' if seed==42 and eq['seed42_reuse_allowed'] else f'current_s{seed}'),('literature',f'literature_s{seed}')]:chosen.append(dict(name=name,method=method,seed=seed))
    chosen.append(dict(name='weighted_ce_s42',method='weighted_ce',seed=42))
    checkpoints={};sources={}
    for j in chosen:
        r=RUNS/j['name'] if (RUNS/j['name']).exists() else OLD/j['name'];s=json.loads((r/'summary.json').read_text())
        if s['status']!='COMPLETE' or s['smoke']:raise RuntimeError('Incomplete/smoke endpoint')
        if s['config']['targets']!=1000000 or s['config']['seed']!=j['seed']:raise RuntimeError('Endpoint protocol mismatch')
        checkpoints[j['name']+'/best.pt']=sha(r/'best.pt');sources[j['name']]=str(r.relative_to(ROOT))
        if checkpoints[j['name']+'/best.pt']!=s['selected_sha256']:raise RuntimeError('Checkpoint changed after selection')
        j['selected_dev_nll']=s['selected_dev_nll'];j['selected_step']=s['selected_step']
    write('modern_test_lock.json',dict(checkpoints=checkpoints,sources=sources,endpoints=chosen,selection_complete=True,protocol_sha256=sha(PHASE/'PROTOCOL.json'),test_access_before_lock=False,created_unix=time.time()))
    write('training_complete.json',dict(complete=True,test_complete=False,teacher_extension='SKIPPED_CORE_AND_EVALUATION_PRIORITY',remaining_gpu_hours=budget_remaining()))
    batch(chosen,evaluation=True)
    subprocess.run([sys.executable,str(HERE/'summarize.py')],cwd=ROOT,check=True)
    write('DONE.json',dict(status='COMPLETE',remaining_gpu_hours=budget_remaining(),no_phase6=True,git_publication='local watcher only',finished_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as e:
        write('STOPPED.json',dict(status='INCOMPLETE',error=repr(e),time=time.time(),no_automatic_retry=True))
        raise
