import concurrent.futures as cf
import subprocess
from meter import *

def batch(jobs):
    with cf.ThreadPoolExecutor(max_workers=3) as p:
        futures=[p.submit(run,*job) for job in jobs]
        for v in futures:v.result()

def fitted():
    assert budget.read()['smoke_r1']['status']=='done' and load(OUT/'smoke_r1/summary.json')['smoke']
    batch([('fit_'+t,'fit_teacher.py',['--task',t],h,'train') for t,h in [('samsum',.48),('smol',.62)]])
    choices={}
    for t in ('smol','samsum'):
        path=OUT/('fit_'+t)
        r=load(path/'summary.json')
        assert not r['smoke'] and r['training_docs']==2048 and sha(path/'offset.pt')==r['row_sha256']
        choices[t]=r
    freeze(D/'teacher_gate.json',choices)
    print('FITTED',{k:v['pass_gate'] for k,v in choices.items()},flush=True)

def student(task,method,seed,smoke=False):
    from jobs import args
    name=('probe_' if smoke else 'fixed_')+f'{task}_{method}_{seed}'
    flags=args(name,task,method,seed,144000 if task=='samsum' else 1000000,.25 if method=='kd' else 1.)
    if smoke:flags+=['--smoke-steps',2]
    return (name,'train.py',flags,.15 if smoke else (.92 if task=='samsum' else 2.9),'train')

def smoke_students():
    gates=load(D/'teacher_gate.json')
    # Identical optimizer and loss paths; training prefixes only.
    task=next((t for t in ('samsum','smol') if gates[t]['pass_gate']),None)
    if task is None:return
    jobs=[student(task,m,42,True) for m in (('gate','current','kd') if task=='samsum' else ('gate','current'))]
    batch(jobs)
    for name,*_ in jobs:
        r=load(RUNS/name/'summary.json')
        assert r['smoke'] and r['steps']==2 and r['status']=='COMPLETE' and r['nonfinite_fraction']==0

def lock_students():
    gates=load(D/'teacher_gate.json')
    parent_lock=load(C/'modern_test_lock.json')
    selection={};ckpts={}
    def train_group(jobs):
        batch(jobs)
        for name,*_ in jobs:
            folder=RUNS/name
            r=load(folder/'summary.json')
            assert not r['smoke'] and r['status']=='COMPLETE' and not r['test_evaluated']
            plan=load(folder/'selection.json')
            best=min(plan,key=lambda p:p['dev_nll'])
            assert len(plan)==3 and not plan[0]['step'] and plan[-1]['targets']==r['config']['targets']
            assert best['dev_nll']==r['selected_dev_nll'] and best['step']==r['selected_step']
            assert r['config']['boundary']['gate_sha256']==sha(D/'teacher_gate.json')
            assert r['nonfinite_fraction']==0 and sha(folder/'best.pt')==r['selected_sha256']
            selection[name]=dict(chosen=best,schedule=plan,summary_sha256=sha(folder/'summary.json'))
            ckpts[name+'/best.pt']=r['selected_sha256']
    if gates['samsum']['pass_gate']:
        train_group([student('samsum',mode,s) for s in (42,123,456) for mode in ('kd','gate','current')])
    optional=D/'smol_admission.json'
    if not optional.exists():
        total,left=room()
        freeze(optional,dict(total_remaining=total,training_remaining=left,
            run=gates['smol']['pass_gate'] and left>=5.84 and total>=13.84))
    if load(optional)['run']:train_group([student('smol',m,42) for m in ('gate','current')])
    freeze(D/'student_lock.json',dict(teacher_gate_sha256=sha(D/'teacher_gate.json'),selection=selection,
           manifest_sha256=parent_lock['manifest_sha256'],checkpoints=ckpts,parent_sha256=sha(C/'modern_test_lock.json')))
    print('LOCKED',list(selection),room(),flush=True)

def test_jobs(lock):
    for task in ('samsum','smol'):
        yield (f'teacher_{task}','audit_test.py',['--task',task],1.45,'eval')
    for name in lock['selection']:
        yield ('eval_'+name,'student_test.py',['--run',name],.46,'eval')
    for task in ('samsum','smol'):
        for seed in (42,123,456):
            yield (f'prev_{task}_{seed}','audit_test.py',['--task',task,'--seed',seed],
                   .45 if task=='samsum' else .85,'eval')

def tests():
    lock=load(D/'student_lock.json')
    assert lock['teacher_gate_sha256']==sha(D/'teacher_gate.json')
    assert set(lock['checkpoints'])=={n+'/best.pt' for n in lock['selection']}
    jobs=list(test_jobs(lock))
    batch(jobs)
    rec=budget.read()
    assert all(rec[n]['status']=='done' for n,*_ in jobs) and not any(v['status']=='running' for v in rec.values())
    available,train_left=room()
    assert min(available,train_left)>=0
    freeze(OUT/'finished.json',dict(test_jobs=[j[0] for j in jobs],ledger_sha256=sha(budget.LEDGER),
           lock_sha256=sha(D/'student_lock.json'),hours=19.95-available,training_hours=11.95-train_left))
    print('EVALUATION COMPLETE',room(),flush=True)

def work(action):
    parent()
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=='smoke':run('smoke_r1','fit_teacher.py',['--task','samsum','--smoke'],.16,'train')
        elif action=='fit':fitted()
        elif action=='probe':smoke_students()
        elif action=='train':
            smoke_students()
            lock_students()
        elif action=='all':
            smoke_students()
            lock_students()
            tests()
        elif action=='test':tests()
        else:raise ValueError(action)

if __name__=='__main__':
    if sys.argv[1]=='start':
        with (OUT/'dispatch.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-B','-u',__file__,sys.argv[2]],stdin=subprocess.DEVNULL,
                stdout=f,stderr=f,start_new_session=True,close_fds=True)
        print('PID',p.pid)
    else:work(sys.argv[1])
