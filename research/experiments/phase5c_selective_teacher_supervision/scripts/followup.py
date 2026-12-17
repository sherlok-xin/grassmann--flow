"""Run only the post-lock work order. No retries, no replacement of historical failures."""
import concurrent.futures as cf
import fcntl, os, subprocess, sys, time
from budget import HERE, OUT, launch, idle, read
from jobs import load, summary, args, freeze, RUNS

PAIR = ['teacher123_'+mode+'_42' for mode in ('current','gate')]
ORIGINAL_LOCK = '78f5812513ea3254489c85008c0d75922fa6f285f5dadc09db80a7e69c64cb87'
TEACHER = 'd356f7390ecf55a2bbd29059955dc4983d437e63b62f8fcc68ff8cf038baeb48'

def filehash(path):
    import hashlib
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def spec(name):
    if name.startswith(('teacher123_', 'probe123_')):
        mode = name.split('_')[1]
        opts=args(name,'smol',mode,42,1000000,1)
        opts[opts.index('--teacher-run')+1]='qwen_teacher_s123'
        probe=name.startswith('probe')
        if probe:opts+=['--smoke-steps',2]
        return (name,'train_modern.py',opts,.15 if probe else 2.85,'train')
    if name=='diagnostics':return name,'diagnostics.py',[],.40,'eval'
    if name=='teacher_stop_probe':return name,'stop_probe.py',[],.20,'eval'
    if name=='eval_sam_teacher_r1_resume':
        return name,'evaluate_modern.py',['--run','sam_teacher_r1','--resume-teacher'],1.08,'eval'
    if name.startswith('eval_') and name[5:] in PAIR:
        return name,'evaluate_modern.py',['--run',name[5:]],.38,'eval'
    raise ValueError(name)

def lock_pair():
    original=summary('smol_gate_42')['config']['identity']
    rows={};checks={}
    for n in PAIR:
        p=summary(n);c=p['config']
        assert p['status']=='COMPLETE' and not (p['smoke'] or p['test_evaluated'] or p['nonfinite_fraction'])
        assert c['identity']==original and c['teacher_sha256']==TEACHER
        assert c['mode']==n.split('_')[1] and c['lam']==c['temperature']==1
        sel=load(RUNS/n/'selection.json')
        assert len(sel)==3 and sel[0]['step']==0 and sel[1]['targets']>=500000 and sel[2]['targets']==1000000
        pick=min(sel,key=lambda a:a['dev_nll'])
        assert (pick['step'],pick['dev_nll'])==(p['selected_step'],p['selected_dev_nll'])
        assert filehash(RUNS/n/'best.pt')==p['selected_sha256']
        rows[n+'/best.pt']=p['selected_sha256']
        checks[n]=dict(task='smol',mode=c['mode'],seed=42,lam=1.,step=pick['step'],dev_nll=pick['dev_nll'])
    parent=load(HERE.parent/'modern_test_lock.json')
    return freeze('teacher123_test_lock.json',dict(checkpoints=rows,selection=checks,teacher_sha256=TEACHER,
        manifest_sha256=parent['manifest_sha256'],parent_sha256=ORIGINAL_LOCK,
        prior_test_exposed=True,test_used_for_selection=False))

def workflow(action):
    os.environ['P5C_FOLLOWUP']='1'
    assert filehash(HERE.parent/'modern_test_lock.json')==ORIGINAL_LOCK
    assert filehash(OUT.parent/'phase5/modern_runs/qwen_teacher_s123/best.pt')==TEACHER
    names=[n.replace('teacher123','probe123') for n in PAIR]
    with (OUT/('teacher_followup.lock' if action=='teacher' else 'followup.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def run(name):
            until=time.monotonic()+12*3600
            while time.monotonic()<until and not (OUT/'hold_followup').exists():
                rec=read()
                if name in rec:
                    if rec[name]['status']=='done':return
                    raise RuntimeError('prior receipt: '+name)
                for gpu in (2,1,0):
                    if any(r['status']=='running' and r['gpu']==gpu for r in rec.values()):continue
                    if not idle(gpu):continue
                    status=launch(gpu,*spec(name))
                    if status=='busy':continue
                    print(time.time(),gpu,name,status,flush=True)
                    if status!='done':raise RuntimeError((name,status))
                    return
                time.sleep(15)
            raise RuntimeError('hold or timeout')
        with cf.ThreadPoolExecutor(max_workers=3) as pool:
            if action=='smoke':list(pool.map(run,names))
            for n in names:
                q=summary(n)
                assert read()[n]['status']=='done' and q['smoke'] and q['steps']==2 and not q['nonfinite_fraction']
                assert q['config']['teacher_sha256']==TEACHER and q['config']['mode']==n.split('_')[1]
            if action=='smoke':return
            if action in ('train','pair'):
                list(pool.map(run,PAIR))
                lock_pair()
                if action=='pair':list(pool.map(run,['eval_'+n for n in PAIR]))
                return
            if action=='evaluate':
                assert all(read()[n]['status']=='done' for n in PAIR)
                lock_pair();list(pool.map(run,['eval_'+n for n in PAIR]));return
            if action=='teacher':
                run('teacher_stop_probe');run('eval_sam_teacher_r1_resume');run('diagnostics');return
            if action=='complete':
                def secondary():
                    list(pool_for_pair.map(run,PAIR))
                    lock_pair()
                    list(pool_for_pair.map(run,['eval_'+n for n in PAIR]))
                with cf.ThreadPoolExecutor(max_workers=2) as pool_for_pair:
                    future=pool.submit(secondary)
                    run('teacher_stop_probe');run('eval_sam_teacher_r1_resume');run('diagnostics')
                    future.result()
                print('FOLLOWUP COMPLETE',flush=True);return
            raise ValueError(action)

if __name__=='__main__':
    if sys.argv[1]=='start':
        with (OUT/'followup.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-B','-u',__file__,sys.argv[2]],stdin=subprocess.DEVNULL,
                stdout=f,stderr=f,close_fds=True,start_new_session=True)
        print('PID',proc.pid)
    else:workflow(sys.argv[1])
