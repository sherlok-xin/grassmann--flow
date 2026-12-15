"""Single coordinator on 197. Child allocation limited by the cross-process ledger."""
import concurrent.futures as cf
import fcntl,json,os,subprocess,sys,time,traceback
from budget import OUT,HERE,launch,read,idle

def start():
    log=OUT/'dispatch.log'
    with log.open('a') as f:
        p=subprocess.Popen([sys.executable,'-u',__file__,'worker'],stdin=subprocess.DEVNULL,
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    print(p.pid)

def worker():
    import jobs
    from importlib import reload
    guard=(OUT/'healthy_dispatch.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('START',time.time(),os.getpid(),flush=True)
    pool=cf.ThreadPoolExecutor(max_workers=3);live={};unavailable=set()
    while True:
        for g,f in list(live.items()):
            if not f.done():continue
            result=f.result();print('END',time.time(),g,result,flush=True);del live[g]
            if result=='budget':unavailable.add(f.job)
            if result in ('done','failed'):unavailable.clear()
        if (OUT/'hold_healthy').exists():
            if not live:break
            time.sleep(15);continue
        reload(jobs);receipts=read()
        plan=list(jobs.queue() if hasattr(jobs,'queue') else jobs.initial())
        inuse={r['gpu'] for r in receipts.values() if r['status']=='running'}
        pending=[j for j in plan if j[0] not in receipts and j[0] not in unavailable]
        if not pending and not live and not inuse:
            if unavailable:print('HELD FOR CAP:',sorted(unavailable),flush=True)
            print('DRAINED',time.time(),flush=True);break
        for gpu in (0,2,1):
            if gpu in live or gpu in inuse or not pending:continue
            if not idle(gpu):continue
            spec=pending.pop(0);name,hours,argv=spec[:3]
            script,category=spec[3:] if len(spec)>3 else ('train_modern.py','train')
            print('SUBMIT',time.time(),gpu,name,hours,flush=True)
            live[gpu]=pool.submit(launch,gpu,name,script,argv,hours,category)
            live[gpu].job=name
            time.sleep(2)
        time.sleep(15)

if __name__=='__main__':
    if sys.argv[1]=='start':start()
    elif sys.argv[1]=='worker':worker()
    else:raise ValueError('start or worker')
