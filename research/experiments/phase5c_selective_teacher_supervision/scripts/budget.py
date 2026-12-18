"""One conservative aggregate GPU ledger. Reserve before process start; charge failures."""
import contextlib, fcntl, json, os, pathlib, subprocess, sys, time
HERE=pathlib.Path(__file__).resolve().parent
OUT=HERE.parents[3]/'outputs/phase5c'
LEDGER=OUT/'ledger.jsonl'

def read():
    if not LEDGER.exists():return {}
    return {j['job']:j for j in map(json.loads,LEDGER.read_text().splitlines())}

@contextlib.contextmanager
def locked():
    with (OUT/'budget.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def record(r):
    with LEDGER.open('a') as f:
        f.write(json.dumps(r)+'\n'); f.flush(); os.fsync(f.fileno())

def idle(gpu):
    def query(s):
        return subprocess.check_output(['nvidia-smi',s,'--format=csv,noheader,nounits'],text=True,timeout=12).strip().splitlines()
    rows=query('--query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw')
    apps=query('--query-compute-apps=gpu_uuid')
    for row in rows:
        i,uuid,mem,util,temp,watts=map(str.strip,row.split(','))
        if int(i)==gpu:return uuid not in apps and int(mem)<=256 and int(util)<=3 and int(temp)<65 and float(watts)<80
    return False

class Budget:
    def __init__(self,name,gpu,hours):
        self.job=os.environ['P5C_JOB'];self.deadline=float(os.environ['P5C_STOP'])
        r=read()[self.job]
        assert r['status']=='running' and r['gpu']==gpu and self.deadline<=r['deadline']
    def check(self):
        if time.time()>self.deadline-8:raise TimeoutError('reserved cap reached')
    def __enter__(self):self.check();return self
    def __exit__(self,*exc):return False

def launch(gpu,job,script,args,hours,category='train',*,limits=None):
    if category not in ('train','eval','timing'):raise ValueError(category)
    assert '/' not in job and hours>0
    with locked():
        jobs=read()
        if job in jobs:raise FileExistsError(job)
        if any(x['gpu']==gpu and x['status']=='running' for x in jobs.values()) or not idle(gpu):return 'busy'
        reserve=round(hours*3600)+30
        charged=sum(x['charge'] for x in jobs.values())
        train=sum(x['charge'] for x in jobs.values() if x['category']=='train')
        if limits is not None:
            if charged+reserve>limits[0]*3600 or (category=='train' and train+reserve>limits[1]*3600):
                return 'budget'
        if os.environ.get('P5C_FOLLOWUP')=='1' and charged+reserve>41.92*3600:return 'budget'
        if charged+reserve>59.95*3600 or (category=='train' and train+reserve>51.95*3600):return 'budget'
        cmd=[sys.executable,'-u',str(HERE/script),'--gpu',str(gpu),'--max-hours',str(hours),*map(str,args)]
        start=time.time();deadline=start+reserve-30
        row=dict(job=job,gpu=gpu,status='running',start=start,deadline=deadline,charge=reserve,category=category,command=cmd)
        record(row)
    log=OUT/'logs';log.mkdir(exist_ok=True)
    code=-1
    try:
        with (log/(job+'.log')).open('x') as f:
            env=dict(os.environ,P5C_STOP=str(deadline),P5C_JOB=job,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                     PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.time()))
            code=p.returncode
    except subprocess.TimeoutExpired:code=-9
    finally:
        stop=time.time()
        with locked():record(dict(row,end=stop,charge=stop-start+1,returncode=code,status='done' if code==0 else 'failed'))
    return 'done' if code==0 else 'failed'

if __name__=='__main__':
    x=read();print(json.dumps({j:[v['status'],v['gpu'],round(v['charge']/3600,4)] for j,v in x.items()}))
