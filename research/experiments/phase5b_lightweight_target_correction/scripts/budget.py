"""Phase 5B isolated, locked wall-GPU budget. Includes failures and evaluations."""
import fcntl
import json
import os
import signal
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
class Budget:
    def __init__(self,name,gpu,maximum_hours):
        self.name,self.gpu,self.maximum=name,gpu,maximum_hours
        self.root=ROOT/'outputs/phase5b'
    def edit(self,fn):
        with (self.root/'accounting.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path=self.root/'accounting.json';data=json.loads(path.read_text());fn(data)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
    def __enter__(self):
        self.start=time.monotonic()
        def reserve(d):
            if self.name in d['runs']:raise ValueError('duplicate Phase 5B identifier')
            used=sum(x.get('gpu_hours',x['reservation']) for x in d['runs'].values())
            # All training/smokes leave the measured 5 GPUh for final evaluation. Never borrow it.
            reserve=0 if self.name.startswith('eval_') else d['evaluation_reserve']
            if used+self.maximum+reserve>39.8:raise RuntimeError('Phase 5B budget/reserve exhausted')
            d['runs'][self.name]=dict(status='RUNNING',reservation=self.maximum,gpu=self.gpu,pid=os.getpid(),started_unix=time.time())
        self.edit(reserve)
        def timeout(sig,frame):raise TimeoutError('Phase 5B hard per-run wall deadline')
        self.previous=signal.signal(signal.SIGALRM,timeout)
        signal.setitimer(signal.ITIMER_REAL,self.maximum*3600)
        return self
    def check(self):
        if time.monotonic()-self.start>self.maximum*3600:raise TimeoutError('Phase 5B reservation exhausted')
    def __exit__(self,typ,value,tb):
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,self.previous)
        def finish(d):d['runs'][self.name].update(status='COMPLETE' if typ is None else 'FAILED',gpu_hours=(time.monotonic()-self.start)/3600,finished_unix=time.time(),error=None if value is None else repr(value))
        self.edit(finish)
