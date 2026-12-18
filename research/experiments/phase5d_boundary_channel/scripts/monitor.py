"""Bounded, read-only hourly snapshots of the local NFS GPU receipts. No job control."""
from pathlib import Path
import datetime, json, time, fcntl

BASE=Path(__file__).resolve().parents[4]/'outputs'
OUT=BASE/'phase5d'
def snapshot():
    jobs={}
    for phase in ('phase5c','phase5d'):
        p=BASE/phase/'ledger.jsonl'
        if not p.exists():continue
        for line in p.read_text().splitlines():
            r=json.loads(line);jobs[phase,r['job']]=r
    active={}
    for (phase,k),r in jobs.items():
        if r['status']!='running':continue
        path=BASE/phase/'modern_runs'/k/'metrics.jsonl'
        msg=dict(gpu=r['gpu'],deadline_epoch=r['deadline'])
        if path.is_file():
            rows=path.read_text().splitlines()
            if rows:
                row=json.loads(rows[-1])
                msg.update({s:row.get(s) for s in ('step','targets','nonfinite','elapsed_seconds')})
        active[k]=msg
    return dict(at=datetime.datetime.now().astimezone().isoformat(),
                used_gpu_h=sum(j['charge'] for j in jobs.values() if 'end' in j)/3600,
                reserved_gpu_h=sum(j['charge'] for j in jobs.values() if 'end' not in j)/3600,
                done=sum(j['status']=='done' for j in jobs.values()),active=active,
                failed=[k for (p,k),j in jobs.items() if j['status']=='failed'],
                final=(OUT/'finished.json').exists())

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'hourly.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(25):
            try:record=snapshot()
            except (OSError,ValueError) as e:record=dict(at=time.time(),error=str(e))
            print(json.dumps(record),file=f,flush=True)
            if record.get('final') or (OUT/'hold_monitor').exists():break
            end=time.monotonic()+3600
            while time.monotonic()<end:
                if (OUT/'finished.json').exists() or (OUT/'hold_monitor').exists():break
                time.sleep(min(45,max(0,end-time.monotonic())))
