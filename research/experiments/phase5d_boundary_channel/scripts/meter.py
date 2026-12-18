"""One Phase 5D coordinator, parent receipts read only. Use 5C's idle/deadline guards."""
import fcntl, hashlib, json, os, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]; D=HERE.parent
C=D.parent/'phase5c_selective_teacher_supervision'
B=D.parent/'phase5b_lightweight_target_correction'
A=D.parent/'phase5_ce_reference_distillation'
OUT=ROOT/'outputs/phase5d'
OLD=ROOT/'outputs/phase5c'
RUNS=OUT/'modern_runs'
sys.path.extend([str(C/'scripts'),str(B/'scripts')])
import budget
budget.HERE=HERE
budget.OUT=OUT
budget.LEDGER=OUT/'ledger.jsonl'

def load(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<23),b''):h.update(chunk)
    return h.hexdigest()

def freeze(path,data):
    if path.exists():
        assert load(path)==data,path
    else:
        with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')

def parent():
    src=OLD/'ledger.jsonl'
    assert sha(src)=='2149daaf188cc960bbf1b4a5aabc53cb3f0cf95ac634570af9a0ccd971402635'
    records={r['job']:r for r in map(json.loads,src.read_text().splitlines())}
    assert len(records)==75 and all(r['status']!='running' for r in records.values())
    assert sum(r['charge'] for r in records.values())/3600<39.78

def room():
    rows=list(budget.read().values())
    return (19.95-sum(r['charge'] for r in rows)/3600,
            11.95-sum(r['charge'] for r in rows if r['category']=='train')/3600)

def run(job,script,arguments,cap,category='eval'):
    end=time.monotonic()+10*3600
    while time.monotonic()<end and not (OUT/'hold').exists():
        parent()
        rows=budget.read()
        if job in rows:
            if rows[job]['status']=='done':return
            raise RuntimeError((job,rows[job]['status']))
        for g in (2,0,1):
            if any(r['status']=='running' and r['gpu']==g for r in rows.values()) or not budget.idle(g):continue
            print(time.time(),'SUBMIT',job,g,cap,'available',room(),flush=True)
            state=budget.launch(g,job,script,arguments,cap,category,limits=(19.95,11.95))
            if state=='done':
                print(time.time(),'DONE',job,'remaining',room(),flush=True);return
            if state!='busy':raise RuntimeError((job,state))
        time.sleep(30)
    raise RuntimeError('held or waited 10 hours: '+job)
