"""Check paired probes and emit numerical evidence, never an efficacy result."""
import csv,json
import numpy as np
from budget import OUT,HERE,read
from jobs import RUNS,load,summary

def main():
    names=['probe_current','probe_decomposed']
    a,b=[summary(n) for n in names]
    assert a['config']['identity']==b['config']['identity']
    assert a['config']['teacher_sha256']==b['config']['teacher_sha256']
    for x in (a,b):
        assert x['smoke'] and x['steps']==3 and x['config']['deterministic_audit']
        assert x['config']['sample_update'] and not x['nonfinite_fraction']
    logs=[list(map(json.loads,(RUNS/n/'metrics.jsonl').read_text().splitlines())) for n in names]
    out=[]
    for x,y in zip(*logs,strict=True):
        step=x['step'];assert step==y['step'] and x['targets']==y['targets']
        u,v=[np.load(RUNS/n/f'update_{step}.npy').astype(np.float64) for n in names]
        norm=np.linalg.norm
        out.append(dict(step=step,targets=x['targets'],projected_loss=x['loss'],split_loss=y['loss'],
            abs_loss_gap=abs(x['loss']-y['loss']),projected_grad=x['preclip_norm'],split_grad=y['preclip_norm'],
            projected_update=x['update_norm'],split_update=y['update_norm'],sample_coords=u.size,
            sample_relative_l2=norm(u-v)/norm(u),sample_cosine=u@v/(norm(u)*norm(v)),
            projected_gpu=a['config']['gpu'],split_gpu=b['config']['gpu']))
    with (HERE.parent/'qwen_numerical_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');w.writeheader();w.writerows(out)
    print(out)

if __name__=='__main__':main()
