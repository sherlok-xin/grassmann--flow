"""The only change to the frozen KD teacher is one response-end output logit."""
from meter import *
import channel
import train_modern

def attach(teacher,a,digest,config):
    import torch
    gate=load(D/'teacher_gate.json')[a.task]
    assert gate['pass_gate'] and gate['teacher']==digest and gate['source']==sha(HERE/'channel.py')
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
    assert a.name==os.environ['P5C_JOB'] and a.role=='continuation' and a.mode in ('kd','gate','current')
    assert a.seed in (42,123,456) and (a.task=='samsum' or (a.mode!='kd' and a.seed==42))
    assert a.temperature==1 and a.lam==(.25 if a.mode=='kd' else 1.)
    assert not a.legacy_current and a.snapshot_device=='cuda' and not a.sample_update
    assert not (D/'student_lock.json').exists()
    source=OLD/f'modern_runs/{a.task}_gate_{a.seed}/config.json'
    parent_cfg=load(source)
    for k in ('s0_run','teacher_run','targets','eval_targets','data_manifest_sha256',
              'selective_sha256','core_sha256','adapter_loader_sha256','vocabulary'):
        assert config[k]==parent_cfg[k],k
    for k,v in config['identity'].items():
        if a.smoke_steps and k in ('plan_sha256','total_steps','targets','warmup'):continue
        assert v==parent_cfg['identity'][k],k
    path=OUT/f'fit_{a.task}/offset.pt'
    assert sha(path)==gate['row_sha256']
    vec=torch.load(path,map_location='cuda',weights_only=True)
    assert vec.numel()==2049 and torch.isfinite(vec).all()
    channel.install(teacher,vec)
    return dict(gate_sha256=sha(D/'teacher_gate.json'),row_sha256=gate['row_sha256'],
                expected_teacher_dev=gate['dev']['row']['total'],parent=sha(source),
                offset_source_sha256=gate['source'],wrapper_sha256=sha(HERE/'train.py'))

if __name__=='__main__':train_modern.main(boundary=sys.modules[__name__])
