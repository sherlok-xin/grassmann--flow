"""Paired development diagnostics; run last, never used for selection."""
import argparse, json, os, sys
from budget import HERE, OUT, Budget, idle
from jobs import load, RUNS, SAM_TEACHER

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int);p.add_argument('--max-hours',type=float);a=p.parse_args()
    assert idle(a.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import numpy as np
    import torch
    from peft import LoraConfig,get_peft_model
    from transformers import AutoModelForCausalLM
    sys.path.append(str(HERE.parents[1]/'phase5b_lightweight_target_correction/scripts'))
    from prepare_modern import sha
    from modern_checks import load_adapter_exact
    old=OUT.parent/'phase5/modern_runs';base=HERE.parents[1]/'phase5_ce_reference_distillation'
    assets=load(base/'modern_assets.json')['models'];lock=load(HERE.parent/'modern_test_lock.json')
    def model(size):
        return AutoModelForCausalLM.from_pretrained(HERE.parents[3]/assets[f'Qwen/Qwen3-{size}B-Base']['local_dir'],
            local_files_only=True,torch_dtype=torch.bfloat16 if size=='1.7' else torch.float32,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    def weights(path,expected):
        assert sha(path)==expected
        return torch.load(path,map_location='cpu',weights_only=True)
    with Budget('diagnostics',a.gpu,a.max_hours) as budget, (OUT/'diagnostics.jsonl').open('x') as stream:
        student=model('0.6')
        for task in ('smol','samsum'):
            sm=task=='smol';root=old if sm else RUNS
            teacher_dir=root/('qwen_teacher_s42' if sm else SAM_TEACHER)
            cfg=load(RUNS/f'{task}_gate_42/config.json')
            teacher=get_peft_model(model('1.7'),LoraConfig(**load(teacher_dir/'config.json')['lora']))
            load_adapter_exact(teacher,weights(teacher_dir/'best.pt',cfg['teacher_sha256']));teacher.eval().requires_grad_(False)
            source=base/'modern_data.json' if sm else HERE.parent/'samsum_data.json'
            assert sha(source)==lock['manifest_sha256'][task]
            manifest=load(source);meta=manifest['files']['dev'];data=HERE.parents[3]/meta['path']
            assert sha(data)==meta['sha256']
            with np.load(data) as archive:d={k:torch.tensor(archive[k][:256],device='cuda',dtype=torch.long) for k in archive.files}
            paths={'start':root/('qwen_s42_S0' if sm else 'sam_s0_42')/'s0.pt',
                   'ce':root/('qwen_s42_full_ce' if sm else 'samsum_ce_42')/'best.pt',
                   'current':OUT.parent/'phase5b/modern_runs/current_s42/best.pt' if sm else RUNS/'samsum_current_42/best.pt',
                   'gate':RUNS/f'{task}_gate_42/best.pt'}
            for m,ck in paths.items():
                digest=cfg['identity']['S0_sha256'] if m=='start' else (load(ck.parent/'summary.json')['selected_sha256'] if sm and m!='gate' else lock['checkpoints'][ck.parent.name+'/best.pt'])
                student.load_state_dict(weights(ck,digest),strict=True)
                with torch.inference_mode():
                    for i in range(256):
                        budget.check();y=d['labels'][i,1:];mask=y!=-100;gold=y[mask,None]
                        def split(net):
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                z=net(input_ids=d['input_ids'][i:i+1],attention_mask=d['attention_mask'][i:i+1],use_cache=False).logits
                            z=z[0,:-1][mask].float()
                            rank=int((z[-1]>z[-1,gold[-1,0]]).sum())+1
                            first=int(z[-1].argmax()==gold[-1,0])
                            return z.log_softmax(-1).gather(1,gold).flatten(),z.scatter(1,gold,-torch.inf).softmax(-1),rank,first
                        assert int(gold[-1,0])==manifest['response_end_token_id'] and len(gold)>1
                        a0,s,rank,first=split(student);b0,t,trank,tfirst=split(teacher);off=a0>b0
                        a1,b1=a0.exp(),b0.exp();dist=(s-t).abs().sum(-1)
                        slope=off*(1-a1).square()*(s*(s-t)).sum(-1)
                        vals=[off.float(),a1-b1,off*(1-a1),off*(1-b1),off*(1-a1)*dist,off*(1-b1)*dist,
                              slope,(slope<0).float(),(slope>0).float()]
                        names=['off','gap','weight','teacher_weight','l1','keep_l1','slope','negative','positive']
                        row={k:float(v.sum()) for k,v in zip(names,vals)}
                        for prefix,lp,rnk,top in [('',a0,rank,first),('teacher_',b0,trank,tfirst)]:
                            row.update({prefix+'content':-float(lp[:-1].sum()),prefix+'end':-float(lp[-1]),
                                        prefix+'rank':rnk,prefix+'top':top})
                        print(json.dumps(dict(task=task,method=m,doc=i,n=len(gold),**row),allow_nan=False),file=stream)
            del teacher

if __name__=='__main__':main()
