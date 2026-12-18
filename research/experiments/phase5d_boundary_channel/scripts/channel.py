"""Fixed-teacher response-boundary intervention. FP32 offset; all other logits untouched."""
from meter import *
import argparse
import numpy as np

E=151645
NATIVE=151643

def setup(gpu):
    assert budget.idle(gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(20261218)
    torch.backends.cuda.matmul.allow_tf32=False
    return torch

def split(task,part):
    assert task in ('samsum','smol')
    path=A/'modern_data.json' if task=='smol' else C/'samsum_data.json'
    assert sha(path)==load(C/'modern_test_lock.json')['manifest_sha256'][task]
    meta=load(path);assert meta['response_end_token_id']==E
    if part=='test':assert (D/'student_lock.json').is_file()
    desc=meta['files'][part]
    for key,h in [('path','sha256'),('records_path','records_sha256')]:
        assert sha(ROOT/desc[key])==desc[h]
    with np.load(ROOT/desc['path']) as f:d={k:f[k] for k in f.files}
    docs=list(map(json.loads,(ROOT/desc['records_path']).read_text().splitlines()))
    assert len(docs)==desc['examples']==d['labels'].shape[0]
    labels=d['labels'];lengths=d['attention_mask'].sum(1).astype(int)
    assert (labels[np.arange(len(docs)),lengths-1]==E).all()
    assert ((labels==E).sum(1)==1).all() and np.array_equal(labels!=-100,
        (np.arange(labels.shape[1])[None,:]>=np.array([r['prompt_length'] for r in docs])[:,None]) & (d['attention_mask']!=0))
    return d,docs,desc['sha256']

def base_path(size):
    return ROOT/load(A/'modern_assets.json')['models'][f'Qwen/Qwen3-{size}B-Base']['local_dir']

def teacher(task):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model
    from modern_checks import load_adapter_exact
    path=(ROOT/'outputs/phase5/modern_runs/qwen_teacher_s42' if task=='smol' else OLD/'modern_runs/sam_teacher_r1')
    p=path/'best.pt'
    digest=sha(p)
    assert digest==load(OLD/f'modern_runs/{task}_gate_42/config.json')['teacher_sha256']
    model=AutoModelForCausalLM.from_pretrained(base_path('1.7'),torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True).cuda()
    net=get_peft_model(model,LoraConfig(**load(path/'config.json')['lora']))
    adapter=torch.load(p,map_location='cpu',weights_only=True)
    assert all('lora_' in key and 'lm_head' not in key and 'embed_tokens' not in key for key in adapter)
    load_adapter_exact(net,adapter);net.eval().requires_grad_(False)
    head=net.get_output_embeddings()
    assert head.weight.data_ptr()==net.get_input_embeddings().weight.data_ptr() and head.bias is None
    audit=next(r for r in load(D/'head_audit.json') if r['width']==2048)
    assert torch.equal(head.weight[E],head.weight[E-1])
    found=[]
    for i,chunk in enumerate(head.weight.split(4096)):
        found.extend((i*4096+torch.where((chunk==head.weight[E]).all(1))[0]).tolist())
    assert found==audit['alias_ids']
    return net,digest

def apply_offset(hid,vec):
    import torch
    with torch.autocast('cuda',enabled=False):
        return (hid.float()@vec[:-1])+vec[-1]

def install(model,vec):
    def hook(module,args,logits):
        z=logits.float()
        z[...,E]+=apply_offset(args[0],vec)
        return z
    return model.get_output_embeddings().register_forward_hook(hook)

def fit(X,margin,y):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    assert X.ndim==2 and X.size(0)==y.numel() and torch.isfinite(X).all()
    scale=X.square().sum(1).mean().sqrt();X=X/scale
    lo,hi=-80.,80.
    for _ in range(42):
        mid=(lo+hi)/2
        if torch.sigmoid(margin+mid).sum().item()<y.sum().item():lo=mid
        else:hi=mid
    intercept=(lo+hi)/2
    v=torch.zeros(X.shape[1]+1,device=X.device)
    v[-1]=intercept;v.requires_grad_()
    opt=torch.optim.LBFGS([v],max_iter=100,history_size=12,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        val=bce(margin+X@v[:-1]+v[-1],y)+.5e-5*v[:-1].square().sum()
        assert torch.isfinite(val)
        val.backward();return val
    opt.step(closure)
    loss=float(closure().detach());s=float(bce(margin+intercept,y))
    assert loss<=s+1e-6 and torch.isfinite(v).all()
    w=v.detach().clone();w[:-1]/=scale
    return w,dict(scalar=intercept,original_loss=float(bce(margin,y)),bias_loss=s,penalized_loss=loss,
        grad_max=float(v.grad.abs().max()),iterations=opt.state[v]['n_iter'],feature_rms=float(scale))

def collect(model,d,n,guard,save_hidden):
    import torch
    xs=[];ms=[];ys=[];pos=[];ls=[];peak=[];gaps=[]
    buf=[]
    handle=model.get_output_embeddings().register_forward_pre_hook(lambda m,args:buf.append(args[0]))
    try:
        with torch.no_grad():
            for i in range(n):
                guard.check()
                x,att,y=[torch.as_tensor(d[k][i:i+1],device='cuda',dtype=torch.long)
                         for k in ('input_ids','attention_mask','labels')]
                buf.clear()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=model(input_ids=x,attention_mask=att,use_cache=False).logits
                gold=y[0,1:];ok=gold!=-100;gold=gold[ok]
                assert len(buf)==1
                h=buf.pop()[0,:-1][ok].float();z=z[0,:-1][ok].float()
                if i==0 and save_hidden:assert torch.equal(z[:,E],z[:,E-1])
                end=z[:,E].clone();nat=z[:,NATIVE].clone()
                orig=z.logsumexp(-1)-z.gather(1,gold[:,None]).flatten()
                z[:,E]=-torch.inf;others=z.logsumexp(-1)
                ms.append(end-others);ys.append((gold==E).float());ls.append(orig)
                peak.append(z.max(1).values-others)
                z[:,NATIVE]=-torch.inf
                swap_other=torch.logaddexp(z.logsumexp(-1),end)
                swap_delta=torch.where(gold==E,end-nat,torch.where(gold==NATIVE,nat-end,0.))
                gaps.append(torch.stack((nat-swap_other,torch.maximum(z.max(1).values,end)-swap_other,swap_delta)))
                if save_hidden:xs.append(h)
                pos.append(len(gold))
                if (i+1)%256==0:print('forward',i+1,n,flush=True)
    finally:handle.remove()
    return (torch.cat(xs) if xs else None,torch.cat(ms),torch.cat(ys),pos,
            torch.cat(ls),torch.cat(peak),torch.cat(gaps,1))

def summarize(batch,vec,scalar):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    X,margin,y,pos,orig,peak,sw=batch
    before=bce(margin,y,reduction='none');is_end=y.bool()
    assert len(pos)==int(y.sum()) and float((before[is_end]-orig[is_end]).abs().max())<1e-4
    offsets={'original':0.0}
    if vec is not None:offsets.update(swap=0.,bias=scalar,row=apply_offset(X,vec))
    result={}
    for name,delta in offsets.items():
        z,p=(sw[0],sw[1]) if name=='swap' else (margin+delta,peak)
        binary=bce(z,y,reduction='none')
        nll=orig+sw[2] if name=='swap' else orig+(binary-before)
        assert torch.isfinite(nll).all() and float(nll.min())>=-1e-4
        data=torch.stack((nll,nll*(1-y),nll*y,binary,nll-binary,
                          ((z>p)&is_end).float(),y,(1-y)*torch.sigmoid(z)),dim=1).double().cpu().numpy()
        assert len(data)==sum(pos)
        rows=np.add.reduceat(data,np.cumsum([0]+pos[:-1]),axis=0)
        assert np.all(rows[:,6]==1)
        if name in ('bias','row'):
            assert np.max(np.abs(rows[:,4]-result['original'][1][:,4]))<2e-4
        v=rows.sum(0);n=len(data);k=len(pos)
        info=dict(total=v[0]/n,content=v[1]/(n-k),end=v[2]/k,hazard=v[3]/n,
                  conditional=v[4]/(n-k),end_top1=v[5]/k,avg_early_mass=v[7]/(n-k),
                  documents=k,targets=n)
        result[name]=(info,rows)
    return result

def save_table(path,values,batch,docs):
    np.savez(path,ids=np.array([d['document_hash'] for d in docs[:len(batch[3])]]),
             lengths=batch[3],**{m:row for m,(_,row) in values.items()})
    return {m:v[0] for m,v in values.items()}

def train(task,folder,guard,smoke):
    import torch
    net,teacher_hash=teacher(task)
    d,docs,data_hash=split(task,'preparation')
    n=16 if smoke else 2048
    before=collect(net,d,n,guard,True)
    w,info=fit(*before[:3])
    assert torch.isfinite(w).all() and w.numel()==2049
    print('fit',info,flush=True)
    torch.save(w.cpu(),folder/'offset.pt')
    report=dict(task=task,teacher=teacher_hash,train_manifest=data_hash,fit=info,
                row_sha256=sha(folder/'offset.pt'),smoke=smoke,training_docs=n,
                training_targets=sum(before[3]),source=sha(HERE/'channel.py'))
    del before,d
    key='preparation' if smoke else 'dev'
    d,docs,h=split(task,key)
    batch=collect(net,d,8 if smoke else len(docs),guard,True)
    values=summarize(batch,w,info['scalar'])
    report[key]=save_table(folder/(key+'.npz'),values,batch,docs)
    handle=install(net,w)
    verify=collect(net,d,8,guard,False)
    handle.remove()
    delta=np.max(np.abs(summarize(verify,None,None)['original'][1][:,0]-values['row'][1][:8,0]))
    assert delta<.001,delta
    report['hook_max_document_error']=float(delta)
    if not smoke:
        orig=values['original'][0];row=values['row'][0]
        recorded=load(OLD/f'modern_runs/{task}_gate_42/summary.json')['teacher_dev_nll']
        assert abs(recorded-orig['total'])<5e-4 and orig['end_top1']==0
        report['pass_gate']=bool(orig['total']-row['total']>=.02 and row['end_top1']>=.5)
    freeze(folder/'summary.json',report);print(report,flush=True)
