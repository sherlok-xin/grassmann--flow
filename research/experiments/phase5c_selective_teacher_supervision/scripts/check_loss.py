"""CPU double oracle, real torch AdamW trajectory and boundary tests. No assets."""
import copy, json, sys
from pathlib import Path
import torch
from selective import token_loss

def main():
    torch.set_num_threads(2);torch.manual_seed(20261215)
    net=torch.nn.Sequential(torch.nn.Linear(7,23),torch.nn.SiLU(),torch.nn.Linear(23,101))
    models=[net,copy.deepcopy(net)]
    opts=[torch.optim.AdamW(m.parameters(),lr=5e-6,weight_decay=.01) for m in models]
    errs=dict(value=0.,gradient=0.,parameter=0.,gold_gradient=0.,tail_gradient=0.)
    for step in range(16):
        x=torch.randn(41,7);t=torch.randn(41,101,requires_grad=True);y=torch.randint(101,(41,))
        vals=[];grads=[]
        for m,opt,mode in zip(models,opts,['current','decomposed']):
            opt.zero_grad();s=m(x);s.retain_grad()
            loss,st=token_loss(s,t,y,mode=mode);loss.mean().backward()
            assert t.grad is None
            vals.append(loss.detach());grads.append(s.grad.detach())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        for k,a,b in [('value',*vals),('gradient',*grads),('parameter',*[torch.nn.utils.parameters_to_vector(m.parameters()) for m in models])]:
            errs[k]=max(errs[k],float((a-b).detach().abs().max()))
        s=s.detach().requires_grad_();z=s.double().softmax(-1);p=t.detach().double().softmax(-1)
        ix=torch.arange(len(y));a=z[ix,y].detach();b=p[ix,y];I=b>=a
        mask=torch.ones_like(p,dtype=torch.bool).scatter_(1,y[:,None],False)
        tail=[d[mask].view(len(y),-1)/(1-w[:,None]) for d,w in [(z,a),(p,b)]]
        nt=(tail[1]*(tail[1].log()-tail[0].log())).sum(1)
        db=b*(b/a).log()+(1-b)*((1-b)/(1-a)).log()
        for mode,oracle in [('gate',I*(db+(1-b)*nt)),('keep_mass',I*db+(1-b)*nt),
                            ('decomposed',I*db+(1-torch.maximum(a,b))*nt),('dkd',db+nt),
                            ('aekt',db+nt+.25*(1-2**(1-b/a))*(b/a).log())]:
            ll,parts=token_loss(s,t,y,mode=mode)
            torch.testing.assert_close(parts['kd'].double(),oracle,atol=4e-6,rtol=1e-5)
            if mode in ('gate','keep_mass','decomposed'):
                g=torch.autograd.grad(parts['kd'].sum(),s)[0]
                errs['gold_gradient']=max(errs['gold_gradient'],float((g[ix,y]-(a-b)*I).abs().max()))
                if mode=='gate': assert (g[~I]==0).all()
                if mode!='gate':
                    # The extra signal when teacher target probability is lower.
                    weight=1-(a if mode=='decomposed' else b)
                    d=weight[:,None]*(tail[0].detach()-tail[1])
                    dg=g[mask].view_as(d)[~I]-d[~I]
                    if dg.numel():errs['tail_gradient']=max(errs['tail_gradient'],float(dg.abs().max()))
    for mode in ('gate','keep_mass','decomposed','current','dkd','aekt'):
        s=torch.tensor([[100.,0.,-100.],[-100.,0.,100.],[1.,2.,1.]],requires_grad=True)
        ll,_=token_loss(s,s.detach().flip(1),torch.zeros(3,dtype=torch.long),mode=mode)
        assert torch.isfinite(ll).all() and torch.isfinite(torch.autograd.grad(ll.sum(),s)[0]).all()
    assert errs['value']<1e-5 and max(errs[k] for k in ('gradient','parameter','gold_gradient','tail_gradient'))<2e-6,errs
    result=dict(torch=torch.__version__,cpu_adamw_steps=16,max_abs=errs,tests='passed')
    if '--save' in sys.argv:
        with (Path(__file__).resolve().parents[1]/'formula_check.json').open('x') as f:
            f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__': main()
