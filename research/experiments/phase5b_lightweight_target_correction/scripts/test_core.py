"""CPU checks of stop-gradient projection, gradient decomposition, and weighted CE."""
import json
from pathlib import Path
import torch
from core import project,token_loss,kl_from_logtarget

def main():
    torch.set_num_threads(1);torch.manual_seed(20261130)
    z=torch.randn(17,31,requires_grad=True);t=torch.randn(17,31,requires_grad=True);y=torch.arange(17)%31
    logs=z.log_softmax(-1);r=logs.detach().gather(1,y[:,None]).squeeze(1)
    q,b=project(t,y,r);p=q.exp();tp=t.detach().softmax(-1)
    assert not q.requires_grad and not b.requires_grad
    torch.testing.assert_close(p.sum(-1),torch.ones(17),atol=2e-6,rtol=1e-6)
    torch.testing.assert_close(p.gather(1,y[:,None]).squeeze(),torch.maximum(tp.gather(1,y[:,None]).squeeze(),r.exp()),atol=2e-6,rtol=1e-6)
    ey=torch.nn.functional.one_hot(y,31)
    torch.testing.assert_close(p,(1-b[:,None])*tp+b[:,None]*ey,atol=2e-6,rtol=1e-6)
    l,_=token_loss(z,t,y,mode='current');g=torch.autograd.grad(l.sum(),z,retain_graph=True)[0]
    ce=-logs.gather(1,y[:,None]).squeeze(1)
    dec=(1+b)*ce+(1-b)*kl_from_logtarget(logs,t.detach().log_softmax(-1))
    gd=torch.autograd.grad(dec.sum(),z,retain_graph=True)[0]
    torch.testing.assert_close(g,gd,atol=3e-6,rtol=2e-5)
    sy=logs.exp().gather(1,y[:,None]).squeeze();qy=p.gather(1,y[:,None]).squeeze()
    torch.testing.assert_close(g.gather(1,y[:,None]).squeeze(),sy-1+sy-qy,atol=3e-6,rtol=2e-5)
    assert bool((g.gather(1,y[:,None]).squeeze()<=sy-1+3e-6).all())
    w,stats=token_loss(z,t,y,mode='weighted_ce');gw=torch.autograd.grad(w.sum(),z)[0]
    torch.testing.assert_close(gw,(1+b[:,None])*(logs.detach().exp()-ey),atol=3e-6,rtol=2e-5)
    # Reduce KL(q||t) to Bernoulli target mass plus conditional-tail KL.
    ty=tp.gather(1,y[:,None]).squeeze();opt=torch.maximum(ty,r.exp())
    def bern(x):return torch.special.xlogy(x,x/ty)+torch.special.xlogy(1-x,(1-x)/(1-ty))
    for f in torch.linspace(0,1,21):
        x=opt+(1-opt)*f
        assert bool((bern(x)>=bern(opt)-2e-6).all())
    result=dict(status='PASS',tokens=17,vocab=31,checks=['detached full target','probability normalization','target=max(teacher,student)','probability mixture identity','adaptive weighted CE/KD gradient identity','gold-logit gradient never opposes CE at fixed logits','weighted CE gradient','constrained KL projection along optimal conditional tail'],max_gradient_error=float((g-gd).abs().max()),scope='CPU mathematical checks; actual model equivalence separately audited')
    (Path(__file__).resolve().parent.parent/'core_test_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
