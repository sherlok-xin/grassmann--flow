"""Response-token objectives. No normalization by the number of open gates."""
import math
import sys
from pathlib import Path
import torch

BASE = Path(__file__).resolve().parents[2]/'phase5b_lightweight_target_correction/scripts'
sys.path.append(str(BASE))
import core


def token_loss(student_logits, teacher_logits, gold, *, mode, lam=1., temperature=1., **kwargs):
    if mode not in ('gate', 'keep_mass', 'decomposed', 'aekt', 'dkd'):
        return core.token_loss(student_logits,teacher_logits,gold,mode=mode,lam=lam,
                               temperature=temperature,**kwargs)
    if temperature != 1 or lam < 0:
        raise ValueError('Selective losses require T=1 and lambda>=0')
    s,t=student_logits.float(),teacher_logits.detach().float()
    ls,lt=s.log_softmax(-1),t.log_softmax(-1)
    y=gold[:,None]
    sy,ty=(p.gather(1,y).squeeze(1) for p in (ls,lt))
    keep=ty>=sy.detach()
    ce=-sy
    if mode=='gate':
        kd=keep*core.kl_from_logtarget(ls,lt)
    else:
        def split(z,logp):
            other=z.scatter(1,y,-torch.inf)
            mass=other.logsumexp(-1)-z.logsumexp(-1)
            # Replace BOTH dummy entries by log(1); zero KL and zero gradient.
            return torch.stack((logp,mass),-1),other.log_softmax(-1).scatter(1,y,0.)
        sb,sn=split(s,sy);tb,tn=split(t,ty)
        binary=core.kl_from_logtarget(sb,tb)
        tail=core.kl_from_logtarget(sn,tn)
        if mode in ('aekt','dkd'):
            kd=binary+tail
            if mode=='aekt':
                # AEKT Eq.16. At ratios >=200 the multiplier already rounds to 1.
                ratio=(ty-sy.detach()).clamp_max(math.log(200.)).exp()
                kd=kd+.25*(1-torch.exp2(1-ratio))*(ty-sy)
        else:
            weight=tb[:,1].exp()
            if mode=='decomposed':
                weight=torch.where(keep,weight,-torch.expm1(sy.detach()))
            kd=keep*binary+weight.detach()*tail
    return ce+lam*kd,dict(ce=ce,kd=kd,beta=torch.zeros_like(ce))
