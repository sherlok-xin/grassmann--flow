from meter import *
from channel import E
import evaluate_modern

def components(z,labels,total):
    import torch
    ok=labels!=-100
    logits=z[:,:-1][ok].float()
    gold=labels[ok];assert gold[-1]==E and int((gold==E).sum())==1
    end=logits[:,E].clone()
    final=float(logits[-1].logsumexp(-1)-end[-1])
    logits[:,E]=-torch.inf
    hazard=float(torch.nn.functional.binary_cross_entropy_with_logits(
        end-logits.logsumexp(-1),(gold==E).float(),reduction='sum'))
    assert total>=max(final,hazard)-1e-4
    return dict(end=final,content=total-final,hazard=hazard,conditional=total-hazard)

if __name__=='__main__':
    assert load(D/'student_lock.json')['teacher_gate_sha256']==sha(D/'teacher_gate.json')
    evaluate_modern.main(extension=sys.modules[__name__])
