"""Total-variation ranking with fixed per-answer selection budgets."""
import math
import torch

def transfer(z0,zv):
    assert z0.shape==zv.shape and z0.ndim==2
    a=z0.double() if z0.dtype==torch.float64 else z0.float()
    b=zv.double() if zv.dtype==torch.float64 else zv.float()
    p=a.softmax(-1);q=b.softmax(-1)
    score=(q-p).clamp_min(0).sum(-1)
    assert bool(torch.isfinite(score).all()) and bool(((score>=0)&(score<=1+1e-6)).all())
    return score


def select(scores,response_ids,allowed_ids,k):
    assert len(scores)==len(response_ids) and type(k) is int and k>=0
    allowed=set(allowed_ids)
    candidates=[i for i,v in enumerate(response_ids) if v in allowed]
    assert len(candidates)>=k and all(math.isfinite(x) and -1e-7<=x<=1+1e-6 for x in scores)
    return sorted(sorted(candidates,key=lambda i:(-scores[i],i))[:k])
