"""Small CPU algebra checks. No models, training, or benchmark evaluation."""
import torch
from core import objective as o
from core.selection import transfer,select
from core.batching import local_slots,slot_weight

def main():
    torch.manual_seed(42)
    # Verify grouped masses against a direct full-vocabulary probability sum.
    z=torch.randn(3,o.VOCAB_SIZE,dtype=torch.float64,requires_grad=True)
    ids=torch.tensor([[1,2,3,4,5],[6,7,8,9,10],[11,12,13,14,15]])
    logp=o.event_logp(z,ids)
    full=z.softmax(-1); explicit=full.gather(1,ids)
    expected=torch.cat([explicit,1-explicit.sum(-1,keepdim=True)],-1)
    assert torch.allclose(logp.exp(),expected,atol=1e-12,rtol=1e-10)
    assert torch.allclose(logp.exp().sum(-1),torch.ones(3,dtype=z.dtype),atol=1e-12)
    # Check replacement masking, detached sampled ordinary term, and gradient direction.
    response=ids[:,0]; qlog=o.event_logp(torch.randn_like(z),ids).detach()
    target={'mask':[True,False,True],'positions':[0,2],
            'event_ids':ids[[0,2]].tolist(),'event_logq':qlog[[0,2]].tolist()}
    c0=torch.tensor([-3.,-2.,-4.])
    total,ordinary,visual,_,_=o.record_loss(z,response,c0,target)
    assert torch.isfinite(total) and torch.allclose(total,ordinary+visual)
    gordinary=torch.autograd.grad(ordinary,z,retain_graph=True)[0]
    gvisual=torch.autograd.grad(visual,z)[0]
    assert torch.count_nonzero(gordinary[[0,2]])==0 and torch.count_nonzero(gvisual[1])==0
    assert torch.count_nonzero(gordinary[1])>0 and torch.count_nonzero(gvisual[[0,2]])>0
    first=torch.randn(5,17,dtype=torch.float64); second=torch.randn_like(first)
    assert torch.allclose(transfer(first,second),.5*(first.softmax(-1)-second.softmax(-1)).abs().sum(-1))
    assert select([.1,.3,.3,.2],[1,2,3,4],[1,2,3,4],2)==[1,2]
    for world in [4,8]:
        for batch in [list(range(16)),list(range(5))]:
            slots=[local_slots(batch,r,world=world) for r in range(world)]
            assert len({len(s) for s in slots})==1
            assert [i for s in slots for i in s if i is not None]==batch
            assert slot_weight(False,world,100)==0 and slot_weight(True,world,100)==world/100
    print('PASS: event masses, ordinary/visual gradients, TV, tie breaking, real-token normalization')

if __name__=='__main__':
    main()
