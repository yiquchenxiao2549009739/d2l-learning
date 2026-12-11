"""10.6 自注意力的排列性质、正弦编码和学习位置。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.nn import functional as F

from lessons.ch10.attention import MultiHead, sinusoidal
from lessons.ch10.lab import run


def algebra():
    torch.manual_seed(10601)
    block = MultiHead(8,2).double()
    x = torch.randn(2,6,8,dtype=torch.float64)
    idx = torch.tensor([4,2,0,3,5,1])
    lookup = lambda t: block(t,t,t)[0]
    a = lookup(x)
    b = lookup(x[:,idx])
    torch.testing.assert_close(b,a[:,idx])
    p = sinusoidal(torch.arange(6),8,x.dtype)
    fixed = lookup(x[:,idx]+p)
    moved = lookup(x+p)[:,idx]
    phase = sinusoidal(torch.arange(1,7),8,x.dtype)
    offset = sinusoidal(torch.tensor(1),8,x.dtype)
    s,c = p[:,::2],p[:,1::2]
    ds,dc = offset[::2],offset[1::2]
    matrix = torch.stack((s*dc+c*ds,c*dc-s*ds),dim=-1).flatten(1)
    torch.testing.assert_close(matrix,phase,atol=1e-13,rtol=1e-13)
    return dict(permutation_error=float((b-a[:,idx]).detach().abs().max()),
                position_fixed_delta=float((fixed-moved).detach().abs().max()),
                shift_error=float((matrix-phase).abs().max()),
                plot=sinusoidal(torch.arange(48),16).tolist())


class OrderModel(nn.Module):
    def __init__(self,position):
        super().__init__()
        self.position = position
        self.embedding = nn.Embedding(4,16)
        self.learned = nn.Embedding(5,16) if position=='learned' else None
        self.mix = MultiHead(16,2)
        self.head = nn.Sequential(nn.Linear(16,20),nn.Tanh(),nn.Linear(20,2))

    def forward(self,tokens):
        x = self.embedding(tokens)
        pos = torch.arange(tokens.shape[1],device=tokens.device)
        if self.position=='sine':
            x = x+sinusoidal(pos,16,x.dtype)
        if self.learned is not None:
            x = x+self.learned(pos)
        y,_ = self.mix(x,x,x)
        return self.head(y[:,0])


def sample(n,seed):
    gen = torch.Generator().manual_seed(seed)
    indices = torch.rand(n//2,4,generator=gen).argsort(1)[:,:2].sort(1).values+1
    ids = torch.full((n,5),3)
    ids[:,0] = 0
    labels = torch.arange(2).repeat(n//2)
    position = indices.repeat_interleave(2,0)
    rows = torch.arange(n)
    ids[rows,position[:,0]] = labels+1
    ids[rows,position[:,1]] = 2-labels
    perm = torch.randperm(n,generator=gen)
    return ids[perm],labels[perm]


def experiment(args):
    tr,va,te = [sample(n,s) for n,s in [(512,10602),(128,10603),(128,10604)]]
    result = {}
    for name in ('none','sine','learned'):
        torch.manual_seed(10605)
        net = OrderModel(name)
        opt = torch.optim.Adam(net.parameters(),lr=.02)
        gen = torch.Generator().manual_seed(10606)
        for _ in range(8 if args.quick else 180):
            i = torch.randint(len(tr[0]),(32,),generator=gen)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(tr[0][i]),tr[1][i]).backward()
            opt.step()
        with torch.no_grad():
            score = lambda fold: float((net(fold[0]).argmax(-1)==fold[1]).float().mean())
            result[name] = dict(validation=score(va),test=score(te))
    return dict(summary=result,models=result,algebra=algebra(),
                training=512,validation=128,test=128,updates=8 if args.quick else 180)


if __name__ == '__main__':
    run('10.6',experiment,'自注意力和位置编码')
