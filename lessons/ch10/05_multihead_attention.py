"""10.5 拆头、多头框架对齐和逐头消融。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.nn import functional as F

from lessons.ch10.attention import MultiHead, valid_mask
from lessons.ch10.lab import run


def verify():
    torch.manual_seed(10501)
    custom = MultiHead(12,3).double()
    native = nn.MultiheadAttention(12,3,batch_first=True,dtype=torch.float64)
    with torch.no_grad():
        native.in_proj_weight.copy_(torch.cat([p.weight for p in (custom.q,custom.k,custom.v)]))
        native.in_proj_bias.copy_(torch.cat([p.bias for p in (custom.q,custom.k,custom.v)]))
        native.out_proj.load_state_dict(custom.out.state_dict())
    q,k,v = [torch.randn(2,s,12,dtype=torch.float64) for s in (3,5,5)]
    keep = valid_mask(torch.tensor([3,5]),5)
    y,weights = custom(q,k,v,keep[:,None])
    ref,ref_weights = native(q,k,v,key_padding_mask=~keep,average_attn_weights=False)
    torch.testing.assert_close(y,ref)
    torch.testing.assert_close(weights,ref_weights)
    torch.testing.assert_close(custom.merge(custom.split(q)),q)
    return dict(output=list(y.shape),weights=list(weights.shape),max_error=float((y-ref).detach().abs().max()),
                attention=weights[0].detach().tolist())


class Retrieval(nn.Module):
    def __init__(self,heads):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1,1,16))
        self.attention = MultiHead(16,heads)
        self.readout = nn.Linear(16,2)

    def forward(self,x,keep=None):
        context,weights = self.attention(self.query.expand(len(x),-1,-1),x,x,keep_heads=keep)
        return self.readout(context[:,0]),weights


def batch(n,seed):
    gen = torch.Generator().manual_seed(seed)
    values = torch.randn(n,4,2,generator=gen)
    x = torch.zeros(n,4,16)
    x[:,:,:4] = torch.eye(4)
    x[:,:,4:6] = values
    y = torch.stack((values[:,0,0],values[:,2,1]),dim=-1)
    return x,y


def experiment(args):
    tr,va,te = [batch(n,seed) for n,seed in [(1024,10502),(256,10503),(256,10504)]]
    rows,ablation = {},[]
    for heads in (2,1,4):
        torch.manual_seed(10505)
        net = Retrieval(heads)
        opt = torch.optim.Adam(net.parameters(),lr=.015)
        gen = torch.Generator().manual_seed(10506)
        for _ in range(12 if args.quick else 200):
            j = torch.randint(len(tr[0]),(64,),generator=gen)
            opt.zero_grad(set_to_none=True)
            F.mse_loss(net(tr[0][j])[0],tr[1][j]).backward()
            opt.step()
        with torch.no_grad():
            y,weight = net(va[0])
            val = float(F.mse_loss(y,va[1]))
            rows[str(heads)] = dict(validation_mse=val,weights=weight.mean(0)[:,0].tolist(),
                                   parameters=sum(p.numel() for p in net.parameters()))
            if heads==2:
                rows[str(heads)]['test_mse'] = float(F.mse_loss(net(te[0])[0],te[1]))
                for head in range(heads):
                    keep = torch.ones(heads)
                    keep[head] = 0.
                    loss = float(F.mse_loss(net(va[0],keep)[0],va[1]))
                    ablation.append(dict(head=head,validation_mse=loss,delta=loss-val))
    return dict(summary={k:r['validation_mse'] for k,r in rows.items()},
                equivalence=verify(),models=rows,ablation=ablation)


if __name__ == '__main__':
    run('10.5',experiment,'多头注意力')
