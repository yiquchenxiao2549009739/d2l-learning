"""10.1 查询、键、值与逐行注意力热图。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch10.attention import scaled_dot
from lessons.ch10.lab import run


def experiment(args):
    q = torch.tensor([[[4.,0.],[0.,4.]]],dtype=torch.float64)
    k = q.new_tensor([[[1.,0.],[0.,1.],[.5,.5]]])
    v = q.new_tensor([[[10.,0.],[0.,10.],[3.,3.]]])
    y,weights = scaled_dot(q,k,v)
    swapped,keep = scaled_dot(q,k,v.flip(1))
    torch.testing.assert_close(keep,weights)
    assert not torch.allclose(y,swapped)
    uniform,_ = scaled_dot(torch.zeros_like(q),k,v)
    torch.testing.assert_close(uniform,v.mean(dim=1,keepdim=True).expand_as(y))
    generator = torch.Generator().manual_seed(10101)
    heatmap = torch.randn(10,10,generator=generator,dtype=q.dtype).softmax(dim=-1)
    torch.testing.assert_close(heatmap.sum(dim=-1),torch.ones(10,dtype=q.dtype))
    return dict(summary={'检索结果':y[0].tolist(),'最大行和误差':float((heatmap.sum(-1)-1).abs().max())},
                query=q[0].tolist(),keys=k[0].tolist(),values=v[0].tolist(),
                lookup_weights=weights[0].tolist(),output=y[0].tolist(),value_swap=swapped[0].tolist(),
                uniform=uniform[0].tolist(),random_heatmap=heatmap.tolist())


if __name__ == '__main__':
    run('10.1',experiment,'注意力提示')
