"""10.3 遮蔽、加性与缩放点积评分，以及梯度核对。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math

import torch
from torch.nn import functional as F

from lessons.ch10.attention import AdditiveAttention, masked_softmax, scaled_dot, valid_mask
from lessons.ch10.lab import run


def gradient_check():
    torch.manual_seed(10302)
    q,k,v = [torch.randn(*shape,dtype=torch.float64,requires_grad=True)
             for shape in [(2,3,4),(2,5,4),(2,5,6)]]
    allowed = valid_mask(torch.tensor([[5,3,1],[2,4,3]]),5)
    ours,weights = scaled_dot(q,k,v,allowed)
    ref = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed)
    g1 = torch.autograd.grad(ours.square().sum(),(q,k,v))
    g2 = torch.autograd.grad(ref.square().sum(),(q,k,v))
    torch.testing.assert_close(ours,ref,atol=1e-12,rtol=1e-12)
    for a,b in zip(g1,g2):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    return dict(output_error=float((ours-ref).abs().detach().max()),
                gradient_error=max(float((a-b).abs().max()) for a,b in zip(g1,g2)),
                masked_weights=weights[0].detach().tolist())


def experiment(args):
    gen = torch.Generator().manual_seed(10301)
    torch.manual_seed(10301)
    q = torch.randn(1,3,4,dtype=torch.float64,generator=gen)
    k = torch.randn(1,5,4,dtype=q.dtype,generator=gen)
    v = torch.arange(10,dtype=q.dtype).reshape(1,5,2)
    allowed = valid_mask(torch.tensor([[5,3,0]]),5)
    add = AdditiveAttention(4,4,8).double()
    a,wa = add(q,k,v,allowed)
    d,wd = scaled_dot(q,k,v,allowed)
    _,same_a = add(q,k[:,:1].expand_as(k),v,allowed)
    _,same_d = scaled_dot(q,k[:,:1].expand_as(k),v,allowed)
    torch.testing.assert_close(same_a,same_d)
    assert not bool(d[0,-1].any() or a[0,-1].any())
    k_wide = torch.randn(1,5,6,dtype=q.dtype,generator=gen)
    matrix = torch.randn(4,6,dtype=q.dtype,generator=gen)
    scores = (q @ matrix) @ k_wide.transpose(-2,-1)
    bilinear = masked_softmax(scores,allowed)
    sum_scores = (q.unsqueeze(-2)+k.unsqueeze(-3)).sum(dim=-1).softmax(dim=-1)
    torch.testing.assert_close(sum_scores[:,0],sum_scores[:,1])
    variance = []
    for width in (8,32,128,512):
        x,y = (torch.randn(3072,width,generator=gen) for _ in range(2))
        unscaled = (x*y).sum(-1)
        variance.append(dict(width=width,raw=float(unscaled.var()),scaled=float((unscaled/math.sqrt(width)).var())))
    check = gradient_check()
    return dict(summary={'最大前向与梯度误差':[check['output_error'],check['gradient_error']],
                         '每个查询行和':wd.sum(-1).tolist()},
                additive=wa[0].detach().tolist(),dot=wd[0].tolist(),equal_key=same_d[0].tolist(),
                bilinear_shape=list(scores.shape),bilinear=bilinear[0].tolist(),sum_scores=sum_scores[0].tolist(),
                variance=variance,check=check)


if __name__ == '__main__':
    run('10.3',experiment,'注意力评分函数')
