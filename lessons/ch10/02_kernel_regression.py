"""10.2 高斯核汇聚、带宽验证和留一学习。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch10.attention import masked_softmax
from lessons.ch10.lab import run


def truth(x):
    return 2*x.sin()+x.pow(.8)


def pool(q,k,v,sigma,allowed=None):
    scaled_distance = (q[:,None]-k) / sigma
    weight = masked_softmax(-.5*scaled_distance.square(),allowed)
    return weight@v,weight


def fit_bandwidth(x,y,conditional,steps):
    offset = torch.tensor(-.4,dtype=x.dtype,requires_grad=True)
    slope = torch.tensor(0.,dtype=x.dtype,requires_grad=True)
    optimizer = torch.optim.Adam([offset,slope] if conditional else [offset],lr=.04)
    allowed = ~torch.eye(len(x),dtype=torch.bool)

    def bandwidth(query):
        log_bandwidth = offset + slope*(query[:,None]-2.5) if conditional else offset
        return log_bandwidth.clamp(-4.,2.).exp()

    history = []
    for step in range(steps):
        prediction,_ = pool(x,x,y,bandwidth(x),allowed)
        loss = (prediction-y).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in {0,steps-1}:
            history.append(float(loss.detach()))
    return bandwidth,dict(offset=float(offset.detach()),slope=float(slope.detach()),loo_preupdate_mse=history)


def mse(y,x):
    return float((y-truth(x)).square().mean())


def experiment(args):
    gen = torch.Generator().manual_seed(10201)
    x = 5*torch.rand(200,generator=gen,dtype=torch.float64)
    y = truth(x)+.5*torch.randn(200,generator=gen,dtype=x.dtype)
    val = torch.linspace(.02,4.98,110,dtype=x.dtype)
    test = torch.linspace(0,5,101,dtype=x.dtype)
    a,b = x[:50],y[:50]
    bandwidths = [.1,.2,.4,.65,1.,2.]
    rows = {str(s): mse(pool(val,a,b,s)[0],val) for s in bandwidths}
    chosen = min(bandwidths,key=lambda s: rows[str(s)])
    order = a.argsort()
    a,b = a[order],b[order]
    fixed,weight = pool(test,a,b,chosen)
    learned = {}
    for name,conditional in [('global',False),('query_dependent',True)]:
        fn,meta = fit_bandwidth(a,b,conditional,12 if args.quick else 160)
        with torch.no_grad():
            inferred = fn(test)
            p,m = pool(test,a,b,inferred)
            learned[name] = dict(meta,test_mse=mse(p,test),sigma=inferred.flatten().tolist(),
                                 prediction=p.tolist(),weights=m.tolist())
    size_rows = {str(n): mse(pool(test,x[:n],y[:n],chosen)[0],test) for n in (25,50,100,200)}
    torch.testing.assert_close(weight.sum(1),torch.ones_like(test))
    return dict(summary={'验证选带宽':chosen,'均值、固定、学习带宽测试 MSE':
                         [mse(b.mean(),test),mse(fixed,test),learned['global']['test_mse'],
                          learned['query_dependent']['test_mse']]},
                selected_sigma=chosen,validation=rows,training_sizes=size_rows,
                train_x=a.tolist(),train_y=b.tolist(),test_x=test.tolist(),truth=truth(test).tolist(),
                mean=float(b.mean()),mean_mse=mse(b.mean(),test),
                fixed_prediction=fixed.tolist(),fixed_mse=mse(fixed,test),
                fixed_weights=weight.tolist(),learned=learned)


if __name__ == '__main__':
    run('10.2',experiment,'注意力汇聚：Nadaraya-Watson 核回归')
