"""11.4 SGD 噪声、步长日程和两种采样。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import math

import torch

from lessons.ch11.lab import batches,run


def schedules():
    paths={}
    for key,factor in [('constant',lambda t:1.),
                       ('exponential',lambda t:.98**t),
                       ('inverse_sqrt',lambda t:1/math.sqrt(t+1))]:
        rng=torch.Generator().manual_seed(11401)
        x=torch.tensor([3.,-2.],dtype=torch.float64).expand(64,-1).clone()
        weights=x.new_tensor([2.,4.])
        distance=[float(x.norm(dim=-1).mean())]
        for t in range(240):
            draw=torch.randn(x.shape,generator=rng,dtype=x.dtype)
            x=x-.14*factor(t)*(weights*x+draw)
            distance.append(float(x.norm(dim=-1).mean()))
        paths[key]=distance
    return paths


def sampling():
    x=torch.linspace(-1,1,64,dtype=torch.float64)
    y=1.7+torch.linspace(-.6,.6,len(x),dtype=x.dtype)
    # 每个样本的中心不同，平均凸风险的最优值为 y.mean()。
    rows={}
    for key,replacement in [('shuffle',False),('replacement',True)]:
        parameters=torch.zeros(20,dtype=x.dtype)
        mse=[float((parameters-y.mean()).square().mean())]
        streams=[batches(len(x),4,160,replace_samples=replacement,seed=11402+i) for i in range(20)]
        for t,idx in enumerate(zip(*streams)):
            gradient=2*(parameters-y[torch.stack(idx)].mean(dim=1))
            parameters-=.06/math.sqrt(1+t/20)*gradient
            mse.append(float((parameters-y.mean()).square().mean()))
        rows[key]=mse
    return rows


def gradients():
    w=torch.tensor([1.5,-.5],dtype=torch.float64)
    noise=w.new_tensor([.3,-.6])
    sample=w-noise/w.new_tensor([2.,4.])
    clean=w*w.new_tensor([2.,4.])
    observed=sample*w.new_tensor([2.,4.])
    torch.testing.assert_close(observed,clean-noise)
    return dict(clean=clean.tolist(),sample=observed.tolist(),noise_draw=noise.tolist(),
                finite_gradients=torch.tensor([-4.,2.,-1.,3.]).tolist())


def experiment(args):
    curves=schedules()
    return dict(summary={k:v[-1] for k,v in curves.items()},distances=curves,
                sampling=sampling(),gradient_identity=gradients(),iterations=240,replicates=64)


if __name__=='__main__':
    run('11.4',experiment,'随机梯度下降')
