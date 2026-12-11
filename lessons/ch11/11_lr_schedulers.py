"""11.11 按轮调度、固定对照、预热与朗之万采样。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import math

import torch

from lessons.ch11.lab import run
from lessons.ch11.optim import Rule
from lessons.ch11.vision import fit_vision


def inverse_sqrt(t,base):
    return base/math.sqrt(t+1)


def factor(t,base,ratio=.8,floor=.02):
    return max(floor,base*ratio**t)


def multistep(t,base,milestones=(3,5),gamma=.4):
    return base*gamma**sum(t>=m for m in milestones)


def polynomial(t,base,span,power,end=.02):
    ratio=min(1.,t/span)
    return end+(base-end)*(1-ratio)**power


def cosine(t,base,span,end=.02,warmup=0,start=.02):
    if not 0<=warmup<span:
        raise ValueError('预热须短于调度截止位置')
    if t<warmup:
        return start+(base-start)*t/warmup
    ratio=min(1.,(t-warmup)/(span-warmup))
    return end+(base-end)*(1+math.cos(math.pi*ratio))/2


def torch_check():
    theta=torch.tensor(0.,requires_grad=True)
    opt=torch.optim.SGD([theta],lr=.18)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[3,5],gamma=.4)
    trace=[]
    for t in range(8):
        trace.append(opt.param_groups[0]['lr'])
        assert math.isclose(trace[-1],multistep(t,.18))
        theta.grad=torch.ones_like(theta)
        opt.step()
        scheduler.step()
    return trace


def diffusion():
    rate=.12
    rng=torch.Generator().manual_seed(11119)
    x=torch.zeros(8192,dtype=torch.float64)
    for _ in range(200):
        x=x-rate*x/2+math.sqrt(rate)*torch.randn(x.shape,generator=rng,dtype=x.dtype)
    return dict(step_size=rate,chains=len(x),steps=200,mean=float(x.mean()),variance=float(x.var()),
                stationary_discrete_variance=1/(1-rate/4))


def experiment(args):
    epochs=1 if args.quick else 8
    base=.18
    curves={
        'constant':lambda _:base,'constant_low':lambda _:.06,
        'inverse_sqrt':lambda t:inverse_sqrt(t,base),'factor':lambda t:factor(t,base),
        'multistep':lambda t:multistep(t,base),'poly_1':lambda t:polynomial(t,base,7,1),
        'poly_2':lambda t:polynomial(t,base,7,2),'cosine':lambda t:cosine(t,base,7),
        'warm_2':lambda t:cosine(t,base,7,warmup=2),'warm_4':lambda t:cosine(t,base,7,warmup=4),
    }
    selected=('constant','constant_low','multistep','poly_1','poly_2','cosine','warm_2','warm_4')
    rows={k:fit_vision(Rule('sgd',base),curves[k],epochs) for k in selected}
    return dict(summary={k:r['epochs'][-1]['validation_accuracy'] for k,r in rows.items()},
                models=rows,rates={k:[fn(t) for t in range(8)] for k,fn in curves.items()},
                torch_multistep=torch_check(),langevin=diffusion())


if __name__=='__main__':
    run('11.11',experiment,'学习率调度器')
