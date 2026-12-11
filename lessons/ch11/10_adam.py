"""11.10 Adam 的偏差校正与一个 Adam/Yogi 反例。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import math
import torch

from lessons.ch11.lab import regression_cases,run
from lessons.ch11.optim import Rule,parity,update


def corrected():
    rows=[]
    raw=hat=0.
    beta=.9
    for t,g in enumerate([2.,2.,-1.,.5,1.],1):
        raw=beta*raw+(1-beta)*g
        gain=(1-beta)/(1-beta**t)
        hat=(1-gain)*hat+gain*g
        target=raw/(1-beta**t)
        assert math.isclose(hat,target,rel_tol=1e-14)
        rows.append(dict(step=t,raw=raw,corrected=target,direct=hat))
    return rows


def counterexample():
    rows={}
    for name in ('adam','yogi'):
        x=torch.tensor(0.,dtype=torch.float64)
        state={}
        trace=[dict(step=0,position=0.)]
        for t in range(1,3001):
            grad=x.new_tensor(4. if t%3==1 else -1.)
            rule=Rule(name,.1/math.sqrt(t),0.,.1,1e-3)
            x=(x-update(grad,state,t,rule)).clamp(-1,1)
            if t%30==0:
                trace.append(dict(step=t,position=float(x),second_moment=float(state['s'])))
        rows[name]=trace
    assert rows['adam'][-1]['position']>.8 and rows['yogi'][-1]['position']<-.95
    return dict(mean_gradient=2/3,minimizer=-1.,sequence=[4,-1,-1],paths=rows)


def experiment(args):
    cfg=Rule('adam',.03)
    result=regression_cases(args,[('adam',cfg,dict(test=True)),('smaller_step',Rule('adam',.008),{}),
                                  ('higher_step',Rule('adam',.08),{}),('yogi',Rule('yogi',.03,eps=1e-3),{})])
    result.update(parity=parity(cfg),bias=corrected(),counterexample=counterexample())
    return result


if __name__=='__main__':
    run('11.10',experiment,'Adam 算法',airfoil=True)
