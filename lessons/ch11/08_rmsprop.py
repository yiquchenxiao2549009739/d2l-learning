"""11.8 RMSProp 的有限历史、极端系数和真实图像。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch11.lab import regression_cases,run
from lessons.ch11.optim import Rule,bowl,parity,update
from lessons.ch11.vision import fit_vision


def forgetting():
    rows={}
    for beta in (.8,.95,.99):
        state={}
        points=[]
        for t in range(1,41):
            g=torch.tensor(6. if t<=8 else .3,dtype=torch.float64)
            step=update(g,state,t,Rule('rmsprop',.03,beta))
            points.append(dict(step=t,square_mean=float(state['s']),delta=float(step)))
        rows[str(beta)]=points
    return rows


def experiment(args):
    cfg=Rule('rmsprop',.03,.9)
    result=regression_cases(args,[('rmsprop',cfg,dict(test=True)),
                                  ('quick_forget',Rule('rmsprop',.03,.5),{}),
                                  ('slow_forget',Rule('rmsprop',.03,.99),{}),
                                  ('smaller_step',Rule('rmsprop',.01,.9),{})])
    epochs=1 if args.quick else 4
    result.update(parity=parity(cfg),forgetting=forgetting(),
                  boundary_delta=float(update(torch.tensor(.25,dtype=torch.float64),{},1,Rule('rmsprop',.03,1.))),
                  geometry={k:bowl(cfg,rotate=b) for k,b in [('axis',False),('rotation',True)]},
                  vision={str(lr):fit_vision(Rule('rmsprop',lr),lambda _:lr,epochs) for lr in (.003,.01)})
    return result


if __name__=='__main__':
    run('11.8',experiment,'RMSProp 算法',airfoil=True)
