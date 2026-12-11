"""11.9 Adadelta 维护梯度历史和增量历史。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch11.lab import regression_cases,run
from lessons.ch11.optim import Rule,bowl,parity,update


def initial():
    g=torch.tensor([2.,-.5],dtype=torch.float64)
    cfg=Rule('adadelta',1.,.9,eps=1e-5)
    state={}
    step=update(g,state,1,cfg)
    explicit=(cfg.eps*g.square()/(state['s']+cfg.eps))
    torch.testing.assert_close(state['u'],(1-cfg.beta)*explicit)
    zero=update(g,{},1,Rule('adadelta',0.,.9,eps=1e-5))
    assert not bool(zero.any())
    return dict(gradient=g.tolist(),delta=step.tolist(),s=state['s'].tolist(),u=state['u'].tolist(),
                zero_lr=zero.tolist())


def experiment(args):
    cfg=Rule('adadelta',1.,.9,eps=1e-5)
    result=regression_cases(args,[('adadelta',cfg,dict(test=True)),
                                  ('rho_05',Rule('adadelta',1.,.5,eps=1e-5),{}),
                                  ('rho_099',Rule('adadelta',1.,.99,eps=1e-5),{}),
                                  ('adagrad',Rule('adagrad',.3),{}),
                                  ('rmsprop',Rule('rmsprop',.03),{})])
    result.update(parity=parity(cfg),first=initial(),
                  geometry={k:bowl(rule) for k,rule in [('adadelta',cfg),('adagrad',Rule('adagrad',.3)),
                                                       ('rmsprop',Rule('rmsprop',.03))]})
    return result


if __name__=='__main__':
    run('11.9',experiment,'Adadelta',airfoil=True)
