"""11.6 动量、谱方向、随机批量与 Airfoil 对照。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch11.lab import regression_cases,run
from lessons.ch11.optim import Rule,bowl,parity,update


def spectral():
    rates=torch.tensor([1.,.5,.25,.125,.0625],dtype=torch.float64)
    paths={}
    for name,cfg in [('sgd',Rule('sgd',.25)),('inertia',Rule('momentum',.25,.8))]:
        x=torch.ones_like(rates)
        state={}
        track=[x.tolist()]
        for t in range(1,61):
            x=x-update(rates*x,state,t,cfg)
            track.append(x.tolist())
        paths[name]=track
    q=torch.diag(rates)
    c=torch.linspace(-1.,1.,5,dtype=rates.dtype)
    minimum=-torch.linalg.solve(q,c)
    assert float((q@minimum+c).abs().max())<1e-13
    return dict(eigenvalues=rates.tolist(),paths=paths,quadratic_minimum=minimum.tolist(),
                minimum_value=float(.5*minimum@q@minimum+c@minimum+2))


def experiment(args):
    cfg=Rule('momentum',.05,.8)
    result=regression_cases(args,[
        ('momentum',cfg,dict(test=True)),('sgd',Rule('sgd',.05),{}),
        ('low_inertia',Rule('momentum',.05,.4),{}),('lower_step',Rule('momentum',.02,.8),{}),
        ('one_observation',Rule('momentum',.01,.8),dict(size=1)),
    ])
    result.update(parity=parity(cfg),spectrum=spectral(),
                  geometry={name:bowl(rule) for name,rule in [('sgd',Rule('sgd',.2)),
                  ('momentum',Rule('momentum',.2,.8)),('large_beta',Rule('momentum',.2,.95))]})
    return result


if __name__=='__main__':
    run('11.6',experiment,'动量法',airfoil=True)
