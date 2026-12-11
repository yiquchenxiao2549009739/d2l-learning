"""11.7 AdaGrad 的逐坐标积累与真实回归/图像短训。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch11.lab import regression_cases,run
from lessons.ch11.optim import Rule,bowl,parity,update
from lessons.ch11.vision import fit_vision


def sparse():
    cfg=Rule('adagrad',.3)
    state={}
    result=[]
    for t in range(1,17):
        g=torch.tensor([1.,float(t in (8,16))],dtype=torch.float64)
        delta=update(g,state,t,cfg)
        if t in (1,8,16):
            result.append(dict(step=t,accumulator=state['s'].tolist(),delta=delta.tolist()))
    return result


def preconditioner():
    matrix=torch.tensor([[9.,1.,.2],[1.,4.,.6],[.2,.6,1.]],dtype=torch.float64)
    scale=matrix.diagonal().rsqrt()
    transformed=scale[:,None]*matrix*scale
    center=transformed.diagonal()
    radius=transformed.abs().sum(1)-center.abs()
    eigen=torch.linalg.eigvalsh(transformed)
    assert all(bool(((v-center).abs()<=radius+1e-14).any()) for v in eigen)
    return dict(normalized_eigenvalues=eigen.tolist(),radii=radius.tolist(),
                condition_before=float(torch.linalg.cond(matrix)),condition_after=float(torch.linalg.cond(transformed)))


def experiment(args):
    cfg=Rule('adagrad',.3,eps=1e-10)
    result=regression_cases(args,[('adagrad',cfg,dict(test=True)),
                                  ('small_step',Rule('adagrad',.05),{}),
                                  ('sgd',Rule('sgd',.04),{})])
    epochs=1 if args.quick else 4
    result.update(parity=parity(cfg),sparse=sparse(),preconditioner=preconditioner(),
                  geometry={k:bowl(cfg,rotate=b) for k,b in [('axis',False),('rotation',True)]},
                  vision=fit_vision(Rule('adagrad',.03),lambda _: .03,epochs))
    return result


if __name__=='__main__':
    run('11.7',experiment,'AdaGrad 算法',airfoil=True)
