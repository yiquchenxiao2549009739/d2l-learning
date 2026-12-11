"""11.2 凸性、logsumexp Hessian 和约束投影。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch11.lab import run


def project(x,normal,offset=0.):
    return x-((x@normal-offset)/normal.square().sum()).unsqueeze(-1)*normal


def geometry():
    normal=torch.tensor([1.,2.],dtype=torch.float64)
    matrix=torch.eye(2,dtype=normal.dtype)-torch.outer(normal,normal)/normal.square().sum()
    torch.testing.assert_close(matrix@matrix,matrix)
    x,y=torch.tensor([[3.,1.],[-.5,2.]],dtype=normal.dtype)
    pair=project(torch.stack((x,y)),normal,1.)
    assert float((pair@normal-1.).abs().max())<1e-13
    torch.testing.assert_close(project(x,normal),matrix@x)
    gaps=[float((x-y).norm()),float((pair[0]-pair[1]).norm())]
    assert gaps[1]<=gaps[0]
    goal=normal.new_tensor([2.5,1.])
    q=normal.new_tensor([[4.,0.],[0.,1.]])
    start=project(normal.new_tensor([-2.,0.]),normal,1.)
    track=[start.tolist()]
    for _ in range(45):
        start=project(start-.2*(q@(start-goal)),normal,1.)
        track.append(start.tolist())
    inverse=torch.linalg.solve(q,normal)
    minimum=goal-inverse*((normal@goal-1.)/(normal@inverse))
    torch.testing.assert_close(start,minimum,atol=1e-10,rtol=1e-10)
    return dict(before_after=gaps,points=[x.tolist(),y.tolist()],projected=pair.tolist(),
                projection_matrix=matrix.tolist(),path=track,minimizer=minimum.tolist(),
                normal=normal.tolist(),offset=1.)


def analytic():
    z=torch.tensor([-.5,.75,2.],dtype=torch.float64)
    probability=z.softmax(0)
    h=torch.diag(probability)-torch.outer(probability,probability)
    auto=torch.autograd.functional.hessian(lambda x:x.logsumexp(dim=0),z)
    torch.testing.assert_close(h,auto)
    # f(x)=x^4 at x=1, epsilon=.2; infer one valid intermediate point.
    eps=.2
    midpoint=(2*((1+eps)**4-1-4*eps)/eps**2/12)**.5
    assert 1<=midpoint<=1.2
    return dict(lse_hessian=h.tolist(),eigenvalues=torch.linalg.eigvalsh(h).tolist(),
                taylor_intermediate=midpoint,jensen_gap=.5*(1.**2+3.**2)-2.**2,
                minimum_counterexample=[0.,1.,0.])


def experiment(args):
    a=analytic()
    g=geometry()
    return dict(summary={'logsumexp Hessian 特征值':a['eigenvalues'],'距离变化':g['before_after']},
                properties=a,projection=g)


if __name__=='__main__':
    run('11.2',experiment,'凸性')
