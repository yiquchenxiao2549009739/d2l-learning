"""11.3 步长、凸线搜索和曲率预条件。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import math

import torch

from lessons.ch11.lab import run


def one_dimensional():
    paths={}
    for rate in (.1,.45,.9,1.05):
        x=2.
        series=[x]
        for _ in range(12):
            x -= rate*2*x
            series.append(x)
        paths[str(rate)]=series
    return paths


def bisect(lo,hi,steps=32):
    grad=lambda x:(1-2*math.exp(-3*x-3))/(1+math.exp(-3*x-3))
    if not grad(lo)<=0<=grad(hi):
        raise ValueError('初始区间必须包住导数零点')
    sizes=[hi-lo]
    for _ in range(steps):
        middle=(lo+hi)/2
        if grad(middle)<0:
            lo=middle
        else:
            hi=middle
        sizes.append(hi-lo)
    point=(hi+lo)/2
    exact=(math.log(2)-3)/3
    assert abs(point-exact)<1e-8
    return dict(x=point,analytic=exact,interval_width=sizes)


def optimize(rotate):
    h=torch.diag(torch.tensor([.2,8.],dtype=torch.float64))
    rotation=h.new_tensor([[1.,-1.],[1.,1.]])/(2**.5)
    initial=h.new_tensor([4.,-2.])
    if rotate:
        h=rotation@h@rotation.T
        initial=rotation@initial
    rows={}
    for method in ('gd','diagonal','newton'):
        x=initial.clone()
        values=[float(.5*x@h@x)]
        path=[x.tolist()]
        for _ in range(40):
            grad=h@x
            if method=='newton':
                inc=torch.linalg.solve(h,grad)
            elif method=='diagonal':
                inc=.5*grad/h.diag().abs().clamp_min(.01)
            else:
                inc=.15*grad
            x=x-inc
            values.append(float(.5*x@h@x))
            path.append(x.tolist())
        rows[method]=dict(loss=values,path=path)
    return rows


def nonconvex():
    # f(x)=x^4-x^2, x=.2 的 Hessian 为负，原始 Newton 会向鞍状峰值移动。
    x=.2
    f=lambda u:u**4-u**2
    g=4*x**3-2*x
    h=12*x**2-2
    return dict(x=x,hessian=h,loss=f(x),newton=f(x-g/h),absolute=f(x-g/abs(h)))


def experiment(args):
    s=bisect(-3.,3.)
    paths={k:optimize(b) for k,b in [('axis',False),('rotation',True)]}
    return dict(summary={'凸线搜索最小点':s['x'],'轴对齐末值':
                         {k:r['loss'][-1] for k,r in paths['axis'].items()}},
                line_search=s,one_dimensional=one_dimensional(),geometry=paths,negative_curvature=nonconvex())


if __name__=='__main__':
    run('11.3',experiment,'梯度下降')
