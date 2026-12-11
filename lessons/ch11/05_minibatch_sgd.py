"""11.5 批量大小、向量化、时间与重复样本的影响。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from statistics import median
from time import perf_counter

import torch

from lessons.ch11.lab import airfoil, fit, run
from lessons.ch11.optim import Rule


def multiplications():
    gen=torch.Generator().manual_seed(11505)
    a,b=(torch.randn(64,64,dtype=torch.float64,generator=gen) for _ in range(2))

    def scalar():
        out=torch.empty_like(a)
        for i in range(len(a)):
            for j in range(len(b)):
                out[i,j]=torch.dot(a[i],b[:,j])
        return out

    def cols():
        return torch.stack([a@col for col in b.T],dim=1)

    rows={}
    ref=a@b
    for name,fn in [('cell_dot',scalar),('column_matvec',cols),('matrix',lambda:a@b)]:
        torch.testing.assert_close(fn(),ref)
        samples=[]
        for _ in range(3):
            t=perf_counter()
            out=fn()
            samples.append((perf_counter()-t)*1000)
        rows[name]=dict(milliseconds=median(samples),max_error=float((out-ref).abs().max()))
    return rows


def duplicate_probe(fold):
    x,y=fold
    theta=torch.linspace(-.15,.1,x.shape[1],dtype=x.dtype)
    g=2*x.T@(x@theta-y)/len(x)
    BOTH=(x.repeat((2,1)),y.repeat(2))
    xx,yy=BOTH
    repeated=2*xx.T@(xx@theta-yy)/len(xx)
    torch.testing.assert_close(g,repeated)
    before=2*x[0]*(x[0]@theta-y[0])
    after=2*xx[len(x)]*(xx[len(x)]@theta-yy[len(x)])
    torch.testing.assert_close(before,after)
    return dict(full_gradient_max_error=float((g-repeated).abs().max()),
                original_count=len(x),duplicated_count=len(xx))


def experiment(args):
    folds,meta=airfoil(args.download)
    total=len(folds[0][0])
    same_epochs={}
    for size in (1,10,32,100,1000):
        steps=8 if args.quick else 3*((total+size-1)//size)
        same_epochs[str(size)]=fit(folds,Rule('sgd',.02),steps=steps,size=size)
    steps=8 if args.quick else 250
    controlled={}
    for label,size,lr,replacement in [('primary',32,.04,False),('small',8,.04,False),
                                      ('lower_lr',32,.01,False),('with_replacement',32,.04,True)]:
        controlled[label]=fit(folds,Rule('sgd',lr),steps=steps,size=size,replace_samples=replacement,
                              test=label=='primary')
    base=Rule('sgd',.04)
    native=fit(folds,base,steps=12,library=True)
    hand=fit(folds,base,steps=12)
    delta=max(abs(a-b) for a,b in zip(native['theta'],hand['theta']))
    assert delta<1e-12
    return dict(summary={name:row['trace'][-1]['validation'] for name,row in controlled.items()},
                data=meta,same_epochs=same_epochs,controlled=controlled,native_error=delta,
                duplicate=duplicate_probe(folds[0]),timing=multiplications())


if __name__=='__main__':
    run('11.5',experiment,'小批量随机梯度下降',airfoil=True)
