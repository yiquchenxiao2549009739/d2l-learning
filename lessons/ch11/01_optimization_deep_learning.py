"""11.1 优化目标、训练与泛化、鞍点和参数对称。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from lessons.ch11.lab import run


def generalization():
    rng=torch.Generator().manual_seed(11101)
    train=torch.linspace(-1,1,15,dtype=torch.float64)
    target=train.sin()+.08*torch.randn(len(train),dtype=train.dtype,generator=rng)
    test=torch.linspace(-1,1,161,dtype=train.dtype)
    rows={}
    for d in (1,3,12):
        powers=torch.arange(d+1)
        a=train[:,None]**powers
        b=test[:,None]**powers
        w=torch.linalg.lstsq(a,target,driver='gels').solution
        prediction=b@w
        rows[str(d)]=dict(training_mse=float(((a@w-target)**2).mean()),
                          clean_grid_mse=float(((prediction-test.sin())**2).mean()),
                          curve=prediction.tolist())
    return dict(train_x=train.tolist(),train_y=target.tolist(),test_x=test.tolist(),
                truth=test.sin().tolist(),models=rows)


def symmetry():
    torch.manual_seed(11102)
    hidden,output=nn.Linear(2,4).double(),nn.Linear(4,1).double()
    idx=torch.tensor([2,0,3,1])
    x=torch.randn(12,2,dtype=torch.float64)
    a=output(hidden(x).tanh())
    b=nn.functional.linear(nn.functional.linear(x,hidden.weight[idx],hidden.bias[idx]).tanh(),
                           output.weight[:,idx],output.bias)
    torch.testing.assert_close(a,b)
    random=torch.randn(6,6,dtype=x.dtype)
    mat=(random+random.T)/2
    eigen=torch.linalg.eigvalsh(mat)
    negative=torch.linalg.eigvalsh(-mat)
    torch.testing.assert_close(negative,-eigen.flip(0))
    return dict(permutation_error=float((a-b).detach().abs().max()),hidden=4,
                eigenvalues=eigen.tolist(),reflected=negative.tolist())


def landscapes():
    grid=torch.linspace(-3,3,241,dtype=torch.float64)
    paths={}
    for label,x in [('exact',torch.zeros(2,dtype=grid.dtype)),
                    ('perturbed',torch.tensor([.001,.001],dtype=grid.dtype))]:
        track=[x.tolist()]
        for _ in range(28):
            x=x-.08*torch.tensor([2*x[0],-2*x[1]],dtype=x.dtype)
            track.append(x.tolist())
        paths[label]=track
    x=torch.tensor([0.,0.],dtype=grid.dtype)
    h=torch.autograd.functional.hessian(lambda u:u[0].square()-u[1].square(),x)
    return dict(grid=grid.tolist(),local=(grid*grid.cos()).tolist(),
                plateau=grid.tanh().tolist(),hessian=h.tolist(),paths=paths)


def experiment(args):
    shape=landscapes()
    gen=generalization()
    return dict(summary={d:[r['training_mse'],r['clean_grid_mse']] for d,r in gen['models'].items()},
                landscapes=shape,generalization=gen,symmetry=symmetry())


if __name__=='__main__':
    run('11.1',experiment,'优化和深度学习')
