"""教材优化器的参数增量，与 PyTorch 的匹配选项。"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rule:
    kind: str
    lr: float
    beta: float = .9
    beta2: float = .999
    eps: float = 1e-8


def update(g,state,t,cfg):
    lr,eps,beta,beta2=cfg.lr,cfg.eps,cfg.beta,cfg.beta2
    if cfg.kind=='sgd':
        return lr*g
    if cfg.kind=='momentum':
        state['v']=beta*state.get('v',0)+g
        return lr*state['v']
    square=g.square()
    old=state.get('s',torch.zeros_like(g))
    if cfg.kind=='adagrad':
        state['s']=old+square
        return lr*g/(state['s'].sqrt()+eps)
    if cfg.kind in ('rmsprop','adadelta'):
        state['s']=beta*old+(1-beta)*square
        if cfg.kind=='rmsprop':
            return lr*g/(state['s'].sqrt()+eps)
        previous=state.get('u',torch.zeros_like(g))
        scaled=(previous+eps).sqrt()*g/(state['s']+eps).sqrt()
        state['u']=beta*previous+(1-beta)*scaled.square()
        return lr*scaled
    if cfg.kind not in ('adam','yogi'):
        raise ValueError(f'未知优化器 {cfg.kind}')
    state['m']=beta*state.get('m',0)+(1-beta)*g
    if cfg.kind=='adam':
        state['s']=beta2*old+(1-beta2)*square
    else:
        state['s']=old+(1-beta2)*square*(square-old).sign()
    m=state['m']/(1-beta**t)
    s=state['s']/(1-beta2**t)
    return lr*m/(s.sqrt()+eps)


def native(params,cfg):
    common=dict(lr=cfg.lr,foreach=False)
    rules={
        'sgd':(torch.optim.SGD,{}),
        'momentum':(torch.optim.SGD,dict(momentum=cfg.beta)),
        'adagrad':(torch.optim.Adagrad,dict(eps=cfg.eps)),
        'rmsprop':(torch.optim.RMSprop,dict(alpha=cfg.beta,eps=cfg.eps)),
        'adadelta':(torch.optim.Adadelta,dict(rho=cfg.beta,eps=cfg.eps)),
        'adam':(torch.optim.Adam,dict(betas=(cfg.beta,cfg.beta2),eps=cfg.eps)),
    }
    cls,extra=rules[cfg.kind]
    return cls(params,**common,**extra)


def parity(cfg):
    point=torch.tensor([.25, -.7, .1],dtype=torch.float64)
    builtin=point.clone()
    opt=native([builtin],cfg)
    state={}
    errors=[]
    for t in range(1,13):
        grad=point.new_tensor([(-1)**t*.4,.07*t,0. if t%3 else -.3])
        point-=update(grad,state,t,cfg)
        builtin.grad=grad
        opt.step()
        errors.append(float((point-builtin).abs().max()))
    torch.testing.assert_close(point,builtin,atol=2e-13,rtol=2e-13)
    return dict(steps=len(errors),maximum=max(errors),end=point.tolist())


def bowl(cfg,*,rotate=False,width=(.2,4.),steps=100):
    matrix=torch.diag(torch.tensor(width,dtype=torch.float64))
    if rotate:
        rotation=matrix.new_tensor([[1.,-1.],[1.,1.]])/(2**.5)
        matrix=rotation@matrix@rotation.T
    x=matrix.new_tensor([4.,-2.])
    if rotate:
        x=rotation@x
    state={}
    positions=[x.tolist()]
    losses=[float(.5*x@matrix@x)]
    for t in range(1,steps+1):
        x=x-update(matrix@x,state,t,cfg)
        positions.append(x.tolist())
        losses.append(float(.5*x@matrix@x))
    return dict(loss=losses,positions=positions)
