"""复用 6.6 的 Fashion-MNIST 划分和轻量 LeNet，做受控短训。"""
from functools import lru_cache
from importlib import import_module
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lessons.ch11.optim import native


lenet=import_module('lessons.ch06.06_lenet')


@lru_cache(maxsize=1)
def subsets():
    folds,_=lenet.load_data(include_test=False)
    return (lenet.balanced_subset(folds['train'],1600,11701),
            lenet.balanced_subset(folds['validation'],600,11702))


def fit_vision(rule,schedule,epochs):
    train,validation=subsets()
    net=lenet.build_net(dict(pool='max',activation='relu',initializer='kaiming',
                             channels=[4,8],hidden=[24]),seed=11703)
    optimizer=native(net.parameters(),rule)
    loader=lenet.make_loader(train,shuffle=True,batch_size=128)
    holdout=DataLoader(validation,batch_size=128)
    rows=[]
    spent=0.
    for epoch in range(epochs):
        rate=schedule(epoch)
        for group in optimizer.param_groups:
            group['lr']=rate
        net.train()
        started=perf_counter()
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(net(x),y).backward()
            optimizer.step()
        spent+=perf_counter()-started
        scores=lenet.evaluate(net,holdout,torch.device('cpu'))
        rows.append(dict(epoch=epoch+1,lr=rate,updates=(epoch+1)*len(loader),
                         validation_accuracy=scores['accuracy'],validation_ce=scores['ce']))
    return dict(epochs=rows,seconds=spent,training_examples=len(train),validation_examples=len(validation),
                parameters=sum(p.numel() for p in net.parameters()),batch=128)
