"""共享入口、Airfoil 训练切分与线性回归对照。"""
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import torch

from lessons.ch09.chapter_cli import run as chapter_run
from lessons.ch09.recurrent_lab import ROOT
from lessons.ch11.optim import native, update


AIRFOIL = ROOT / 'data/airfoil_self_noise.dat'
SHA1 = '76e5be1548fd8222e5074cf0faae75edff8cf93f'
TRAIN_SIZE = 1000
VALID_SIZE = 250
DEFAULT_UPDATES = 250


def run(section, experiment, name, *, airfoil=False):
    chapter_run(section,experiment,name,uses_corpus=airfoil,report_dir=ROOT/'reports/ch11',
                download_help='下载并校验教材 Airfoil 数据')


def airfoil_bytes(download=False):
    if not AIRFOIL.is_file():
        if not download:
            raise FileNotFoundError('缺少 data/airfoil_self_noise.dat，请用 --download 获取教材数据')
        failure = None
        for host in ('d2l-data.s3-accelerate.amazonaws.com','d2l-data.s3.amazonaws.com'):
            try:
                with urlopen(f'https://{host}/{AIRFOIL.name}',timeout=20) as response:
                    payload = response.read(100001)
            except OSError as exc:
                failure = exc
                continue
            if hashlib.sha1(payload).hexdigest() == SHA1:
                break
        else:
            raise OSError('教材 Airfoil 文件无法下载或校验失败') from failure
        AIRFOIL.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=AIRFOIL.parent,suffix='.tmp',delete=False) as handle:
            pending = Path(handle.name)
            try:
                handle.write(payload)
                handle.close()
                pending.replace(AIRFOIL)
            finally:
                handle.close()
                pending.unlink(missing_ok=True)
    payload = AIRFOIL.read_bytes()
    if hashlib.sha1(payload).hexdigest() != SHA1:
        raise ValueError('本地 Airfoil 数据 SHA-1 不一致')
    return payload


@lru_cache(maxsize=2)
def airfoil(download=False):
    raw = torch.from_numpy(np.loadtxt(BytesIO(airfoil_bytes(download)),delimiter='\t'))
    assert raw.shape == (1503,6)
    order = torch.randperm(len(raw),generator=torch.Generator().manual_seed(11500))
    train,valid,test = raw[order[:TRAIN_SIZE]],raw[order[TRAIN_SIZE:TRAIN_SIZE+VALID_SIZE]],raw[order[TRAIN_SIZE+VALID_SIZE:]]
    center,scale = train.mean(0),train.std(0,unbiased=False)

    def prep(split):
        z = (split-center)/scale
        return torch.cat((z[:,:-1],torch.ones((len(z),1),dtype=z.dtype)),1),z[:,-1]

    folds = tuple(prep(s) for s in (train,valid,test))
    return folds,dict(sha1=SHA1,sizes=[len(s) for s in (train,valid,test)],
                      mean=center.tolist(),std=scale.tolist(),features=5,split_seed=11500)


def batches(n,size,steps,*,replace_samples=False,seed=11501):
    if not 1<=size<=n:
        raise ValueError('批量大小须在 1 和训练集条数之间')
    rng = torch.Generator().manual_seed(seed)
    made = 0
    while made<steps:
        if replace_samples:
            yield torch.randint(n,(size,),generator=rng)
            made += 1
        else:
            for ids in torch.randperm(n,generator=rng).split(size):
                yield ids
                made += 1
                if made == steps:
                    break


def mse(theta,fold):
    x,y = fold
    return float(((x@theta-y)**2).mean())


def fit(folds,cfg,*,steps=DEFAULT_UPDATES,size=32,replace_samples=False,library=False,test=False):
    x,y = folds[0]
    theta = x.new_zeros(x.shape[1])
    optimizer = native([theta],cfg) if library else None
    state = {}
    trace = [dict(updates=0,samples=0,train=mse(theta,folds[0]),validation=mse(theta,folds[1]))]
    tokens,seconds,last_batch = 0,0.,0
    for t,idx in enumerate(batches(len(x),size,steps,replace_samples=replace_samples),1):
        start=perf_counter()
        xx,yy=x[idx],y[idx]
        grad=2*(xx.T@(xx@theta-yy))/len(idx)
        if library:
            theta.grad=grad
            optimizer.step()
        else:
            theta -= update(grad,state,t,cfg)
        tokens += len(idx)
        seconds += perf_counter()-start
        last_batch = len(idx)
        if t%50==0 or t==steps:
            trace.append(dict(updates=t,samples=tokens,train=mse(theta,folds[0]),
                              validation=mse(theta,folds[1])))
    result = dict(theta=theta.tolist(),settings=cfg.__dict__,batch_size=size,final_batch=last_batch,
                  replace_samples=replace_samples,seconds=seconds,trace=trace)
    if test:
        result['test']=mse(theta,folds[2])
    return result


def regression_cases(args,cases):
    folds,meta=airfoil(args.download)
    count=8 if args.quick else DEFAULT_UPDATES
    rows={}
    for label,cfg,kwargs in cases:
        rows[label]=fit(folds,cfg,steps=count,**kwargs)
    reference=torch.linalg.lstsq(*folds[0],driver='gels').solution
    return dict(summary={k:round(v['trace'][-1]['validation'],6) for k,v in rows.items()},
                models=rows,data=meta,least_squares=dict(train=mse(reference,folds[0]),
                                                         validation=mse(reference,folds[1])))
