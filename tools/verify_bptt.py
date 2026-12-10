"""用独立等式和自动求导复核 8.7，并运行讲义与练习参考。"""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
lesson=import_module('lessons.ch08.07_bptt')
REPORT=ROOT/'reports/ch08'


def check_random(rows):
    for row in rows:
        mean, second=1.,1.
        a,prob=row['gain'],row['keep']
        for _ in range(row['steps']-1):
            old_mean = mean
            mean=1+a*old_mean
            second=1+2*a*old_mean+(a*a/prob)*second
        assert math.isclose(mean,row['exact_mean'],abs_tol=1e-12)
        assert math.isclose(math.sqrt(max(0.,second-mean*mean)),row['exact_std'],rel_tol=1e-12)
        assert abs(row['empirical_mean']-mean)<4*row['standard_error']
        assert row['outcomes']==128 and row['draws']==40000
    assert rows[0]['exact_std']>rows[1]['exact_std']
    return dict(exact_cases=sum(r['outcomes'] for r in rows),draws=sum(r['draws'] for r in rows))


def check_spectra(record):
    c1=.7*math.cos(.5)+1.1*math.sin(.5)
    c2=-.7*math.sin(.5)+1.1*math.cos(.5)
    for row in record['symmetric']:
        k=row['steps']
        first,second=c1*row['first']**k,c2*row['other']**k
        expected=math.hypot(first,second)
        assert math.isclose(expected,row['norm'],rel_tol=1e-12)
        assert math.isclose(abs(first)/expected,row['abs_cos'],rel_tol=1e-12)
        assert row['eigenvector_error']<2e-12
    for row in record['nonnormal']:
        k=row['steps']
        d=.8**k
        b=3*k*.8**(k-1) if k else 0.
        # 最大奇异值由二维上三角矩阵的解析式给出。
        expected=(math.sqrt(b*b+4*d*d)+abs(b))/2
        assert math.isclose(expected,row['operator_norm'],rel_tol=1e-12)
    assert record['nonnormal'][3]['operator_norm']>6 and record['nonnormal'][-1]['operator_norm']<.01
    return dict(powers=len(record['symmetric'])+len(record['nonnormal']))


def check_delay(record):
    factor=record['gain']**(record['length']-1)
    residual=factor*record['initial_weight']-1
    for row in record['runs']:
        connected=row['chunk']==record['length']
        assert math.isclose(row['first_gradient'],factor*residual if connected else 0.,abs_tol=1e-12)
        for item in row['curve']:
            expected=.5*residual**2
            if connected:
                expected*=(1-.25*factor**2)**(2*item['update'])
            assert math.isclose(item['loss'],expected,rel_tol=1e-11)
    return dict(analytic_steps=record['updates'])


def compare_group():
    raw=lesson.scratch.data.preprocess.checked_bytes()
    folds,vocab=lesson.scratch.fold_data(raw)
    iterator=iter(lesson.scratch.data.SeqDataLoader(folds[0],vocab,32,35,seed=lesson.scratch.LOADER_SEED))
    x0,y0=next(iterator)
    x1,y1=next(iterator)
    assert torch.equal(y0[:,-1],x1[:,0])
    x,y=torch.cat((x0,x1),dim=1),torch.cat((y0,y1),dim=1)
    worst=0.
    for size in (5,10,35,70):
        cfg=lesson.scratch.Config(hidden=8)
        ordinary=lesson.scratch.ScratchRNN(len(vocab),cfg)
        test=lesson.scratch.ScratchRNN(len(vocab),cfg)
        state=ordinary.begin_state(len(x))
        outputs=[]
        for group in torch.split(x,size,dim=1):
            scores,state=ordinary(group,state.detach())
            outputs.append(scores)
        loss=F.cross_entropy(torch.cat(outputs),y.T.reshape(-1))
        loss.backward()
        ref=lesson.scratch.clipped_sgd(ordinary.params,1.,1.)
        value,norm=lesson.window_update(test,x,y,size)
        assert math.isclose(ref,norm,rel_tol=2e-6)
        assert math.isclose(float(loss.detach()),value/y.numel(),rel_tol=2e-6)
        worst=max(worst,max(float((a-b).detach().abs().max()) for a,b in zip(ordinary.params,test.params)))
    assert worst<5e-7
    return dict(split_paths=4,parameter_delta=worst)


def lesson_metrics():
    raw=json.loads((REPORT/'8_7_metrics.json').read_text(encoding='utf-8'))
    matrix=raw['matrix']
    assert matrix['parameter_coordinates']==26
    for rows in matrix['strategies'].values():
        assert [r['chunk'] for r in rows]==[6,3,1]
        for r in rows:
            assert r['autograd_max']<3e-16 and r['finite_difference_max']<1e-9
        assert rows[-1]['recurrent_delta_from_full']>1e-7
    corpus=raw['characters']
    assert tuple(corpus[key] for key in ('train_chars','validation_chars','hidden','batch','update_group'))==(10000,3000,64,32,70)
    for r in corpus['runs']:
        assert r['updates']==120 and 'test' not in r
        assert r['history'][-1]['validation']['tokens']==2999 and r['history'][-1]['tokens']==8960
    return dict(random=check_random(raw['random']),spectra=check_spectra(raw['spectra']),
                delayed=check_delay(raw['delay']),finite_coordinates=26*6,character_runs=4)


def capture(text,name):
    output=StringIO()
    with redirect_stdout(output):
        exec(compile(text,str(name),'exec'),{'__name__':'__main__','__file__':str(name)})
    return output.getvalue()


def practice():
    p=ROOT/'docs/ch08/07_bptt.md'
    blocks=[]
    for page in p.read_text(encoding='utf-8').split('<!-- pagebreak -->'):
        if re.search(r'^## 1[4-8] ',page,re.M):
            blocks+=re.findall(r'```python\n(.*?)\n```',page.split('<!-- side -->')[0],re.S)
    assert len(blocks)==5
    code='\n\n'.join(blocks)
    follow=ROOT/'.cache/8_7_follow.py'
    out=capture(code,follow)
    for wanted in ('states: [0.5, -0.1, 0.17, 0.886]','1.772000 -0.202008',
                   '0.886000 -0.216600','roulette: 1.000000 2.952000','0.707107'):
        assert wanted in out,(out,wanted)
    changed=[]
    for a,b,key in [('a = .8','a = .5','0.8125'),('span = 2','span = 4','0.886000 -0.202008'),
                    ('p = .5','p = 1.','roulette: 1.000000 2.952000 0.000000'),
                    ('[1.,1.]','[0.,1.]','[0.8, 0.45] 0.000000')]:
        assert code.count(a)==1
        variant=capture(code.replace(a,b),follow)
        assert key in variant
        changed.append(key)
    path=ROOT/'exercises/ch08/07_bptt.py'
    original=path.read_bytes()
    text=original.decode('utf-8')
    assert len(re.findall(r'# TODO [1-8]：',text))==8
    assert '先完成 TODO 1' in capture(text,path)
    refs=[('state','a*states[-1]+w*x'),('outputs','[v*h for h in states[1:]]'),
          ('dy','[(o-target)/t_count for o,target in zip(outputs,targets)]'),
          ('local_dv','states[t+1]*dy[t]'),('dh','v*dy[t]+carry'),('local_dw','xs[t]*dh'),
          ('prior','a*dh'),('carry','0. if t>0 and t%window==0 else prior')]
    for name,expr in refs:
        pattern=rf'(?m)^([ \t]*){name}=None(?=  # TODO)'
        text,n=re.subn(pattern,lambda m:f'{m[1]}{name}={expr}',text)
        assert n==1,name
    reference=capture(text,path)
    assert '跨度4' in reference and '跨度2' in reference and path.read_bytes()==original
    return dict(default=out,parameter_checks=changed,exercise_reference=reference,todos=8)


if __name__=='__main__':
    torch.set_num_threads(1)
    result=dict(analytic=lesson_metrics(),group=compare_group(),practice=practice())
    (REPORT/'8_7_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
