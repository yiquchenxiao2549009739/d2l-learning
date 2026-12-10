"""独立核对 8.6 的接口、梯度和动手片段。"""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
lesson=import_module('lessons.ch08.06_rnn_concise')
REPORT=ROOT/'reports/ch08'


def double_bias():
    effective=[]
    for freeze in (True,False):
        rnn=nn.RNN(1,1,dtype=torch.float64)
        with torch.no_grad():
            for p in rnn.parameters():
                p.zero_()
        rnn.bias_hh_l0.requires_grad_(not freeze)
        y,_=rnn(torch.ones(1,1,1,dtype=torch.float64))
        optimizer=torch.optim.SGD(rnn.parameters(),lr=.2,foreach=False)
        y.sum().backward()
        assert rnn.bias_ih_l0.grad.item()==1
        optimizer.step()
        effective.append(float((rnn.bias_ih_l0+rnn.bias_hh_l0).detach()))
    assert effective==[-.2,-.4]
    return dict(fixed_second=effective[0],both_trainable=effective[1])


def manual_stack():
    # 对两层做显式逐时间、逐层仿射计算，再核对顺序与分段等价。
    model=lesson.make_character_model(4,3,layers=2,dtype=torch.float64)
    ids=torch.tensor([[0,1,3,2],[2,3,0,1]])
    expected_steps=[]
    current=[torch.zeros(2,3,dtype=torch.float64) for _ in range(2)]
    with torch.no_grad():
        for time in ids.T:
            features=model.rnn.weight_ih_l0[:,time].T
            current[0]=torch.tanh(features+current[0]@model.rnn.weight_hh_l0.T+model.rnn.bias_ih_l0)
            current[1]=torch.tanh(current[0]@model.rnn.weight_ih_l1.T+
                                  current[1]@model.rnn.weight_hh_l1.T+model.rnn.bias_ih_l1)
            expected_steps.append(current[1]@model.readout.weight.T+model.readout.bias)
        logits,state=model(ids,model.begin_state(2))
        direct=torch.cat(expected_steps)
        torch.testing.assert_close(direct,logits,rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(torch.stack(current),state,rtol=1e-12,atol=1e-14)
        first,carry=model(ids[:,:2],model.begin_state(2))
        latter,last=model(ids[:,2:],carry)
        torch.testing.assert_close(torch.cat((first,latter)),logits,rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(last,state,rtol=1e-12,atol=1e-14)
    assert logits.shape==(8,4) and state.shape==(2,2,3)
    return dict(logits_max_abs=float((logits-direct).abs().max()),segmented=True)


def verify_metrics():
    data=json.loads((REPORT/'8_6_metrics.json').read_text(encoding='utf-8'))
    old=json.loads((REPORT/'8_1_metrics.json').read_text(encoding='utf-8'))
    assert data['splits']==[10000,3000,3000] and data['vocab_size']==28
    fit=data['formal']
    assert fit['parameters']==dict(stored=23836,trainable=23708)
    assert fit['updates']==800 and fit['tokens']==896000 and fit['clipped_updates']==0
    assert fit['test']['tokens']==2999 and len(fit['generated'])==64
    assert fit['generated'].startswith('time traveller') and fit['untrained'].startswith('time traveller')
    for item in fit['history']:
        assert item['updates']==8 and item['train']['tokens']==9999 and item['validation']['tokens']==2999
        for subset in ('train','validation'):
            assert math.isclose(math.exp(item[subset]['nll']),item[subset]['perplexity'],rel_tol=1e-12)
    eq=data['equivalence']
    assert eq['steps']==eq['clipped']==5 and max(eq['errors'].values())<1e-12
    assert data['shapes']['state']==data['shapes']['batch_first_state']==[2,3,16]
    tiny=data['overfit']
    assert tiny['updates']==150 and tiny['tokens']==127*150
    start,chosen,last=tiny['history'][0],tiny['history'][2],tiny['history'][-1]
    assert chosen['epoch']==20 and last['train']['perplexity']<1.01
    assert chosen['validation']['perplexity']<start['validation']['perplexity']
    assert last['validation']['perplexity']>800
    for row in data['depth'].values():
        assert 'test' not in row and row['updates']==240
    sizes=[data['depth'][key]['parameters']['trainable'] for key in ('1','2')]
    assert sizes==[7772,16028]
    reg=data['regression']
    assert (reg['history'],reg['train_labels'],reg['val_labels'],reg['test_labels'],reg['common_origins'])==(4,600,198,198,135)
    assert reg['models']['mlp']['one_step_test']==old['formal']['one_step']['test'] or math.isclose(
        reg['models']['mlp']['one_step_test']['rmse'],old['formal']['one_step']['test']['rmse'],rel_tol=1e-12)
    expected_horizons=old['formal']['test_horizons']['mlp']
    for row,ref in zip(reg['models']['mlp']['closed_test'],expected_horizons):
        assert row['count']==ref['count']==135
        assert math.isclose(row['rmse'],ref['rmse'],rel_tol=1e-12)
    cpu='cpu'
    times=json.loads((REPORT/'8_6_benchmark.json').read_text(encoding='utf-8'))
    assert times['batch_shape']==[32,35] and cpu in times['devices']
    for device in times['devices'].values():
        assert device['forward_max_difference']<5e-5
        for method in ('manual','framework'):
            values=device[method]['milliseconds']
            assert len(values)==5 and sorted(values)[2]==device[method]['median_ms']
    return dict(formal_updates=800,equivalent_updates=5,depth_runs=2,held_out_forecasts=135,
                benchmark_devices=list(times['devices']),old_mlp_replayed=True)


def capture(source,path):
    output=StringIO()
    with redirect_stdout(output):
        exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    return output.getvalue()


def practice():
    doc=ROOT/'docs/ch08/06_rnn_concise.md'
    chunks=[]
    for page in doc.read_text(encoding='utf-8').split('<!-- pagebreak -->'):
        if re.search(r'^## 1[3-7] ',page,re.M):
            chunks+=re.findall(r'```python\n(.*?)\n```',page.split('<!-- side -->')[0],re.S)
    assert len(chunks)==5
    code='\n\n'.join(chunks)
    path=ROOT/'.cache/8_6_follow.py'
    basic=capture(code,path)
    assert '(6, 2, 4) [1, 2, 2, 3, 3, 0]' in basic
    assert '(6, 2, 8) (1, 2, 8) (12, 4)' in basic
    assert 'uniform PPL: 4.000000' in basic and 'trained: 12 / 12' in basic
    assert 'generated: abcdab' in basic and 'restored logits: match' in basic
    variants=[]
    for a,b,key in [('len(letters), 8, 1','len(letters), 8, 2','(6, 2, 8) (2, 2, 8)'),
                    ('y.T.reshape(-1)','y.reshape(-1)','[1, 2, 3, 0, 1, 2]'),
                    ("prefix = 'ab'","prefix = 'bc'",'generated: bcdabc'),
                    ('updates = 80','updates = 5','trained:')]:
        assert code.count(a)==1
        changed=capture(code.replace(a,b),path)
        assert key in changed
        variants.append(changed.splitlines()[-3:])
    p=ROOT/'exercises/ch08/06_rnn_concise.py'
    original=p.read_bytes()
    source=original.decode('utf-8')
    assert len(re.findall(r'# TODO [1-8]：',source))==8
    assert '先完成 TODO 1–2' in capture(source,p)
    for name,expr in [('rnn','nn.RNN(v,h,num_layers=layers)'),('readout','nn.Linear(h,v)'),
                      ('encoded','F.one_hot(x.T,v).float()'),('labels','y.T.reshape(-1)'),
                      ('initial','torch.zeros(layers,len(x),h)'),
                      ('logits','readout(hidden.reshape(-1,h))'),
                      ('loss','F.cross_entropy(logits,labels)'),('next_id','int(prediction[-1].argmax())')]:
        pattern=rf'(?m)^([ \t]*){name}=None(?=  # TODO)'
        source,n=re.subn(pattern,lambda m:f'{m[1]}{name}={expr}',source)
        assert n==1,name
    solution=capture(source,p)
    assert '12/12' in solution and '下一项 d' in solution and original==p.read_bytes()
    return dict(follow=basic,variants=variants,exercise_reference=solution,todos=8)


if __name__=='__main__':
    torch.set_num_threads(1)
    checks=dict(metrics=verify_metrics(),dual_bias=double_bias(),independent_stack=manual_stack(),practice=practice())
    (REPORT/'8_6_verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(checks,ensure_ascii=False,indent=2))
