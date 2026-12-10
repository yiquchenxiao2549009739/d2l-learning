"""独立对照 8.5 的梯度、取批、生成和跟做。"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
lesson = import_module('lessons.ch08.05_rnn_scratch')
REPORT = ROOT/'reports/ch08'


def numpy_forward(inputs, params, initial):
    wx, wh, bh, wo, bo = params
    previous = initial
    states = [initial]
    for frame in inputs:
        previous = np.tanh(frame@wx + previous@wh + bh)
        states.append(previous)
    logits = np.stack(states[1:])@wo + bo
    return np.array(states), logits


def numpy_grads(inputs, labels, states, params, logits):
    wx, wh, bh, wo, bo = params
    d = np.exp(logits - logits.max(axis=-1,keepdims=True))
    d /= d.sum(axis=-1,keepdims=True)
    d.reshape(-1, d.shape[-1])[np.arange(labels.size), labels.reshape(-1)] -= 1
    d /= labels.size
    grads = [np.zeros_like(p) for p in params]
    delta_h = np.zeros_like(states[-1])
    for t in reversed(range(len(inputs))):
        grads[3] += states[t+1].T@d[t]
        grads[4] += d[t].sum(axis=0)
        delta = (d[t]@wo.T+delta_h)*(1-states[t+1]**2)
        grads[0] += inputs[t].T@delta
        grads[1] += states[t].T@delta
        grads[2] += delta.sum(axis=0)
        delta_h = delta@wh.T
    return grads


def verify_updates():
    folds, vocab = lesson.fold_data(lesson.data.preprocess.checked_bytes())
    v = len(vocab)
    config = lesson.Config(hidden=6,steps=5,batch_size=3,lr=.4,clip=.09)
    model = lesson.ScratchRNN(v,config)
    params = [p.detach().numpy().astype(np.float64) for p in model.params]
    np_state = np.zeros((3,config.hidden))
    torch_state = model.begin_state(3)
    worst_logits = worst_grads = worst_params = 0.0
    loader = lesson.data.SeqDataLoader(folds[0],vocab,3,5,seed=lesson.LOADER_SEED)
    iterator = iter(loader)
    for step in range(5):
        x,y = next(iterator)
        reference_labels = y.numpy().T
        inputs = np.eye(v)[x.numpy().T]
        states, ref_logits = numpy_forward(inputs,params,np_state)
        logits,torch_state = model(x,torch_state.detach())
        np_state = states[-1]
        assert y.T.flatten().tolist() == [int(y[i,j]) for j in range(5) for i in range(3)]
        np.testing.assert_allclose(torch_state.detach().numpy(),np_state,rtol=1e-6,atol=1e-7)
        worst_logits = max(worst_logits,np.max(np.abs(logits.detach().numpy()-ref_logits.reshape(-1,v))))
        F.cross_entropy(logits,y.T.flatten()).backward()
        grads = numpy_grads(inputs,reference_labels,states,params,ref_logits)
        for p,g in zip(model.params,grads):
            worst_grads = max(worst_grads,np.max(np.abs(p.grad.numpy()-g)))
        norm = math.sqrt(sum((g*g).sum() for g in grads))
        observed = lesson.clipped_sgd(model.params,config.lr,config.clip)
        assert math.isclose(norm,observed,rel_tol=2e-6)
        scale = min(1,config.clip/norm) if norm else 1
        for i,g in enumerate(grads):
            params[i] -= config.lr*scale*g
        worst_params = max(worst_params,max(np.max(np.abs(p.detach().numpy()-r)) for p,r in zip(model.params,params)))
        assert all(p.grad is None for p in model.params)
    assert max(worst_logits,worst_grads,worst_params) < 1e-6
    # 输入一行的独热形式与相同权重查表。
    sample = torch.tensor([0,3,3,1])
    torch.testing.assert_close(F.one_hot(sample,v).float()@model.wx,model.wx[sample])
    # 与逐字符、单步调用的冻结评分对齐。
    short = folds[1][:36]
    total,state = 0., model.begin_state(1)
    with torch.no_grad():
        for a,b in zip(short,short[1:]):
            logits,state = model(torch.tensor([[a]]),state)
            total -= float(logits.log_softmax(1)[0,b])
    assert math.isclose(total/(len(short)-1),lesson.evaluate(model,short)['nll'],rel_tol=2e-6)
    # 生成零字符须保留全部前缀，余下步骤的采样序列固定种子。
    assert lesson.generate(model,vocab,'time',0) == 'time'
    greedy = lesson.generate(model,vocab,'time',7)
    sampled = lesson.generate(model,vocab,'time',7,2)
    assert sampled == lesson.generate(model,vocab,'time',7,2)
    assert greedy.startswith('time') and sampled.startswith('time')
    # A generated unknown token is rendered as the string <unk>.
    assert len(sampled[4:].replace('<unk>','?'))==7
    assert lesson.detached_graph_probe(folds[0],vocab)
    return dict(numpy_steps=5, logits_difference=float(worst_logits),
                gradient_difference=float(worst_grads), parameter_difference=float(worst_params))


def capture(source,path):
    out = StringIO()
    with redirect_stdout(out):
        exec(compile(source,str(path),'exec'), {'__name__':'__main__','__file__':str(path)})
    return out.getvalue()


def verify_practice():
    doc = ROOT/'docs/ch08/05_rnn_scratch.md'
    parts = []
    for page in doc.read_text(encoding='utf-8').split('<!-- pagebreak -->'):
        if re.search(r'^## (15|16|17|18|19) ',page,re.M):
            parts += re.findall(r'```python\n(.*?)\n```',page.split('<!-- side -->')[0],re.S)
    assert len(parts)==5
    text = '\n\n'.join(parts)
    path = ROOT/'.cache/8_5_follow.py'
    base = capture(text,path)
    assert '(6, 2, 3) [1, 0, 2, 1, 0, 2]' in base
    assert 'toy clip: 5.0 [-0.6, -0.8]' in base and 'trained: 12 / 12' in base and 'greedy: abcabc' in base
    versions = [
        ('hidden = 5','hidden = 3','(12, 3) (2, 3)'),
        ('step([toy],.5,2)','step([toy],.5,0)','[-1.5, -2.0]'),
        ("prefix = 'ab'","prefix = 'bc'",'greedy: bcabca'),
        ('epochs = 80','epochs = 5','trained:'),
    ]
    results = {}
    for old,new,expected in versions:
        assert text.count(old)==1
        variant = capture(text.replace(old,new),path)
        assert expected in variant
        results[new] = variant.splitlines()[-2:]
    loss = lambda s: float(re.search(r'PPL ([\d.]+)',s)[1])
    assert loss('\n'.join(results['epochs = 5'])) > loss(base)
    file = ROOT/'exercises/ch08/05_rnn_scratch.py'
    original = file.read_bytes()
    program = original.decode('utf-8')
    assert len(re.findall(r'# TODO [1-8]：',program))==8
    assert '先完成 TODO 1–4' in capture(program,file)
    refs = [
        ('encoded','F.one_hot(steps.T,v).float()'),
        ('step','torch.tanh(current @ wx + state @ wh + bh)'),
        ('score','state @ wo + bo'),
        ('labels','y.T.reshape(-1)'),
        ('norm','torch.stack([p.grad.square().sum() for p in params]).sum().sqrt()'),
        ('updated','p.add_(p.grad,alpha=-.5*scale)'),
        ('ppl','math.exp(ce)'),
        ('next_id','int(logits[-1].argmax())')]
    for name, expr in refs:
        pattern = rf'(?m)^([ \t]*){name} = None(?=  # TODO)'
        program, count = re.subn(pattern,lambda m: f'{m[1]}{name} = {expr}',program)
        assert count==1
    done = capture(program,file)
    assert '训练样本 12/12' in done and 'abc 的下一项 d' in done and original==file.read_bytes()
    return dict(default=base, variants=results, exercise_reference=done, todos=8)


def verify_metrics():
    record = json.loads((REPORT/'8_5_metrics.json').read_text(encoding='utf-8'))
    assert record['split']==[10000,3000,3000] and record['vocab_size']==28
    for row in record['formal'].values():
        assert 'failed_epoch' not in row and row['parameters']==23708 and row['updates']==800
        assert row['tokens']==896000 and row['clipped_updates']==0
        assert row['test']['tokens']==2999 and row['history'][-1]['validation']['tokens']==2999
        assert row['history'][-1]['frozen_train']['tokens']==9999
        assert all(text.startswith('time traveller') and len(text)==64 for text in row['generation'].values())
    candidates = record['validation_runs']
    assert len(candidates)==13 and all('test' not in row for row in candidates.values())
    for on, off in [('baseline','no_clip'),('relu','relu_no_clip'),('stress_relu','stress_relu_no_clip')]:
        assert {k:v for k,v in candidates[on].items() if k!='config'} == {
            k:v for k,v in candidates[off].items() if k!='config'}
    assert candidates['stress_tanh']['clipped_updates']==15
    assert candidates['stress_tanh_no_clip']['max_grad']>3000
    assert record['graph']['reuse_freed_graph']
    assert record['graph']['cut']['updates']==record['graph']['joined']['updates']==40
    initial = torch.ones((),dtype=torch.float64,requires_grad=True)
    current = initial
    for _ in range(20):
        current = torch.relu(1.5*current)
    assert math.isclose(float(torch.autograd.grad(current,initial)[0]),1.5**20)
    return dict(held_targets=2999, candidates_checked=13, relu_positive_gain_derivative=1.5**20)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = dict(experiment=verify_metrics(), independent=verify_updates(), practice=verify_practice())
    (REPORT/'8_5_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
