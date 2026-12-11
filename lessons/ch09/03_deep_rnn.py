"""9.3 堆叠两个时间递推层，比较深层 GRU/LSTM 和数据配额。"""
from collections import Counter
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch09.recurrent_lab import cli, data_folds, fit, make_model, preprocess, scratch


def manual_stack(core, x, h):
    states = list(h.unbind(0))
    outputs = []
    for frame in x:
        for layer in range(len(states)):
            wx = getattr(core,f'weight_ih_l{layer}')
            wh = getattr(core,f'weight_hh_l{layer}')
            bx = getattr(core,f'bias_ih_l{layer}')
            bh = getattr(core,f'bias_hh_l{layer}')
            frame = (frame @ wx.T + bx + states[layer] @ wh.T + bh).tanh()
            states[layer] = frame
        outputs.append(frame)
    return torch.stack(outputs), torch.stack(states)


def verify_stack():
    core = make_model('rnn',4,3,2).core.double()
    generator = torch.Generator().manual_seed(9301)
    x = torch.rand((5,2,4),generator=generator,dtype=torch.float64,requires_grad=True)
    h = torch.rand((2,2,3),generator=generator,dtype=torch.float64,requires_grad=True)
    native,end = core(x,h)
    manual,ours = manual_stack(core,x,h)
    values = (x,h,*core.parameters())
    left = torch.autograd.grad(native.square().mean()+end.square().mean(),values)
    right = torch.autograd.grad(manual.square().mean()+ours.square().mean(),values)
    chunk1,carry = core(x[:3],h)
    chunk2,final = core(x[3:],carry)
    torch.testing.assert_close(native,manual,atol=1e-13,rtol=1e-13)
    torch.testing.assert_close(torch.cat((chunk1,chunk2)),native)
    torch.testing.assert_close(final,end)
    torch.testing.assert_close(ours,end,atol=1e-13,rtol=1e-13)
    for a,b in zip(left,right):
        torch.testing.assert_close(a,b,atol=1e-13,rtol=1e-13)
    return dict(output=list(native.shape),state=list(end.shape),segmented=True,
                forward_diff=float((native-manual).detach().abs().max()),
                grad_diff=max(float((a-b).abs().max()) for a,b in zip(left,right)))


def mixture():
    # 两个合成来源，固定总训练字符数，按文档计数避免跨来源的伪转移。
    a = ['abac'*8,'acab'*8,'abac'*8,'acab'*8]
    b = ['adbc'*8,'bcad'*8,'adbc'*8,'bcad'*8]
    held = ['abac'*5+'a','adbc'*5+'a']

    def pairs(docs):
        return Counter(pair for doc in docs for pair in zip(doc,doc[1:]))

    rows = {}
    for name, docs in [('A_only',a),('mixed',a[:2]+b[:2])]:
        counts = pairs(docs)
        contexts = Counter()
        for (x,y),n in counts.items():
            contexts[x] += n
        results = []
        for doc in held:
            nll = [-math.log((counts[x,y]+1)/(contexts[x]+4)) for x,y in zip(doc,doc[1:])]
            results.append(math.exp(sum(nll)/len(nll)))
        rows[name] = dict(train_chars=sum(map(len,docs)),transitions=sum(counts.values()),
                          held_a=results[0],held_b=results[1])
    return rows


def experiment(download, quick):
    folds,vocab = data_folds(download,20000,20000)
    n = len(vocab)
    model = make_model('lstm',n,64,2)
    cases = {
        'lstm_2l_10k': (model,10000),
        'gru_2l_10k': (make_model('gru',n,64,2),10000),
        'lstm_1l_10k': (make_model('lstm',n,64,1),10000),
        'lstm_2l_20k': (make_model('lstm',n,64,2),20000),
    }
    rows = {name:fit(m,folds[0][:size],folds[1],vocab,updates=8 if quick else 240)
            for name,(m,size) in cases.items()}
    rows['lstm_2l_10k']['test'] = scratch.evaluate(model,folds[2])
    return dict(models=rows,stack=verify_stack(),mixture=mixture(),
                held_intervals=[[20000,23000],[23000,26000]])


if __name__=='__main__':
    cli('9_3',experiment)
