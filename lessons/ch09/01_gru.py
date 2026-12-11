"""9.1 教材 GRU 与 PyTorch 门乘法位置对照。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from lessons.ch09.recurrent_lab import LanguageModel, cli, data_folds, fit, make_model, scratch


class GRULoop(nn.Module):
    def __init__(self, d, h, *, reset_after=False, omit=None):
        super().__init__()
        self.input_map = nn.Linear(d,3*h)
        self.hidden_map = nn.Linear(h,3*h)
        self.reset_after = reset_after
        self.omit = omit

    def forward(self, x, state):
        h = state[0]
        recurrent_weight, recurrent_bias = self.hidden_map.weight, self.hidden_map.bias
        w_n, b_n = recurrent_weight.chunk(3)[2], recurrent_bias.chunk(3)[2]
        result = []
        for frame in self.input_map(x):
            ir, iz, inn = frame.chunk(3,dim=-1)
            hr, hz, hn = self.hidden_map(h).chunk(3,dim=-1)
            r, z = (ir+hr).sigmoid(), (iz+hz).sigmoid()
            if self.omit=='reset':
                r = torch.ones_like(r)
            rec = r*hn if self.reset_after else (r*h) @ w_n.T + b_n
            n = (inn+rec).tanh()
            h = n if self.omit=='update' else z*h+(1-z)*n
            result.append(h)
        return torch.stack(result), h.unsqueeze(0)


def mapped_gru(native, *, reset_after, omit=None):
    model = LanguageModel(GRULoop(native.size,native.hidden,reset_after=reset_after,omit=omit),
                          native.size,native.hidden).to(native.head.weight.dtype)
    with torch.no_grad():
        for path, prefix in [(model.core.input_map,'ih'),(model.core.hidden_map,'hh')]:
            path.weight.copy_(getattr(native.core,f'weight_{prefix}_l0'))
            path.bias.copy_(getattr(native.core,f'bias_{prefix}_l0'))
        model.head.load_state_dict(native.head.state_dict())
    return model


def verify_gate_order():
    net = make_model('gru',4,3).double()
    same = mapped_gru(net,reset_after=True)
    textbook = mapped_gru(net,reset_after=False)
    x = torch.tensor([[0,1,2,3],[1,0,3,2]])
    h = torch.arange(6,dtype=torch.float64).reshape(1,2,3)/5
    with torch.no_grad():
        native, hn = net(x,h)
        manual, hm = same(x,h)
        other,_ = textbook(x,h)
    torch.testing.assert_close(native,manual,atol=1e-13,rtol=1e-13)
    torch.testing.assert_close(hn,hm,atol=1e-13,rtol=1e-13)
    # 只保留最后坐标，矩阵明显混合坐标，能检查门的位置。
    old = torch.tensor([1.,2.])
    reset = torch.tensor([0.,1.])
    weight = torch.tensor([[1.,2.],[3.,4.]])
    return dict(equivalent_abs=float((native-manual).abs().max()),
                reset_order_abs=float((native-other).abs().max()),
                before=((reset*old) @ weight).tolist(), after=(reset*(old @ weight)).tolist())


def memory_probe():
    rows = []
    for keep in (.2,.8,.95,1.):
        h = torch.tensor(.6,dtype=torch.float64,requires_grad=True)
        current = h
        for _ in range(20):
            current = keep*current+(1-keep)*(-.25)
        grad, = torch.autograd.grad(current,h)
        rows.append(dict(keep=keep,last=float(current.detach()),direct_gradient=float(grad)))
    return rows


def experiment(download, quick):
    folds,vocab = data_folds(download)
    n = len(vocab)
    primary = make_model('gru',n,64)
    cases = {
        'gru': (primary,240,35,.008),
        'rnn': (make_model('rnn',n,64),240,35,.008),
        'textbook': (mapped_gru(primary,reset_after=False),240,35,.008),
        'omit_reset': (mapped_gru(primary,reset_after=False,omit='reset'),120,35,.008),
        'omit_update': (mapped_gru(primary,reset_after=False,omit='update'),120,35,.008),
        'textbook_120': (mapped_gru(primary,reset_after=False),120,35,.008),
        'short_window': (make_model('gru',n,64),120,20,.008),
        'gru_120': (make_model('gru',n,64),120,35,.008),
    }
    rows = {}
    for name,(model,steps,window,lr) in cases.items():
        rows[name] = fit(model,folds[0],folds[1],vocab,updates=8 if quick else steps,lr=lr,steps=window)
    rows['gru']['test'] = scratch.evaluate(primary,folds[2])
    return dict(models=rows,gate_order=verify_gate_order(),memory=memory_probe())


if __name__=='__main__':
    cli('9_1',experiment)
