"""9.2 长短期记忆网络，从双状态递推到字符、单词和连续值预测。"""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from lessons.ch09.recurrent_lab import LanguageModel, cli, data_folds, fit, make_model, preprocess, scratch, sequence


class LSTMLoop(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.input_map = nn.Linear(d,4*h)
        self.hidden_map = nn.Linear(h,4*h)

    def forward(self, x, state):
        h,c = state[0][0],state[1][0]
        hidden = []
        for frame in self.input_map(x):
            i,f,g,o = (frame+self.hidden_map(h)).chunk(4,dim=-1)
            c = f.sigmoid()*c+i.sigmoid()*g.tanh()
            h = o.sigmoid()*c.tanh()
            hidden.append(h)
        return torch.stack(hidden),(h.unsqueeze(0),c.unsqueeze(0))


def mapped_lstm(native):
    model = LanguageModel(LSTMLoop(native.size,native.hidden),native.size,native.hidden,lstm=True).to(native.head.weight.dtype)
    with torch.no_grad():
        for path,prefix in [(model.core.input_map,'ih'),(model.core.hidden_map,'hh')]:
            path.weight.copy_(getattr(native.core,f'weight_{prefix}_l0'))
            path.bias.copy_(getattr(native.core,f'bias_{prefix}_l0'))
        model.head.load_state_dict(native.head.state_dict())
    return model


def verify_mapping():
    native = make_model('lstm',4,3).double()
    manual = mapped_lstm(native)
    ids = torch.tensor([[0,1,2,3],[1,0,3,2]])
    values = []
    for model in (native,manual):
        h0 = torch.arange(6,dtype=torch.float64).reshape(1,2,3)/7
        c0 = torch.flip(h0,dims=(-1,))/2
        h0.requires_grad_()
        c0.requires_grad_()
        y,(h,c) = model(ids,(h0,c0))
        (y.square().mean()+h.square().mean()+c.square().mean()).backward()
        values.append((y.detach(),h.detach(),c.detach(),h0.grad,c0.grad))
    errors = []
    for a,b in zip(*values):
        torch.testing.assert_close(a,b,atol=1e-13,rtol=1e-13)
        errors.append(float((a-b).abs().max()))
    manual_core = manual.core
    pairs = [(native.core.weight_ih_l0,manual_core.input_map.weight),
             (native.core.weight_hh_l0,manual_core.hidden_map.weight),
             (native.core.bias_ih_l0,manual_core.input_map.bias),
             (native.core.bias_hh_l0,manual_core.hidden_map.bias),
             (native.head.weight,manual.head.weight),(native.head.bias,manual.head.bias)]
    for a,b in pairs:
        torch.testing.assert_close(a.grad,b.grad,atol=1e-13,rtol=1e-13)
    return dict(logits=errors[0],hidden=errors[1],cell=errors[2],initial_h_grad=errors[3],
                initial_c_grad=errors[4],parameter_grad=max(float((a.grad-b.grad).abs().max()) for a,b in pairs))


def cell_probe():
    c_values = []
    for forget in (.5,.9,.99,1.):
        c0 = torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        c = c0
        for _ in range(20):
            c = forget*c+.8*.9
        direct, = torch.autograd.grad(c,c0)
        c_values.append(dict(forget=forget,cell=float(c.detach()),hidden=float(.5*c.detach().tanh()),
                             gradient=float(direct)))
    return c_values


def word_probe(quick):
    sentences = ['time moves slowly','time moves forward','light moves quickly','time moves forward']
    words = [s.split() for s in sentences]
    vocab = preprocess.Vocab(words,reserved=['<bos>','<eos>'])
    ids = torch.tensor([vocab[['<bos>',*row,'<eos>']] for row in words])
    model = make_model('lstm',len(vocab),16)
    optimizer = torch.optim.Adam(model.parameters(),lr=.03,foreach=False)
    for _ in range(12 if quick else 100):
        optimizer.zero_grad(set_to_none=True)
        scores,_ = model(ids[:,:-1],model.begin_state(len(ids)))
        nn.functional.cross_entropy(scores,ids[:,1:].T.reshape(-1)).backward()
        optimizer.step()
    result = ['<bos>','time']
    with torch.no_grad():
        state = model.begin_state(1)
        scores,state = model(torch.tensor([vocab[result]]),state)
        for _ in range(5):
            idx = int(scores[-1].argmax())
            token = vocab.to_tokens(idx)
            result.append(token)
            if token=='<eos>':
                break
            scores,state = model(torch.tensor([[idx]]),state)
    return dict(vocab=vocab.idx_to_token,prediction=result,training_targets=int(ids[:,1:].numel()),
                label_shape=list(ids[:,1:].shape))


class ForecastLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.LSTM(1,8,batch_first=True,dtype=torch.float64)
        self.head = nn.Linear(8,1,dtype=torch.float64)

    def forward(self, windows):
        states,_ = self.core(windows.unsqueeze(-1))
        return self.head(states[:,-1])


def forecast():
    _,clean,values = sequence.make_series()
    x,y,t = sequence.windows(values,4)
    train = t<=sequence.TRAIN_END
    test = t>sequence.VAL_END
    origins = sequence.split_origins(sequence.VAL_END,sequence.TOTAL)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9201)
        model = ForecastLSTM()
    history = sequence.fit(model,x[train],y[train])
    with torch.no_grad():
        rolling = sequence.metrics(model(x[test]),y[test])
        closed = sequence.rollout(model,sequence.gather(values,origins,4),64)
    return dict(updates=history[-1]['updates'],test=rolling,
                closed=sequence.horizon_rows(closed,values,clean,origins))


@torch.inference_mode()
def inference_probe(vocab_size):
    batch, steps, hidden = 32, 35, 64
    ids = torch.arange(batch * steps).reshape(batch, steps) % vocab_size
    rows = {}
    for kind, gates in [('rnn', 1), ('gru', 3), ('lstm', 4)]:
        model = make_model(kind, vocab_size, hidden).eval()
        state = model.begin_state(batch)
        for _ in range(10):
            model(ids, state)
        blocks = []
        repetitions = 40
        for _ in range(5):
            start = perf_counter()
            for _ in range(repetitions):
                model(ids, state)
            blocks.append((perf_counter() - start) * 1000 / repetitions)
        rows[kind] = dict(
            core_macs_per_position=gates * hidden * (vocab_size + hidden),
            readout_macs_per_position=hidden * vocab_size,
            milliseconds_per_batch=median(blocks),
            block_milliseconds_per_batch=blocks,
        )
    return dict(batch=batch, steps=steps, hidden=hidden, warmup=10,
                calls_per_block=repetitions, models=rows)


def experiment(download, quick):
    folds,vocab = data_folds(download)
    primary = make_model('lstm',len(vocab),64)
    cases = {
        'lstm': (primary,240,.008),
        'manual': (mapped_lstm(primary),240,.008),
        'rnn': (make_model('rnn',len(vocab),64),240,.008),
        'gru': (make_model('gru',len(vocab),64),240,.008),
        'lstm_120': (make_model('lstm',len(vocab),64),120,.008),
        'lower_lr': (make_model('lstm',len(vocab),64),120,.004),
    }
    rows = {name:fit(model,folds[0],folds[1],vocab,updates=8 if quick else budget,lr=lr)
            for name,(model,budget,lr) in cases.items()}
    rows['lstm']['test'] = scratch.evaluate(primary,folds[2])
    return dict(models=rows,mapping=verify_mapping(),cell=cell_probe(),
                words=word_probe(quick),regression=forecast(),
                inference=inference_probe(len(vocab)))


if __name__=='__main__':
    cli('9_2',experiment)
