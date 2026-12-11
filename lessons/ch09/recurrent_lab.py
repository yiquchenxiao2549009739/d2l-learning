"""第9章的共用字符实验协议，沿用第8章数据、评分和预热。"""
import argparse
from importlib import import_module
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'reports/ch09'
scratch = import_module('lessons.ch08.05_rnn_scratch')
sequence = import_module('lessons.ch08.01_sequence_models')
preprocess = scratch.data.preprocess
SEED = 9101


class LanguageModel(nn.Module):
    def __init__(self, core, size, hidden, layers=1, lstm=False):
        super().__init__()
        self.core = core
        self.head = nn.Linear(hidden, size)
        self.size = size
        self.layers = layers
        self.hidden = hidden
        self.lstm = lstm

    def begin_state(self, batch):
        h = self.head.weight.new_zeros(self.layers, batch, self.hidden)
        return (h, torch.zeros_like(h)) if self.lstm else h

    def forward(self, ids, state):
        inputs = F.one_hot(ids.T, self.size).to(self.head.weight.dtype)
        hidden, state = self.core(inputs, state)
        return self.head(hidden.flatten(0,1)), state


def make_model(kind, vocab, hidden, layers=1):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        core = {'rnn':nn.RNN, 'gru':nn.GRU, 'lstm':nn.LSTM}[kind](vocab, hidden, num_layers=layers)
        return LanguageModel(core,vocab,hidden,layers,kind=='lstm')


def detach_state(state):
    if isinstance(state,tuple):
        return tuple(value.detach() for value in state)
    return state.detach()


def data_folds(download, train_size=10000, held_start=10000):
    raw = preprocess.checked_bytes(download)
    corpus, vocab = preprocess.load_corpus_time_machine(-1, raw)
    return (corpus[:train_size],corpus[held_start:held_start+3000],
            corpus[held_start+3000:held_start+6000]),vocab


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit(model, train, validation, vocab, *, updates=240, lr=.008, steps=35, batch=32):
    """固定更新数对照。逐轮换行分区，每个更新组只接同一行的状态。"""
    loader = scratch.data.SeqDataLoader(train,vocab,batch,steps,seed=scratch.LOADER_SEED)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr,foreach=False)
    tokens = completed = epochs = clipped = 0
    train_seconds = 0.
    trace = []
    while completed<updates:
        epochs += 1
        state = model.begin_state(batch)
        since_checkpoint, total = 0,0.
        model.train()
        started = perf_counter()
        for x,y in loader:
            state = detach_state(state)
            logits,state = model(x,state)
            labels = y.T.reshape(-1)
            loss = F.cross_entropy(logits,labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            clipped += int(norm>1.)
            optimizer.step()
            tokens += labels.numel()
            since_checkpoint += labels.numel()
            total += float(loss.detach())*labels.numel()
            completed += 1
            if completed==updates:
                break
        train_seconds += perf_counter()-started
        if not since_checkpoint:
            raise ValueError('训练数据不足一个完整批次')
        if epochs==1 or epochs%5==0 or completed==updates:
            model.eval()
            trace.append(dict(epoch=epochs,updates=completed,tokens=tokens,
                              online_ppl=math.exp(total/since_checkpoint),validation=scratch.evaluate(model,validation)))
    return dict(parameters=count(model),updates=completed,epochs=epochs,training_seconds=train_seconds,clipped=clipped,
                train_chars=len(train),batch_size=batch,num_steps=steps,lr=lr,trace=trace,
                generation=scratch.generate(model,vocab,'time traveller',40))


def report_path(section):
    return REPORT/f'{section}_metrics.json'


def cli(section, runner, extra=None):
    parser = argparse.ArgumentParser(description=f'{section.replace("_",".")} 教材实验')
    parser.add_argument('--guided',action='store_true')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--quick',action='store_true',help='用短预算检查流程')
    flags = parser.parse_args()
    if flags.quick and flags.record:
        parser.error('--quick 用于短跑，请省略 --record')
    torch.set_num_threads(1)
    measured = runner(flags.download, flags.quick)
    if flags.record:
        REPORT.mkdir(parents=True,exist_ok=True)
        scratch.save(report_path(section),json.dumps(measured,ensure_ascii=False,indent=2,allow_nan=False))
    if flags.guided:
        for name,row in measured['models'].items():
            print(f"{name}: {row['parameters']} 个参数, {row['updates']} 次更新, "
                  f"验证 PPL {row['trace'][-1]['validation']['perplexity']:.6f}, "
                  f"训练 {row['training_seconds']:.3f} s")
            print(row['generation'])
        if extra:
            extra(measured)
    else:
        print(json.dumps(measured,ensure_ascii=False,indent=2,allow_nan=False))
