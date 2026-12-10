"""8.4 循环神经网络：状态、字符形状与延迟记忆对照。"""
import argparse
from importlib import import_module
from itertools import product
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F


data = import_module('.03_language_models', __package__) if __package__ else import_module('03_language_models')
REPORT = Path(__file__).resolve().parents[2] / 'reports/ch08/8_4_metrics.json'
SEED = 8401
DTYPE = torch.float64
DEFAULT_UPDATES = 120


class SimpleRNN(nn.Module):
    """(B,T,d) 输入，(B,T,q) 得分，(B,T,h) 状态轨迹。"""

    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.input_map = nn.Linear(inputs, hidden, dtype=DTYPE)
        self.memory_map = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        self.output_map = nn.Linear(hidden, outputs, dtype=DTYPE)

    def forward(self, x, state=None, *, reset_each=False):
        # 每条行流各有一个状态。整批共享网络参数。
        if state is None:
            state = x.new_zeros(x.shape[0], self.memory_map.out_features)
        states = []
        for current in x.unbind(dim=1):
            previous = torch.zeros_like(state) if reset_each else state
            state = torch.tanh(self.input_map(current) + self.memory_map(previous))
            states.append(state)
        history = torch.stack(states, dim=1)
        return self.output_map(history), history


def make_model(inputs, hidden, outputs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return SimpleRNN(inputs, hidden, outputs)


def one_hot(ids, size):
    return F.one_hot(ids, num_classes=size).to(dtype=DTYPE)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def concat_example():
    x = torch.tensor([[1.0], [2.0], [3.0]], dtype=DTYPE)
    h = torch.arange(12, dtype=DTYPE).reshape(3, 4) / 8
    wx = torch.tensor([[1.0, -1.0, 2.0, -2.0]], dtype=DTYPE)
    wh = torch.diag(torch.tensor([.5, 1, -.5, 2], dtype=DTYPE))
    separate = x @ wx + h @ wh
    joined = torch.cat((x, h), dim=1) @ torch.cat((wx, wh), dim=0)
    return dict(x=x.tolist(), h=h.tolist(), wx=wx.tolist(), wh=wh.tolist(),
                separate=separate.tolist(), max_difference=float((separate-joined).abs().max()))


def scalar_trace():
    """两条序列第二步起输入相同，观察早期状态的影响。"""
    inputs = torch.tensor([[1, 0, 0, 0, 0], [-1, 0, 0, 0, 0]], dtype=DTYPE)
    previous = torch.zeros(2, dtype=DTYPE)
    trace = []
    for current in inputs.unbind(dim=1):
        previous = torch.tanh(current + .8 * previous)
        trace.append(previous)
    states = torch.stack(trace, dim=1)
    probs = torch.stack((-states, states), dim=-1).softmax(dim=-1)
    return dict(inputs=inputs.tolist(), states=states.tolist(), probability_of_one=probs[..., 1].tolist())


def gradient_trace():
    """零输入、零不动点上的局部梯度。"""
    rows = []
    for gain, steps in product((.5, 1.0, 1.5), (1, 5, 10, 20, 40)):
        initial = torch.zeros((), dtype=DTYPE, requires_grad=True)
        current = initial
        for _ in range(steps):
            current = torch.tanh(gain * current)
        derivative, = torch.autograd.grad(current, initial)
        rows.append(dict(gain=gain, steps=steps, autograd=float(derivative), analytic=gain**steps))
    return rows


@torch.no_grad()
def character_example(download=False):
    loader, vocab = data.load_data_time_machine(32, 35, seed=SEED, download=download)
    x, y = next(iter(loader))
    size = len(vocab)
    model = make_model(size, 8, size)
    encoded = one_hot(x, size)
    logits, history = model(encoded)
    loss = F.cross_entropy(logits.reshape(-1, size), y.reshape(-1))
    uniform = F.cross_entropy(torch.zeros_like(logits).reshape(-1, size), y.reshape(-1))
    return dict(input_shape=list(x.shape), encoded_shape=list(encoded.shape),
                hidden_shape=list(history.shape), logits_shape=list(logits.shape), parameters=count_parameters(model),
                labels=y.numel(), first_x=''.join(vocab.to_tokens(x[0, :10].tolist())),
                first_y=''.join(vocab.to_tokens(y[0, :10].tolist())),
                initial_loss=float(loss), initial_ppl=math.exp(float(loss)),
                uniform_loss=float(uniform), uniform_ppl=math.exp(float(uniform)))


def delayed_data():
    """同一个五步干扰后缀与两个早期标记各配一次。按后缀切分。"""
    suffixes = list(product((2, 3), repeat=5))
    test_ids = sorted(random.Random(8402).sample(range(len(suffixes)), 8))
    train_ids = [i for i in range(len(suffixes)) if i not in test_ids]

    def batch(indices):
        x = torch.tensor([(bit, *suffixes[i]) for i in indices for bit in (0, 1)])
        y = torch.tensor([bit for _ in indices for bit in (0, 1)])
        return one_hot(x, 4), y

    return batch(train_ids), batch(test_ids), test_ids


@torch.no_grad()
def score_delayed(model, x, labels, reset_each=False):
    scores, _ = model(x, reset_each=reset_each)
    last = scores[:, -1]
    correct = int(last.argmax(dim=-1).eq(labels).sum())
    loss = float(F.cross_entropy(last, labels))
    # 同一后缀的两条样本，在最后一步得到的正类概率差。
    paired = last.softmax(dim=-1)[:, 1].reshape(-1, 2)
    return dict(loss=loss, correct=correct, count=labels.numel(),
                mean_pair_gap=float((paired[:, 1]-paired[:, 0]).abs().mean()))


def delayed_experiment(updates):
    (x, y), (tx, ty), test_ids = delayed_data()
    results = {}
    for name, reset in [('recurrent', False), ('reset_each', True)]:
        model = make_model(4, 8, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=.03)
        curve = [dict(update=0, **score_delayed(model, x, y, reset))]
        for step in range(1, updates+1):
            optimizer.zero_grad()
            scores, _ = model(x, reset_each=reset)
            F.cross_entropy(scores[:, -1], y).backward()
            optimizer.step()
            if step % 5 == 0 or step == updates:
                curve.append(dict(update=step, **score_delayed(model, x, y, reset)))
        results[name] = dict(train=curve, test=score_delayed(model, tx, ty, reset))
        if not reset:
            results[name]['test_with_state_removed'] = score_delayed(model, tx, ty, True)
    return dict(train_examples=len(y), test_examples=len(ty), test_suffix_ids=test_ids, parameters=count_parameters(model),
                steps=6, updates=updates, lr=.03, results=results)


def experiment(updates=DEFAULT_UPDATES, download=False):
    return dict(concat=concat_example(), scalar=scalar_trace(), gradient=gradient_trace(),
                characters=character_example(download), delayed=delayed_experiment(updates))


def save(text):
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=REPORT.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(text + '\n')
        temp.replace(REPORT)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guided', action='store_true')
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--download', action='store_true', help='缺失时取得教材语料')
    parser.add_argument('--updates', type=int, default=DEFAULT_UPDATES)
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error('updates 必须为正整数')
    if args.record and args.updates != DEFAULT_UPDATES:
        parser.error('修改 updates 时请省略 --record')
    torch.set_num_threads(1)
    result = experiment(args.updates, args.download)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.record:
        save(output)
    if not args.guided:
        print(output)
        return
    chars = result['characters']
    print('矩阵拼接差', result['concat']['max_difference'])
    print('字符输入、状态、得分形状', chars['input_shape'], chars['hidden_shape'], chars['logits_shape'])
    print('首行字符窗前10项', repr(chars['first_x']), '->', repr(chars['first_y']))
    print(f"未训练字符 PPL {chars['initial_ppl']:.6f}，均匀参照 {chars['uniform_ppl']:.6f}")
    for name, row in result['delayed']['results'].items():
        score = row['test']
        print(f"{name} 更新 {args.updates} 次，测试 {score['correct']}/{score['count']}，CE {score['loss']:.6f}")
    ablated = result['delayed']['results']['recurrent']['test_with_state_removed']
    print(f"使用同一组训练后参数并切断状态，测试 {ablated['correct']}/{ablated['count']}")


if __name__ == '__main__':
    main()
