"""9.4 前向后向动态规划、双向 RNN 和未来信息。"""
from itertools import product
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.nn import functional as F

from lessons.ch09.chapter_cli import run


def hmm():
    initial = torch.tensor([.6, .4], dtype=torch.float64)
    transition = initial.new_tensor([[.7, .3], [.2, .8]])
    emission = initial.new_tensor([[.9, .1], [.2, .8]])
    observations, hole = [0, 0, 1, 1, 0], 2

    factors = emission[:, observations].T.clone()
    factors[hole] = 1
    left = [initial]
    for evidence in factors[:-1]:
        left.append((left[-1] * evidence) @ transition)
    right = [torch.ones_like(initial)]
    for evidence in factors[1:].flip(0):
        right.append(transition @ (evidence * right[-1]))
    right.reverse()

    mass = left[hole] * right[hole]
    marginal = (mass / mass.sum()) @ emission
    forward_only = (left[hole] / left[hole].sum()) @ emission
    brute = torch.zeros_like(initial)
    for guess, states in product(range(2), product(range(2), repeat=len(observations))):
        first = states[0]
        joint = initial[first] * factors[0, first]
        for t, (prev, current) in enumerate(zip(states, states[1:]), 1):
            evidence = emission[current, guess] if t == hole else factors[t, current]
            joint = joint * transition[prev, current] * evidence
        brute[guess] += joint
    brute /= brute.sum()
    torch.testing.assert_close(marginal, brute, atol=1e-14, rtol=1e-14)
    return dict(left=left[hole].tolist(), right=right[hole].tolist(),
                forward_only=forward_only.tolist(), posterior=marginal.tolist(), enumeration=brute.tolist())


def verify_directions():
    torch.manual_seed(9401)
    core = nn.RNN(3, 4, bidirectional=True, dtype=torch.float64)
    forward = nn.RNN(3, 4, dtype=torch.float64)
    reverse = nn.RNN(3, 4, dtype=torch.float64)
    for model, suffix in [(forward, ''), (reverse, '_reverse')]:
        model.load_state_dict({name: getattr(core, name + suffix) for name, _ in model.named_parameters()})
    x = torch.randn(6, 2, 3, dtype=torch.float64)
    y, end = core(x)
    left, last_left = forward(x)
    flipped, last_right = reverse(x.flip(0))
    expected = torch.cat((left, flipped.flip(0)), dim=-1)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(end, torch.cat((last_left, last_right)))
    changed = x.clone()
    changed[-1] += 2
    delta = (core(changed)[0][2] - y[2]).abs()
    assert float(delta[:, :4].max()) == 0 and float(delta[:, 4:].max()) > 0
    separate_wider = nn.RNN(3, 6, dtype=torch.float64)
    uneven = torch.cat((left, separate_wider(x.flip(0))[0].flip(0)), dim=-1)
    deep = nn.RNN(3, 4, 2, bidirectional=True, dtype=torch.float64)
    dy, ds = deep(x)
    return dict(output=list(y.shape), end=list(end.shape),
                maximum_error=float((y-expected).detach().abs().max()),
                future_delta=[float(delta[:, :4].detach().max()), float(delta[:, 4:].detach().max())],
                uneven_shape=list(uneven.shape), deep_output=list(dy.shape),
                deep_end=list(ds.shape), layer_2_input=list(deep.weight_ih_l1.shape))


def samples(n, seed):
    generator = torch.Generator().manual_seed(seed)
    # 同一前缀严格配对两种类别，只在标记的右方给出线索。
    distractors = torch.randint(0, 4, (n//2, 2), generator=generator).repeat_interleave(2, 0)
    labels = torch.arange(2).repeat(n//2)
    marker = torch.full((n, 1), 4)
    future = (labels+5).unsqueeze(1)
    ids = torch.cat((distractors, marker, future), dim=1)
    order = torch.randperm(n, generator=generator)
    return F.one_hot(ids[order], 7).float(), labels[order]


class Tagger(nn.Module):
    def __init__(self, bidirectional, width):
        super().__init__()
        self.core = nn.GRU(7, width, bidirectional=bidirectional, batch_first=True)
        self.head = nn.Linear(width*(2 if bidirectional else 1), 2)

    def forward(self, x):
        return self.head(self.core(x)[0][:, 2])


def tagging(quick):
    x, y = samples(512, 9402)
    val, vy = samples(128, 9403)
    test, ty = samples(128, 9404)
    rows = {}
    for key, direction, width in [('forward', False, 8), ('both', True, 8), ('forward_wide', False, 16)]:
        torch.manual_seed(9405)
        net = Tagger(direction, width)
        opt = torch.optim.Adam(net.parameters(), lr=.02)
        sampler = torch.Generator().manual_seed(9406)
        for _ in range(8 if quick else 120):
            pick = torch.randint(len(y), (32,), generator=sampler)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[pick]), y[pick]).backward()
            opt.step()
        with torch.no_grad():
            a = float((net(val).argmax(1) == vy).float().mean())
            b = float((net(test).argmax(1) == ty).float().mean()) if key in ('forward', 'both') else None
        rows[key] = dict(parameters=sum(p.numel() for p in net.parameters()), validation_accuracy=a, test_accuracy=b)
    return rows


def experiment(args):
    dp = hmm()
    directions = verify_directions()
    tags = tagging(args.quick)
    # 均匀独立的二元序列上，偷看 x[t+1] 并复制它可得 100%。
    # 正常单向预测的最优期望准确率是 50%，最优 PPL 为 2。
    leak = dict(causal_expected_accuracy=.5, causal_ppl=2., future_copy_accuracy=1.)
    return dict(summary={'HMM 填空后验': dp['posterior'],
                         '单向/双向测试准确率': [tags[k]['test_accuracy'] for k in ('forward', 'both')]},
                hmm=dp, directions=directions, tags=tags, leakage=leak,
                train=512, validation=128, test=128, updates=8 if args.quick else 120)


if __name__ == '__main__':
    run('9.4', experiment, '双向循环神经网络')
