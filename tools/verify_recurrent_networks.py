"""重跑 8.4 手册片段，并独立核对循环前向与更新。"""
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
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
lesson = import_module('lessons.ch08.04_recurrent_neural_networks')
REPORT = ROOT / 'reports/ch08'


def verify_formula(record):
    part = record['concat']
    separate = np.array(part['x']) @ np.array(part['wx']) + np.array(part['h']) @ np.array(part['wh'])
    np.testing.assert_array_equal(separate, part['separate'])
    assert part['max_difference'] == 0
    for row, predicted, states in zip(record['scalar']['inputs'],
                                      record['scalar']['probability_of_one'],
                                      record['scalar']['states']):
        h = 0.0
        for x, p, observed in zip(row, predicted, states):
            h = math.tanh(x + .8*h)
            assert abs(h-observed) < 1e-14 and abs(p - 1/(1+math.exp(-2*h))) < 1e-14
    gradient = 0.0
    for row in record['gradient']:
        expected = row['gain']**row['steps']
        gradient = max(gradient, abs(row['autograd']/expected-1))
    assert gradient < 1e-13
    return gradient


def framework_and_batches():
    loader, vocab = lesson.data.load_data_time_machine(32, 35, seed=lesson.SEED)
    (x, y), (x_next, _) = list(loader)[:2]
    assert torch.equal(x[:, 1:], y[:, :-1]) and torch.equal(y[:, -1], x_next[:, 0])
    z = lesson.one_hot(x[:2, :6], len(vocab)).requires_grad_()
    same = z.detach().clone().requires_grad_()
    model = lesson.make_model(len(vocab), 8, len(vocab))
    ref = nn.RNN(len(vocab), 8, batch_first=True, dtype=torch.float64)
    head = nn.Linear(8, len(vocab), dtype=torch.float64)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(model.input_map.weight)
        ref.weight_hh_l0.copy_(model.memory_map.weight)
        ref.bias_ih_l0.copy_(model.input_map.bias)
        ref.bias_hh_l0.zero_()
        head.load_state_dict(model.output_map.state_dict())
    ref_h, _ = ref(same)
    ref_logits = head(ref_h)
    logits, h = model(z)
    targets = y[:2,:6].reshape(-1)
    for prediction in (logits, ref_logits):
        nn.functional.cross_entropy(prediction.reshape(-1, len(vocab)), targets).backward()
    pairs = [(h, ref_h), (logits, ref_logits), (z.grad,same.grad),
             (model.input_map.weight.grad, ref.weight_ih_l0.grad),
             (model.input_map.bias.grad, ref.bias_ih_l0.grad),
             (model.memory_map.weight.grad, ref.weight_hh_l0.grad),
             (model.output_map.weight.grad, head.weight.grad),
             (model.output_map.bias.grad, head.bias.grad)]
    error = max(float((a.detach()-b.detach()).abs().max()) for a, b in pairs)
    assert error < 1e-12
    assert lesson.count_parameters(model) == 548
    with torch.no_grad():
        early, head_state = model(z[:, :3])
        later, _ = model(z[:, 3:], head_state[:, -1])
        torch.testing.assert_close(torch.cat((early, later), dim=1), logits)
    return error


def forward(params, x, y, reset):
    wx, bh, wh, wy, by = params
    h = np.zeros((len(x), len(bh)))
    pairs = []
    for sample in x.transpose(1, 0, 2):
        previous = np.zeros_like(h) if reset else h
        h = np.tanh(sample@wx.T+previous@wh.T+bh)
        pairs.append((h, previous))
    logits = h@wy.T+by
    z = logits-logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)),y]).mean()
    return pairs, p, loss


def analytical_grads(params, x, y, reset):
    wx, bh, wh, wy, by = params
    pairs, probs, _ = forward(params, x, y, reset)
    probs[np.arange(len(y)),y] -= 1
    dz = probs/len(y)
    dh = dz@wy
    grad_wy, grad_by = dz.T@pairs[-1][0], dz.sum(axis=0)
    grad_wx, grad_wh, grad_bh = np.zeros_like(wx), np.zeros_like(wh), np.zeros_like(bh)
    for time in range(x.shape[1]-1, -1, -1):
        h, previous = pairs[time]
        da = dh*(1-h*h)
        grad_bh += da.sum(axis=0)
        grad_wx += da.T@x[:, time]
        grad_wh += da.T@previous
        dh = np.zeros_like(dh) if reset else da@wh
    return grad_wx, grad_bh, grad_wh, grad_wy, grad_by


def verify_replay(record):
    training, held, patterns = lesson.delayed_data()
    x, y = (a.numpy() for a in training)
    tx, ty = (a.numpy() for a in held)
    assert x.shape == (48,6,4) and tx.shape == (16,6,4)
    assert (tx[::2,1:] == tx[1::2,1:]).all() and (ty[::2] == 0).all() and (ty[1::2] == 1).all()
    assert not {tuple(row) for row in x[:,1:].argmax(2)} & {tuple(row) for row in tx[:,1:].argmax(2)}
    assert patterns == record['test_suffix_ids']
    maximum = 0.0
    for name, reset in [('recurrent', False), ('reset_each', True)]:
        model = lesson.make_model(4, 8, 2)
        params = [p.detach().numpy().copy() for p in model.parameters()]
        assert lesson.count_parameters(model) == record['parameters'] == 122
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        saved = {row['update']:row for row in record['results'][name]['train']}
        for step in range(record['updates']+1):
            if step in saved:
                _, probs, ce = forward(params,x,y,reset)
                maximum = max(maximum, abs(ce-saved[step]['loss']))
                assert int((probs.argmax(1) == y).sum()) == saved[step]['correct']
            if step == record['updates']:
                break
            for i, g in enumerate(analytical_grads(params,x,y,reset)):
                m[i] = .9*m[i]+.1*g
                v[i] = .999*v[i]+.001*g*g
                mh = m[i]/(1-.9**(step+1))
                vh = v[i]/(1-.999**(step+1))
                params[i] -= record['lr']*mh/(np.sqrt(vh)+1e-8)
        checks = [(reset, record['results'][name]['test'])]
        if not reset:
            checks.append((True, record['results'][name]['test_with_state_removed']))
        for mode, expected in checks:
            _, probs, ce = forward(params,tx,ty,mode)
            maximum = max(maximum, abs(ce-expected['loss']))
            assert int((probs.argmax(1) == ty).sum()) == expected['correct']
            gap = np.abs(probs[1::2,1]-probs[::2,1]).mean()
            assert abs(gap-expected['mean_pair_gap']) < 1e-10
    assert maximum < 1e-10
    return maximum


def capture(text, path):
    buffer = StringIO()
    with redirect_stdout(buffer):
        exec(compile(text, str(path), 'exec'), {'__name__':'__main__','__file__':str(path)})
    return buffer.getvalue()


def practice():
    doc = ROOT/'docs/ch08/04_recurrent_neural_networks.md'
    blocks = []
    for page in doc.read_text(encoding='utf-8').split('<!-- pagebreak -->'):
        if re.search(r'^## 1[2-6] ', page, re.M):
            blocks.extend(re.findall(r'```python\n(.*?)\n```',page.split('<!-- side -->')[0],re.S))
    assert len(blocks) == 5
    joined = '\n\n'.join(blocks)
    path = ROOT/'.cache/8_4_follow.py'
    observed = capture(joined,path)
    assert "alphabet: acehimn" in observed and 'uniform: 1.945910 7.000000' in observed
    assert 'trained: achine' in observed and 'early gradient:' in observed
    narrow = capture(blocks[0].replace('steps = 6','steps = 4'), path)
    wide = capture(joined.replace('width = 4','width = 8'), path)
    brief = capture(joined.replace('updates = 60','updates = 5'), path)
    assert '(1, 4, 7)' in narrow and '(1, 8) (1, 6, 7)' in wide
    initial_ce = float(re.search(r'trained: .*?CE ([0-9.]+)', brief)[1])
    final_ce = float(re.search(r'trained: .*?CE ([0-9.]+)', observed)[1])
    assert initial_ce > final_ce
    try:
        capture(joined.replace('run(probe[:, 3:], h_mid)','run(probe[:, 3:], None)'), path)
    except AssertionError:
        pass
    else:
        raise AssertionError('清零分段状态应改变得分')
    file = ROOT/'exercises/ch08/04_recurrent_neural_networks.py'
    original = file.read_bytes()
    source = original.decode('utf-8')
    assert len(re.findall(r'# TODO [1-8]：', source)) == 8
    assert '先完成 TODO 1–2' in capture(source,file)
    for old, new in [
        ('x = None','x = F.one_hot(ids[:, :-1], num_classes=3).double()'),
        ('y = None','y = ids[:, 1:]'),
        ('    h = None','    h = x.new_zeros(2, 1)'),
        ('next_h = None','next_h = torch.tanh(current @ wx + h @ wh)'),
        ('history = None','history = torch.stack(states, dim=1)'),
        ('logits = None','logits = history @ wy'),
        ('targets = None','targets = y.reshape(-1)'),
        ('ppl = None','ppl = math.exp(loss.item())'),
    ]:
        pattern = r"(?m)^([ \t]*)" + re.escape(old.strip()) + r"(?=  # TODO)"
        source, changed = re.subn(pattern, lambda m: m[1] + new.strip(), source)
        assert changed == 1, old
    done = capture(source,file)
    assert file.read_bytes() == original and '同为 b 时的状态' in done
    return dict(follow=observed, exercise_reference=done, remaining_todos=8, parameter_checks=4,
                shorter_training=brief)


if __name__ == '__main__':
    torch.set_num_threads(1)
    record = json.loads((REPORT/'8_4_metrics.json').read_text(encoding='utf-8'))
    char = lesson.character_example()
    assert char == record['characters'] and char['labels'] == 1120
    assert abs(char['uniform_ppl']-28) < 1e-12
    result = dict(scalar_gradient_relative_error=verify_formula(record),
                  framework_forward_and_grad_error=framework_and_batches(),
                  numpy_adam_curve_and_test_error=verify_replay(record['delayed']), replay_updates=240,
                  practice=practice())
    (REPORT/'8_4_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
