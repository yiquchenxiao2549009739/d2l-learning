"""8.5 从零训练字符 RNN。显式矩阵、全局裁剪、SGD 和自回归生成。"""
import argparse
from dataclasses import asdict, dataclass, replace
from importlib import import_module
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch.nn import functional as F


data = import_module('.03_language_models', __package__) if __package__ else import_module('03_language_models')
REPORT = Path(__file__).resolve().parents[2] / 'reports/ch08/8_5_metrics.json'
INIT_SEED, LOADER_SEED = 8501, 8502
DEFAULT_PREFIX = 'time traveller'


@dataclass(frozen=True)
class Config:
    hidden: int = 128
    steps: int = 35
    epochs: int = 100
    lr: float = 1.0
    clip: float = 1.0
    activation: str = 'tanh'
    embedding: int = 0
    batch_size: int = 32
    span: int = 1
    joint: bool = False


class ScratchRNN:
    def __init__(self, vocab_size, config):
        self.vocab_size = vocab_size
        self.hidden = config.hidden
        self.activation = torch.tanh if config.activation == 'tanh' else torch.relu
        rng = torch.Generator().manual_seed(INIT_SEED)

        def weight(*shape):
            return (.01 * torch.randn(shape, generator=rng)).requires_grad_()

        self.embedding = weight(vocab_size, config.embedding) if config.embedding else None
        self.wx = weight(config.embedding or vocab_size, self.hidden)
        self.wh = weight(self.hidden, self.hidden)
        self.bh = torch.zeros(self.hidden, requires_grad=True)
        self.wo = weight(self.hidden, vocab_size)
        self.bo = torch.zeros(vocab_size, requires_grad=True)
        self.params = [self.wx, self.wh, self.bh, self.wo, self.bo]
        if self.embedding is not None:
            self.params.insert(0, self.embedding)

    def begin_state(self, rows):
        return self.wx.new_zeros(rows, self.hidden)

    def __call__(self, ids, state):
        # 转为时间优先，输出的展平顺序与 Y.T 一致。
        time_ids = ids.T
        inputs = (F.one_hot(time_ids, self.vocab_size).to(self.wx.dtype)
                  if self.embedding is None else self.embedding[time_ids])
        mapped = inputs @ self.wx + self.bh
        states = []
        for step in mapped:
            state = self.activation(step + state @ self.wh)
            states.append(state)
        return (torch.stack(states) @ self.wo + self.bo).reshape(-1, self.vocab_size), state


def gradients_norm(parameters):
    return torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad) for p in parameters if p.grad is not None
    ]))


@torch.no_grad()
def clipped_sgd(parameters, lr, limit):
    """返回裁剪前的 L2 范数，成功后清空梯度。limit=0 表示禁用裁剪。"""
    norm = float(gradients_norm(parameters))
    if not math.isfinite(norm):
        raise FloatingPointError('梯度范数非有限')
    scale = min(1.0, limit / norm) if limit and norm else 1.0
    for p in parameters:
        if p.grad is not None:
            p.grad.mul_(scale)
            p.add_(p.grad, alpha=-lr)
            p.grad = None
    return norm


def fold_data(raw):
    corpus, vocab = data.preprocess.load_corpus_time_machine(-1, raw)
    if len(corpus) < 16000:
        raise ValueError('当前清洗规则下至少需要16,000个字符')
    return (corpus[:10000], corpus[10000:13000], corpus[13000:16000]), vocab


def train_epoch(model, loader, config):
    state = None
    loss_total = 0.0
    tokens = updates = clipped = 0
    peak = 0.0
    pending, count = [], 0

    def apply():
        nonlocal clipped, updates, peak
        (torch.stack(pending).sum() / count).backward()
        norm = clipped_sgd(model.params, config.lr, config.clip)
        peak = max(peak, norm)
        clipped += int(config.clip > 0 and norm > config.clip)
        updates += 1
        pending.clear()

    for x, y in loader:
        if state is None or loader.mode == 'random':
            state = model.begin_state(x.shape[0])
        elif not pending or not config.joint:
            state = state.detach()
        logits, state = model(x, state)
        loss = F.cross_entropy(logits, y.T.reshape(-1), reduction='sum')
        if not pending:
            count = 0
        pending.append(loss)
        count += y.numel()
        tokens += y.numel()
        loss_total += float(loss.detach())
        if len(pending) == config.span:
            apply()
    if pending:
        apply()
    if not tokens:
        raise ValueError('采样器没有完整批，请减小时间步数或批量')
    return dict(nll=loss_total/tokens, perplexity=math.exp(loss_total/tokens),
                tokens=tokens, updates=updates, clipped_updates=clipped, max_grad=peak)


@torch.no_grad()
def evaluate(model, corpus):
    state = model.begin_state(1)
    total = 0.0
    for s in range(0, len(corpus)-1, 128):
        end = min(s+128,len(corpus)-1)
        x = torch.tensor([corpus[s:end]])
        y = torch.tensor(corpus[s+1:s+1+x.shape[1]])
        logits, state = model(x, state)
        total += float(F.cross_entropy(logits, y, reduction='sum'))
    n = len(corpus)-1
    nll = total/n
    if not math.isfinite(nll) or nll > 700:
        raise FloatingPointError('评估损失无法得到有限的困惑度')
    return dict(tokens=n, nll=nll, perplexity=math.exp(nll))


@torch.no_grad()
def generate(model, vocab, prefix, length, alpha=None, seed=8503):
    if not prefix:
        raise ValueError('前缀不能为空')
    ids = vocab[list(prefix)]
    state = model.begin_state(1)
    # 前缀的完整真字符流先填入状态；最后一个得分用于生成下一项。
    scores, state = model(torch.tensor([ids]), state)
    logits = scores[-1]
    rng = torch.Generator().manual_seed(seed)
    continuation = []
    for _ in range(length):
        idx = (int(logits.argmax()) if alpha is None else
               int(torch.multinomial((logits*alpha).softmax(dim=0), 1, generator=rng)))
        continuation.append(idx)
        scores, state = model(torch.tensor([[idx]]), state)
        logits = scores[-1]
    return ''.join(vocab.to_tokens(ids + continuation))


def fit(train, validation, vocab, config, random_mode=False, *, score_train=False):
    model = ScratchRNN(len(vocab), config)
    loader = data.SeqDataLoader(train, vocab, config.batch_size, config.steps, random_mode, seed=LOADER_SEED)
    history = []
    totals = dict(tokens=0, updates=0, clipped_updates=0, max_grad=0.0)
    elapsed = 0.0
    for epoch in range(1, config.epochs+1):
        start = perf_counter()
        try:
            row = train_epoch(model, loader, config)
        except (FloatingPointError, OverflowError):
            return model, dict(config=asdict(config), parameters=sum(p.numel() for p in model.params),
                               history=history, failed_epoch=epoch, **totals), elapsed
        elapsed += perf_counter()-start
        for key in ('tokens', 'updates', 'clipped_updates'):
            totals[key] += row[key]
        totals['max_grad'] = max(totals['max_grad'], row['max_grad'])
        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            try:
                row.update(epoch=epoch, validation=evaluate(model, validation))
                if score_train:
                    row['frozen_train'] = evaluate(model, train)
            except FloatingPointError:
                return model, dict(config=asdict(config), parameters=sum(p.numel() for p in model.params),
                                   history=history, failed_epoch=epoch, **totals), elapsed
            history.append(row)
    return model, dict(config=asdict(config), parameters=sum(p.numel() for p in model.params),
                       history=history, **totals), elapsed


def detached_graph_probe(train, vocab):
    model = ScratchRNN(len(vocab), Config(hidden=8))
    loader = data.SeqDataLoader(train, vocab, 2, 5, seed=LOADER_SEED)
    iterator = iter(loader)
    x1, y1 = next(iterator)
    x2, y2 = next(iterator)
    scores, state = model(x1, model.begin_state(2))
    F.cross_entropy(scores, y1.T.reshape(-1)).backward()
    second, _ = model(x2, state)
    try:
        F.cross_entropy(second, y2.T.reshape(-1)).backward()
    except RuntimeError as exc:
        if 'second time' not in str(exc):
            raise
        return True
    raise AssertionError('应检测到第二次经过已释放的计算图')


def run_suite(folds, vocab, config, full, prefix):
    train, validation, test = folds
    result = dict(split=list(map(len, folds)), vocab_size=len(vocab), seed=INIT_SEED,
                  loader_seed=LOADER_SEED, formal={})
    for mode in ('sequential','random'):
        model, row, _ = fit(train, validation, vocab, config, mode == 'random', score_train=True)
        if 'failed_epoch' not in row:
            row['test'] = evaluate(model, test)
            row['generation'] = {
                'greedy': generate(model,vocab,prefix,50),
                'alpha_1': generate(model,vocab,prefix,50,1.0),
                'alpha_2': generate(model,vocab,prefix,50,2.0),
            }
        result['formal'][mode] = row
    if full:
        base = replace(config, hidden=64, epochs=20)
        choices = {
            'baseline': base, 'hidden_128': replace(base, hidden=128),
            'steps_20': replace(base, steps=20), 'lr_2': replace(base, lr=2.0),
            'epochs_40': replace(base, epochs=40), 'embedding_12': replace(base, embedding=12),
            'no_clip': replace(base, clip=0), 'relu': replace(base, activation='relu'),
            'relu_no_clip': replace(base, activation='relu', clip=0),
            'stress_tanh': replace(base, lr=8.0, epochs=4),
            'stress_tanh_no_clip': replace(base, lr=8.0, epochs=4, clip=0),
            'stress_relu': replace(base, lr=8.0, epochs=4, activation='relu'),
            'stress_relu_no_clip': replace(base, lr=8.0, epochs=4, activation='relu', clip=0),
        }
        result['validation_runs'] = {name: fit(train, validation, vocab, settings)[1]
                                     for name, settings in choices.items()}
        base_group = replace(base, epochs=10, span=2)
        result['graph'] = dict(reuse_freed_graph=detached_graph_probe(train,vocab),
                               cut=fit(train,validation,vocab,base_group)[1],
                               joined=fit(train,validation,vocab,replace(base_group,joint=True))[1])
    return result


def save(path, value):
    temp = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            file.write(value + '\n')
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def show(result):
    for name, row in result['formal'].items():
        if 'failed_epoch' in row:
            print(name, '出现非有限训练量，轮次', row['failed_epoch'])
            continue
        last = row['history'][-1]
        print(f"{name}: 更新 {row['updates']}，在线训练 PPL {last['perplexity']:.6f}，"
              f"验证 {last['validation']['perplexity']:.6f}，测试 {row['test']['perplexity']:.6f}")
        print(f"裁剪 {row['clipped_updates']} 次，峰值 {row['max_grad']:.6f}")
        print('贪心', row['generation']['greedy'])
    for name, row in result.get('validation_runs', {}).items():
        if 'failed_epoch' in row:
            print(name, '失败于轮', row['failed_epoch'])
        else:
            val = row['history'][-1]['validation']['perplexity']
            print(f"{name}: 验证 PPL {val:.6f}，裁剪 {row['clipped_updates']} 次")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guided', action='store_true')
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--num-steps', type=int, default=35)
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--prefix', default=DEFAULT_PREFIX)
    parser.add_argument('--text-file', type=Path, help='可选的 UTF-8 纯正文语料')
    parser.add_argument('--timing', action='store_true', help='比较相同更新跨度下有无段间梯度')
    args = parser.parse_args()
    if min(args.epochs,args.hidden,args.num_steps) <= 0 or args.num_steps > 295:
        parser.error('轮数、隐藏宽度须为正，时间步数须在1到295之间')
    if not math.isfinite(args.lr) or not math.isfinite(args.clip) or args.lr <= 0 or args.clip < 0:
        parser.error('学习率须为正数，裁剪阈值须为非负数')
    if not args.prefix:
        parser.error('前缀不能为空')
    config = Config(hidden=args.hidden, steps=args.num_steps, epochs=args.epochs, lr=args.lr, clip=args.clip)
    full = config == Config() and args.text_file is None and args.prefix == DEFAULT_PREFIX and not args.timing
    if args.record and not full:
        parser.error('只记录默认全套实验')
    torch.set_num_threads(1)
    raw = args.text_file.read_bytes() if args.text_file else data.preprocess.checked_bytes(args.download)
    folds, vocab = fold_data(raw)
    if args.timing:
        result = {}
        settings = Config(epochs=10, hidden=64, span=2)
        for name, joint in [('cut', False), ('joined', True)]:
            times = [fit(folds[0],folds[1],vocab,replace(settings,joint=joint))[2] for _ in range(3)]
            result[name] = times
        print(json.dumps(result,indent=2))
        return
    result = run_suite(folds,vocab,config,full,args.prefix)
    output = json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.record:
        save(REPORT,output)
    if args.guided:
        show(result)
    else:
        print(output)


if __name__ == '__main__':
    main()
