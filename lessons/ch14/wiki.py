"""WikiText-2 教学子集。14.9 查看一个样本，14.10 复用相同的处理流程。"""
from lab import resource
from bert import SPECIAL, PAD, CLS, SEP, MASK, UNK, WIDTH
from collections import Counter
import random
import torch


def paragraphs(split):
    text = resource("wiki."+split+".tokens").read_text("utf8").lower()
    return [s.strip() for s in text.splitlines() if s.strip() and not s.strip().startswith("=")]


def vocabulary(train):
    freq = Counter(w for line in train for w in line.split() if w != "<unk>")
    words = SPECIAL + [w for w,_ in freq.most_common(4096-len(SPECIAL))]
    return words, {w:i for i,w in enumerate(words)}


def adjacent(lines):
    pairs = []
    for index, line in enumerate(lines):
        sentences = [s.split() for s in line.split(" . ")]
        for a, b in zip(sentences, sentences[1:]):
            if 4 <= len(a) <= 22 and 4 <= len(b) <= 22:
                pairs.append((index,a,b))
    return pairs


def pack(a, b, ids, rng, percent=15):
    left = [ids.get(w, UNK) for w in a]
    right = [ids.get(w, UNK) for w in b]
    tokens = [CLS] + left + [SEP] + right + [SEP]
    segments = [0]*(len(left)+2) + [1]*(len(right)+1)
    positions = [i for i, t in enumerate(tokens) if t > UNK]
    rng.shuffle(positions)
    select = positions[:max(1, round(len(positions)*percent/100))]
    if not select:
        raise ValueError("句对缺少可预测的词")
    targets = [-100]*WIDTH
    for i in select:
        targets[i] = tokens[i]
        p = rng.random()
        if p < .8:
            tokens[i] = MASK
        elif p < .9:
            tokens[i] = rng.randrange(len(SPECIAL), len(ids))
        # 其余位置保留原词，仍然参与损失。
    pad = WIDTH-len(tokens)
    assert pad >= 0
    return tokens+[PAD]*pad, segments+[0]*pad, targets


def dataset(lines, ids, count, seed):
    rng = random.Random(seed)
    pairs = [(i,a,b) for i,a,b in adjacent(lines)
             if any(w in ids for w in a) and any(w in ids for w in b)]
    rng.shuffle(pairs)
    assert count <= len(pairs) and count % 2 == 0
    examples = []
    for j, (source, a, b) in enumerate(pairs[:count]):
        positive = j % 2 == 0
        if not positive:
            index, _, other = rng.choice(pairs)
            while index == source or other == b:
                index, _, other = rng.choice(pairs)
            b = other
        examples.append((*pack(a,b,ids,rng), int(positive)))
    tokens, seg, targets, follows = [torch.tensor(x) for x in zip(*examples)]
    assert torch.all(targets[tokens.eq(PAD)] == -100)
    assert int(follows.sum()) == count//2
    return tokens, seg, targets, follows
