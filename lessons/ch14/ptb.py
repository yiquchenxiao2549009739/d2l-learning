"""14.3 和 14.4 共用同一批 PTB 训练词。用训练集计数决定词表和采样分布。"""
from lab import resource
from collections import Counter
from zipfile import ZipFile
import math
import random
import torch


def corpus():
    with ZipFile(resource("ptb.zip")) as z:
        def read(split, n):
            lines = z.read(f"ptb/ptb.{split}.txt").decode().splitlines()
            return [line.split() for line in lines[:n]]
        train, valid = read("train", 12000), read("valid", 900)
    counts = Counter(w for line in train for w in line)
    words = ["<pad>"] + [w for w, c in counts.most_common() if c >= 10 and w != "<unk>"]
    ids = {w: i for i, w in enumerate(words) if i}
    total = sum(counts[w] for w in ids)
    def subsample(lines, seed):
        rng = random.Random(seed)
        kept = []
        for row in lines:
            out = [ids[w] for w in row if w in ids and
                   rng.random() < math.sqrt(.0001 * total / counts[w])]
            if len(out) >= 2:
                kept.append(out)
        return kept
    noise = torch.tensor([0.] + [counts[w]**.75 for w in words[1:]], dtype=torch.double)
    return words, noise, subsample(train, 1403), subsample(valid, 1404), total


def contexts(row, pos, window):
    left = row[max(0, pos-window):pos]
    right = row[pos+1:pos+1+window]
    return left + right


def make_batch(rows, window, noise, seed, k=4):
    # 每行一个中心。把真实邻居放在前面，噪声放后面，0 只用作填充。
    items = [(w, contexts(row, i, window)) for row in rows for i, w in enumerate(row)]
    width = 2 * window * (1+k)
    center = torch.tensor([w for w, _ in items])
    size = torch.tensor([len(ctx) for _, ctx in items])
    pos = torch.arange(width)[None, :] < size[:, None]
    valid = torch.arange(width)[None, :] < size[:, None] * (1+k)
    candidates = torch.zeros(len(items), width, dtype=torch.long)
    candidates[pos] = torch.tensor([v for _, ctx in items for v in ctx])
    gen = torch.Generator().manual_seed(seed)
    todo = valid & ~pos
    while todo.any():
        candidates[todo] = torch.multinomial(noise, int(todo.sum()), replacement=True, generator=gen)
        clash = torch.zeros_like(todo)
        for j in range(2*window):
            clash |= pos[:, j:j+1] & (candidates == candidates[:, j:j+1])
        todo &= clash
    assert torch.equal(valid, candidates.ne(0))
    return center, candidates, pos.float(), valid
