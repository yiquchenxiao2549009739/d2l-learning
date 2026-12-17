"""14.6 在小词表学习 BPE 合并顺序，另看 fastText 形式的重叠字符片段。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from collections import Counter
import torch


def merge(tokens, pair):
    result = []
    i = 0
    while i < len(tokens):
        if tuple(tokens[i:i+2]) == pair:
            result.append("".join(pair))
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def trigrams(word):
    s = "<" + word + ">"
    return [s[i:i+3] for i in range(len(s)-2)]


def experiment(merges, device):
    counts = {"play":6, "player":4, "playing":5, "sing":3, "replay":2, "replayed":2}
    query = "replaying"
    assert query not in counts
    vocab = {w: list(w) for w in counts}
    tokens = list(query)
    rules, states = [], [tokens]
    for _ in range(merges):
        freq = Counter()
        for w, parts in vocab.items():
            for pair in zip(parts, parts[1:]):
                freq[pair] += counts[w]
        # 同频时按词表中首次遇到的次序取第一个。
        pair, times = freq.most_common(1)[0]
        rules.append([*pair, times])
        vocab = {w: merge(parts, pair) for w, parts in vocab.items()}
        tokens = merge(tokens, pair)
        states.append(tokens)
    assert "".join(tokens) == query
    known = sorted({g for w in counts for g in trigrams(w)})
    pieces = trigrams(query)
    shared = [g for g in pieces if g in known]
    table = torch.randn(len(known), 4)
    ids = [known.index(g) for g in shared]
    vector = table[ids].sum(0)
    torch.testing.assert_close(vector, sum(table[i] for i in ids))
    fig, (a,) = panels("新词 replaying   /   两种利用词内结构的办法", columns=1)
    a.axis("off")
    def strip(y, items, colors):
        lengths = [len(t)+1.1 for t in items]
        pos = .01
        for t, col, size in zip(items, colors, lengths):
            w = .98*size/sum(lengths)
            a.add_patch(plt_rect((pos+.004,y),w-.008,.125,fc=col,ec="none"))
            a.text(pos+w/2,y+.0625,t,color="white",ha="center",va="center",fontsize=12)
            pos += w
    from matplotlib.patches import Rectangle as plt_rect
    a.text(.01,.94,"BPE 从字符开始，按训练时学到的顺序合并",weight="bold")
    strip(.765,states[0],[BLUE]*len(states[0]))
    a.text(.01,.643,f"执行前 {merges} 条规则，得到 {len(tokens)} 段")
    strip(.46,tokens,[GREEN]*len(tokens))
    a.text(.01,.30,"重叠的字符三元组，绿色表示在训练词中见过",weight="bold")
    strip(.10,pieces,[GREEN if t in known else ORANGE for t in pieces])
    foot(fig, f"本例有 {len(shared)} / {len(pieces)} 个三元组可直接复用    ·    向量仅演示求和")
    return fig, dict(rules=rules, states=states, parts=tokens, trigrams=pieces, shared=shared,
                     demo_vector=vector.tolist()), f"BPE 切分 {tokens}，可复用 {len(shared)}/{len(pieces)} 个三元组。"


if __name__ == "__main__":
    run(6, "一个没在词表里出现的词，可以怎样表示？", "merges", [6, 2, 4], experiment, "学习几次相邻合并")
