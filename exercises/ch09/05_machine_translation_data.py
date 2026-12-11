"""9.5 练习：从三对短句构造两张训练词表与两个有效长度。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch09.translation_data import PAD, EOS, UNK, tokenize, vocabularies


def main():
    raw = [('go !', 'va !'), ('go now .', 'va vite .'), ('go now .', 'va maintenant .')]
    train = None  # TODO 1：将每个训练句对分别切成源和目标词元。
    if train is None:
        print('完成 TODO 1，保持每对源句和目标句对应。')
        return
    built = None  # TODO 2：用训练词元对构建两个词表，频率门槛取 2。
    if built is None:
        print('完成 TODO 2，保留两张独立的词表。')
        return
    source_vocab, target_vocab = built
    source, target = tokenize('go fast now !'), tokenize('va très vite !')
    width = 4

    sx = None  # TODO 3：用源词表编码，最多 width−1 项，末尾保留 EOS。
    ty = None  # TODO 4：用目标词表按相同规则编码。
    if sx is None or ty is None:
        print('完成 TODO 3–4，先截断，再保留 EOS。')
        return
    xlen, ylen = len(sx), len(ty)
    y_short = ty[:1] + [EOS]
    lengths = None  # TODO 5：组织两条目标序列的有效长度。
    y_rows = None  # TODO 6：补齐两条目标序列并构成 (2,4) long 张量。
    if lengths is None or y_rows is None:
        print('完成 TODO 5–6，用 PAD 补齐矩阵。')
        return
    valid = None  # TODO 7：通过广播计算各行有效格。
    total = None  # TODO 8：对有效目标格计数。
    if valid is None or total is None:
        print('完成 TODO 7–8，掩码应当包含 EOS。')
        return
    assert xlen == ylen == width and sx[1] == UNK and sx[-1] == EOS
    assert y_rows.shape == (2, width) and torch.equal(valid, y_rows != PAD)
    assert int(total) == 6
    print('源索引', sx, '目标批形状', tuple(y_rows.shape), '有效目标数', int(total))


if __name__ == '__main__':
    main()
