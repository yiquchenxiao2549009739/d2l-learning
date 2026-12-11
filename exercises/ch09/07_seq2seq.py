"""9.7 练习：移位、掩码并训练一个人工索引批次。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.nn.functional import cross_entropy

from lessons.ch09.translation_data import BOS, PAD, EOS
from lessons.ch09.translation_model import Config, Seq2Seq


def main():
    torch.manual_seed(9709)
    src = torch.tensor([[4, 5, EOS, PAD], [6, EOS, PAD, PAD]])
    tgt = torch.tensor([[7, 8, EOS, PAD], [9, EOS, PAD, PAD]])
    lengths = torch.tensor([3, 2])
    net = Seq2Seq(Config(10, 11, encoder_hidden=6, decoder_hidden=6))
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    bos_column = None  # TODO 1：构造与目标 batch 同行数、仅一列的 BOS。
    inputs = None  # TODO 2：拼接 BOS 和去掉最后一格的真实目标。
    if bos_column is None or inputs is None:
        print('完成 TODO 1–2，给每个目标词对齐一个历史前缀。')
        return
    logits = None  # TODO 3：把源、长度和目标输入送进模型。
    if logits is None:
        print('完成 TODO 3，先获得 (B,T,V) 的 logits。')
        return
    losses = None  # TODO 4：逐格交叉熵，整理回 (B,T)。
    mask = None  # TODO 5：构造包含 EOS、排除 PAD 的有效位置。
    total = None  # TODO 6：将有效位置的损失相加。
    denominator = None  # TODO 7：统计用于平均的有效词元数。
    if any(item is None for item in (losses, mask, total, denominator)):
        print('完成 TODO 4–7，使用有效词元总数归一化。')
        return
    before = total/denominator
    torch.testing.assert_close(before, cross_entropy(logits[mask], tgt[mask]))
    opt.zero_grad(set_to_none=True)
    before.backward()
    opt.step()
    updated = None  # TODO 8：使用更新后模型和同一掩码重新计算有效 CE。
    if updated is None:
        print('完成 TODO 8，核对同一批次的一次更新。')
        return
    assert int(denominator) == 5 and float(updated) < float(before)
    print(f'有效目标 {int(denominator)}，CE {float(before):.6f} → {float(updated):.6f}')


if __name__ == '__main__':
    main()
