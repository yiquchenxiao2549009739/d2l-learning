"""10.4 核对动态解码的状态和权重。"""
from importlib import import_module
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from lessons.ch09.translation_model import Config

AttentionModel = import_module('lessons.ch10.04_bahdanau_attention').AttentiveSeq2Seq


def main():
    torch.manual_seed(10408)
    source = torch.tensor([[5, 4, 3, 1]])
    lengths = torch.tensor([3])
    prefix = torch.tensor([[2, 6, 7]])

    model = None  # TODO 1：构造源词表 10、目标 12、隐宽 8 的模型。
    if model is None:
        print('先完成 TODO 1。构造源词表 10、目标 12、隐宽 8 的模型。')
        return

    state = None  # TODO 2：根据源句和源长度初始化解码。
    if state is None:
        print('先完成 TODO 2。根据源句和源长度初始化解码。')
        return

    whole = None  # TODO 3：一次解码整个前缀，保留注意力权重。
    if whole is None:
        print('先完成 TODO 3。一次解码整个前缀，保留注意力权重。')
        return

    first = None  # TODO 4：从同一初态解码目标第一格。
    if first is None:
        print('先完成 TODO 4。从同一初态解码目标第一格。')
        return

    rest = None  # TODO 5：带第一步的末状态处理剩余目标。
    if rest is None:
        print('先完成 TODO 5。带第一步的末状态处理剩余目标。')
        return

    logits = None  # TODO 6：沿目标时间轴拼接两段输出。
    if logits is None:
        print('先完成 TODO 6。沿目标时间轴拼接两段输出。')
        return

    row_sums = None  # TODO 7：取得每个目标时刻的源权重和。
    if row_sums is None:
        print('先完成 TODO 7。取得每个目标时刻的源权重和。')
        return

    pad_total = None  # TODO 8：合计源填充列的权重。
    if pad_total is None:
        print('先完成 TODO 8。合计源填充列的权重。')
        return

    torch.testing.assert_close(logits,whole[0])
    torch.testing.assert_close(row_sums,torch.ones(1,3))
    assert logits.shape == (1,3,12) and float(pad_total) == 0.
    print('logits',tuple(logits.shape),'源 PAD 权重',float(pad_total))


if __name__ == '__main__':
    main()
