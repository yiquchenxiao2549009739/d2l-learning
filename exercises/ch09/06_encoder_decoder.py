"""9.6 练习：走通 GRU 编码与两层 LSTM 解码的接口。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from lessons.ch09.translation_model import Config, Seq2Seq


def main():
    torch.manual_seed(9609)
    net = None  # TODO 1：源表 9、目标表 10，GRU 宽 7，解码 LSTM 两层、宽 5。
    if net is None:
        print('完成 TODO 1，明确两个模块的层数、类型和宽度。')
        return
    src = torch.tensor([[4, 5, 3, 1], [6, 3, 1, 1]])
    lens = torch.tensor([3, 2])
    encoded = None  # TODO 2：把源索引和源有效长度送到编码器。
    if encoded is None:
        print('完成 TODO 2，编码器需要源长度。')
        return
    context = None  # TODO 3：从 memory 每行取最后有效时间位置。
    initial = None  # TODO 4：调用解码器的桥接方法初始化状态。
    if context is None or initial is None:
        print('完成 TODO 3–4，核对固定上下文与模型桥接。')
        return
    torch.testing.assert_close(initial.context, context)
    assert [tuple(t.shape) for t in initial.hidden] == [(2, 2, 5), (2, 2, 5)]

    tokens = torch.tensor([[2, 6, 4], [2, 7, 9]])
    first = None  # TODO 5：运行第一步且保留时间轴，得到 logits 和中间状态。
    if first is None:
        print('完成 TODO 5，先推进第一步。')
        return
    prefix, carry = first
    rest = None  # TODO 6：用 carry 继续剩余目标前缀。
    combined = None  # TODO 7：把两段 logits 沿时间拼接。
    expected = None  # TODO 8：直接通过完整模型计算整段 logits。
    if any(value is None for value in (rest, combined, expected)):
        print('完成 TODO 6–8，检查续传与一次运行是否一致。')
        return
    torch.testing.assert_close(combined, expected)
    assert combined.shape == (2, 3, 10)
    print('上下文', tuple(context.shape), '输出', tuple(combined.shape))


if __name__ == '__main__':
    main()
