"""10.7 核对 Transformer 的因果遮蔽和 KV 缓存。"""
from importlib import import_module
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from lessons.ch10.attention import causal_mask

core = import_module('lessons.ch10.07_transformer')


def main():
    torch.manual_seed(10708)
    cfg = core.Config(11, 12, width=8, heads=2, ff=16, layers=2)
    x = torch.tensor([[4, 6, 3, 1, 1]])
    length = torch.tensor([3])
    y = torch.tensor([[2, 5, 7, 8]])

    model = None  # TODO 1：用 cfg 创建模型并进入评估模式。
    if model is None:
        print('先完成 TODO 1。用 cfg 创建模型并进入评估模式。')
        return

    pos = None  # TODO 2：构造目标前缀的位置编号。
    if pos is None:
        print('先完成 TODO 2。构造目标前缀的位置编号。')
        return

    allowed = None  # TODO 3：用因果条件构造目标可读性矩阵。
    if allowed is None:
        print('先完成 TODO 3。用因果条件构造目标可读性矩阵。')
        return

    initial = None  # TODO 4：从完整源句和源有效长度得到解码初态。
    if initial is None:
        print('先完成 TODO 4。从完整源句和源有效长度得到解码初态。')
        return

    whole = None  # TODO 5：从初态一次运行完整前缀。
    if whole is None:
        print('先完成 TODO 5。从初态一次运行完整前缀。')
        return

    first = None  # TODO 6：从初态运行前两格并取得缓存状态。
    if first is None:
        print('先完成 TODO 6。从初态运行前两格并取得缓存状态。')
        return

    second = None  # TODO 7：带缓存运行后两格。
    if second is None:
        print('先完成 TODO 7。带缓存运行后两格。')
        return

    assembled = None  # TODO 8：沿时间轴合并两段输出。
    if assembled is None:
        print('先完成 TODO 8。沿时间轴合并两段输出。')
        return

    assert allowed.sum(-1).tolist() == [1,2,3,4]
    assert second[1].seen == 4 and second[1].cache[0][0].shape == (1,2,4,4)
    torch.testing.assert_close(assembled,whole)
    print('整段与缓存匹配',tuple(whole.shape),'缓存步数',second[1].seen)


if __name__ == '__main__':
    main()
