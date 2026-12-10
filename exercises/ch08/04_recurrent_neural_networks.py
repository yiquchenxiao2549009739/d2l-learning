"""8.4 综合练习：独立写小型循环前向，核对状态与时间标签。"""
import math

import torch
from torch.nn import functional as F


def main():
    chars = 'abc'
    ids = torch.tensor([[0, 1, 2, 1], [2, 1, 0, 1]])
    x = None  # TODO 1：取前面各项为输入，独热并转 double。
    y = None  # TODO 2：取右移一位的类索引作为标签。
    if x is None or y is None:
        print('先完成 TODO 1–2，准备独热输入和右移标签。')
        return
    assert x.shape == (2, 3, 3) and y.tolist() == [[1, 2, 1], [1, 0, 1]]
    wx = torch.tensor([[1.0], [0.0], [-1.0]], dtype=x.dtype)
    wh = torch.full((1, 1), .6, dtype=x.dtype)
    wy = torch.tensor([[-1.0, 0.0, 1.0]], dtype=x.dtype)
    h = None  # TODO 3：为两条序列各建一行零状态。
    if h is None:
        print('完成 TODO 3，核对初始状态的形状。')
        return
    assert h.shape == (2, 1)

    states = []
    for current in x.unbind(dim=1):
        next_h = None  # TODO 4：把输入项和旧状态项相加，再用 tanh。
        if next_h is None:
            print('完成 TODO 4，更新各行的状态。')
            return
        h = next_h
        states.append(h)
    history = None  # TODO 5：按时间维堆叠三次状态。
    if history is None:
        print('完成 TODO 5，堆叠为批量优先的状态轨迹。')
        return
    assert history.shape == (2, 3, 1)
    assert torch.allclose(history[0], -history[1]) and history[0, 1].item() > 0

    logits = None  # TODO 6：把每个状态投影到三个类。
    targets = None  # TODO 7：按与得分一致的顺序展平标签。
    if logits is None or targets is None:
        print('完成 TODO 6–7，核对得分和标签顺序。')
        return
    assert logits.shape == (2, 3, 3) and targets.tolist() == [1, 2, 1, 1, 0, 1]
    loss = F.cross_entropy(logits.reshape(-1, len(chars)), targets)
    ppl = None  # TODO 8：根据平均交叉熵计算困惑度。
    if ppl is None:
        print('完成 TODO 8，根据平均损失求困惑度。')
        return
    assert math.isclose(ppl, math.exp(loss.item()), rel_tol=1e-7)
    print('同为 b 时的状态', history[:, 1, 0].tolist())
    print(f'交叉熵 {loss:.6f}，困惑度 {ppl:.6f}')


if __name__ == '__main__':
    main()
