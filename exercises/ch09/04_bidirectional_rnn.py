"""9.4 练习：计算缺词概率，再独立组织不等宽的双向输出。"""
import torch
from torch import nn


def main():
    p = torch.tensor([.5, .5], dtype=torch.float64)
    a = p.new_tensor([[.8, .2], [.3, .7]])
    e = p.new_tensor([[.9, .1], [.2, .8]])
    left_word, right_word = 0, 1
    left = None  # TODO 1：乘入左词的发射因子并向右转移一步。
    right = None  # TODO 2：由右词的发射因子计算缺词位置的右消息。
    if left is None or right is None:
        print('完成 TODO 1–2，区分矩阵乘法的方向。')
        return
    mass = None  # TODO 3：合并两条消息并归一化为隐状态概率。
    prediction = None  # TODO 4：用发射表把状态概率转换为观察概率。
    if mass is None or prediction is None:
        print('完成 TODO 3–4，先归一化状态，再计算观察概率。')
        return
    torch.testing.assert_close(prediction.sum(), p.new_tensor(1.))

    torch.manual_seed(9409)
    x = torch.rand(4, 2, 3)
    fwd, bwd = nn.RNN(3, 2), nn.RNN(3, 5)
    reverse_x = None  # TODO 5：只翻转输入的时间轴。
    if reverse_x is None:
        print('完成 TODO 5，识别时间轴与批量轴。')
        return
    left_y, _ = fwd(x)
    right_y, end = bwd(reverse_x)
    aligned = None  # TODO 6：把右向循环的输出重新对齐原时间。
    joint = None  # TODO 7：在特征轴拼接两个方向。
    readout = None  # TODO 8：定义把拼接状态映射到 3 类的线性层。
    if any(item is None for item in (aligned, joint, readout)):
        print('完成 TODO 6–8，核对方向、拼接和读出维度。')
        return
    torch.testing.assert_close(aligned[0], end[0])
    assert joint.shape == (4, 2, 7) and readout(joint).shape == (4, 2, 3)
    print('观察概率', prediction.tolist(), '拼接输出', tuple(joint.shape))


if __name__ == '__main__':
    main()
