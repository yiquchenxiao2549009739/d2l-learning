"""11.7 两个不同出现频率的坐标与对角预处理。"""
import torch


def main():
    gradients = torch.tensor([[1.,0.],[1.,0.],[1.,1.],[1.,0.]])
    m = torch.tensor([[4.,1.],[1.,9.]])
    rate = .2

    g2 = None  # TODO 1：对每步与每坐标的梯度取平方。
    if g2 is None:
        print('先完成 TODO 1。对每步与每坐标的梯度取平方。')
        return

    history = None  # TODO 2：沿时间轴得到逐步累加历史。
    if history is None:
        print('先完成 TODO 2。沿时间轴得到逐步累加历史。')
        return

    third = None  # TODO 3：取第三步的两个坐标历史。
    if third is None:
        print('先完成 TODO 3。取第三步的两个坐标历史。')
        return

    scale = None  # TODO 4：计算第三步的两个有效率。
    if scale is None:
        print('先完成 TODO 4。计算第三步的两个有效率。')
        return

    increment = None  # TODO 5：计算第三步的更新。
    if increment is None:
        print('先完成 TODO 5。计算第三步的更新。')
        return

    precondition = None  # TODO 6：由正对角取平方根的倒数。
    if precondition is None:
        print('先完成 TODO 6。由正对角取平方根的倒数。')
        return

    normalized = None  # TODO 7：应用左右对角缩放。
    if normalized is None:
        print('先完成 TODO 7。应用左右对角缩放。')
        return

    radius = None  # TODO 8：计算 Gershgorin 圆盘的行半径。
    if radius is None:
        print('先完成 TODO 8。计算 Gershgorin 圆盘的行半径。')
        return

    assert increment[1]>increment[0]
    torch.testing.assert_close(normalized.diag(),torch.ones(2))
    print('稀疏步增量',increment.tolist(),'行半径',radius.tolist())


if __name__ == '__main__':
    main()
