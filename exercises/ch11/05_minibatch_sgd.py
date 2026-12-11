"""11.5 批量线性回归、尾批和重复样本。"""
import torch


def main():
    x = torch.tensor([[1.,0.],[1.,1.],[1.,2.]])
    y = torch.tensor([1.,3.,5.])
    w = torch.zeros(2)

    prediction = None  # TODO 1：对全批计算线性预测。
    if prediction is None:
        print('先完成 TODO 1。对全批计算线性预测。')
        return

    residual = None  # TODO 2：求原始误差向量。
    if residual is None:
        print('先完成 TODO 2。求原始误差向量。')
        return

    gradient = None  # TODO 3：求整个批的平均平方误差梯度。
    if gradient is None:
        print('先完成 TODO 3。求整个批的平均平方误差梯度。')
        return

    tail_x = None  # TODO 4：从设计矩阵切一个只有一条的尾批。
    if tail_x is None:
        print('先完成 TODO 4。从设计矩阵切一个只有一条的尾批。')
        return

    tail_y = None  # TODO 5：从目标中切出同一个尾批。
    if tail_y is None:
        print('先完成 TODO 5。从目标中切出同一个尾批。')
        return

    tail_gradient = None  # TODO 6：按尾批实际样本数计算梯度。
    if tail_gradient is None:
        print('先完成 TODO 6。按尾批实际样本数计算梯度。')
        return

    duplicate = None  # TODO 7：用同一个公式计算复制数据两次的平均梯度。
    if duplicate is None:
        print('先完成 TODO 7。用同一个公式计算复制数据两次的平均梯度。')
        return

    theta = None  # TODO 8：用 0.05 的率应用一次原全批梯度。
    if theta is None:
        print('先完成 TODO 8。用 0.05 的率应用一次原全批梯度。')
        return

    torch.testing.assert_close(gradient,duplicate)
    torch.testing.assert_close(tail_gradient,torch.tensor([-10.,-20.]))
    assert ((x@theta-y)**2).mean() < residual.square().mean()
    print('尾批梯度',tail_gradient.tolist(),'更新',theta.tolist())


if __name__ == '__main__':
    main()
