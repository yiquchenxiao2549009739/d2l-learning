"""11.3 检验步长、对角缩放与 Newton。"""
import torch


def main():
    a = torch.tensor([.2, 5.],dtype=torch.float64)
    initial = a.new_tensor([3., -2.])
    h = torch.diag(a)
    f = lambda x: .5*x@h@x

    gradient = None  # TODO 1：算二维二次型的梯度。
    if gradient is None:
        print('先完成 TODO 1。算二维二次型的梯度。')
        return

    next_point = None  # TODO 2：使用 0.1 的梯度下降走一步。
    if next_point is None:
        print('先完成 TODO 2。使用 0.1 的梯度下降走一步。')
        return

    valid_bound = None  # TODO 3：算由最大特征值得到的收缩步长上界。
    if valid_bound is None:
        print('先完成 TODO 3。算由最大特征值得到的收缩步长上界。')
        return

    diagonal = None  # TODO 4：按正对角曲率缩放梯度后走半步。
    if diagonal is None:
        print('先完成 TODO 4。按正对角曲率缩放梯度后走半步。')
        return

    direction = None  # TODO 5：求解 Hessian 线性方程，得到 Newton 增量。
    if direction is None:
        print('先完成 TODO 5。求解 Hessian 线性方程，得到 Newton 增量。')
        return

    optimum = None  # TODO 6：使用 Newton 增量更新一次。
    if optimum is None:
        print('先完成 TODO 6。使用 Newton 增量更新一次。')
        return

    old_loss = None  # TODO 7：计算初始目标值。
    if old_loss is None:
        print('先完成 TODO 7。计算初始目标值。')
        return

    new_loss = None  # TODO 8：计算第一次普通梯度下降的目标值。
    if new_loss is None:
        print('先完成 TODO 8。计算第一次普通梯度下降的目标值。')
        return

    assert f(optimum)<1e-20 and new_loss<old_loss and .1<valid_bound
    torch.testing.assert_close(diagonal,initial/2)
    print('普通步前后',float(old_loss),float(new_loss),'临界步长',float(valid_bound))


if __name__ == '__main__':
    main()
