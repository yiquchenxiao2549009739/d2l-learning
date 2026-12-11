"""11.6 在已知曲率的谷地里比较速度与参数更新。"""
import torch


def main():
    x = torch.tensor([3., -2.], dtype=torch.float64)
    h = torch.diag(x.new_tensor([.2, 4.]))
    beta, eta = .8, .15
    v0 = torch.zeros_like(x)

    grad1 = None  # TODO 1：由二次型构造第一步梯度。
    if grad1 is None:
        print('先完成 TODO 1。由二次型构造第一步梯度。')
        return

    v1 = None  # TODO 2：计算第一步速度。
    if v1 is None:
        print('先完成 TODO 2。计算第一步速度。')
        return

    x1 = None  # TODO 3：用速度更新参数。
    if x1 is None:
        print('先完成 TODO 3。用速度更新参数。')
        return

    grad2 = None  # TODO 4：重新计算 x1 的梯度。
    if grad2 is None:
        print('先完成 TODO 4。重新计算 x1 的梯度。')
        return

    v2 = None  # TODO 5：用新梯度与上一速度计算第二步速度。
    if v2 is None:
        print('先完成 TODO 5。用新梯度与上一速度计算第二步速度。')
        return

    x2 = None  # TODO 6：完成两次动量更新。
    if x2 is None:
        print('先完成 TODO 6。完成两次动量更新。')
        return

    pure2 = None  # TODO 7：从相同 x1 使用纯梯度更新一步。
    if pure2 is None:
        print('先完成 TODO 7。从相同 x1 使用纯梯度更新一步。')
        return

    analytic = None  # TODO 8：用谱方向的递推直接算 x2。
    if analytic is None:
        print('先完成 TODO 8。用谱方向的递推直接算 x2。')
        return

    torch.testing.assert_close(analytic,x2)
    assert not torch.allclose(pure2,x2)
    print('两步动量',x2.tolist(),'第二步无惯性',pure2.tolist())


if __name__ == '__main__':
    main()
