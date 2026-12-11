"""11.9 逐步复现两个状态量互相校准。"""
import torch


def main():
    g = torch.tensor([2., -.5],dtype=torch.float64)
    u = s = torch.zeros_like(g)
    rho, eps = .9, 1e-5

    first_s = None  # TODO 1：更新第一步平方梯度 EMA。
    if first_s is None:
        print('先完成 TODO 1。更新第一步平方梯度 EMA。')
        return

    first_step = None  # TODO 2：用旧 u 和新 s 算内部增量。
    if first_step is None:
        print('先完成 TODO 2。用旧 u 和新 s 算内部增量。')
        return

    first_u = None  # TODO 3：把内部增量平方记入 u。
    if first_u is None:
        print('先完成 TODO 3。把内部增量平方记入 u。')
        return

    formula = None  # TODO 4：不用 first_step 的平方，直接写出相同的新 u。
    if formula is None:
        print('先完成 TODO 4。不用 first_step 的平方，直接写出相同的新 u。')
        return

    second_s = None  # TODO 5：假设下一梯度等于 g 的一半，更新 s。
    if second_s is None:
        print('先完成 TODO 5。假设下一梯度等于 g 的一半，更新 s。')
        return

    second_step = None  # TODO 6：用 first_u 和 second_s 算第二步增量。
    if second_step is None:
        print('先完成 TODO 6。用 first_u 和 second_s 算第二步增量。')
        return

    total = None  # TODO 7：从参数零初值算两步后的参数。
    if total is None:
        print('先完成 TODO 7。从参数零初值算两步后的参数。')
        return

    zero_lr = None  # TODO 8：外部倍率设 0，求第一步真实参数增量。
    if zero_lr is None:
        print('先完成 TODO 8。外部倍率设 0，求第一步真实参数增量。')
        return

    torch.testing.assert_close(first_u,formula)
    assert not bool(zero_lr.any()) and float(total.norm())>0
    print('两步状态',first_u.tolist(),total.tolist())


if __name__ == '__main__':
    main()
