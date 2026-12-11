"""11.8 平方梯度指数平均、有效步与 γ 边界。"""
import torch


def main():
    large = torch.tensor([4., 2.], dtype=torch.float64)
    small = large.new_tensor([1., .5])
    gamma, rate, eps = .75, .02, 1e-8
    start = torch.zeros_like(large)

    first = None  # TODO 1：应用第一步平方梯度 EMA。
    if first is None:
        print('先完成 TODO 1。应用第一步平方梯度 EMA。')
        return

    second = None  # TODO 2：在较小梯度下更新 EMA。
    if second is None:
        print('先完成 TODO 2。在较小梯度下更新 EMA。')
        return

    update = None  # TODO 3：从第二个 EMA 得到参数增量。
    if update is None:
        print('先完成 TODO 3。从第二个 EMA 得到参数增量。')
        return

    adagrad = None  # TODO 4：求同两步的平方梯度和。
    if adagrad is None:
        print('先完成 TODO 4。求同两步的平方梯度和。')
        return

    boundary = None  # TODO 5：计算 γ=1 从零启动后的平方梯度历史。
    if boundary is None:
        print('先完成 TODO 5。计算 γ=1 从零启动后的平方梯度历史。')
        return

    huge = None  # TODO 6：计算 γ=1 的更新量。
    if huge is None:
        print('先完成 TODO 6。计算 γ=1 的更新量。')
        return

    theory = None  # TODO 7：假设始终收到 small 平方，推导前两步的历史。
    if theory is None:
        print('先完成 TODO 7。假设始终收到 small 平方，推导前两步的历史。')
        return

    sample = None  # TODO 8：直接迭代两步恒定梯度求出同一结果。
    if sample is None:
        print('先完成 TODO 8。直接迭代两步恒定梯度求出同一结果。')
        return

    torch.testing.assert_close(sample,theory)
    assert bool((adagrad>second).all()) and float(huge.min())>10000
    print('正常步增量',update.tolist(),'边界增量',huge.tolist())


if __name__ == '__main__':
    main()
