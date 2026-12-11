"""11.4 用同一有限梯度来源检查抽样和预条件。"""
import torch


def main():
    g = torch.tensor([[-3.,1.], [2.,3.], [1.,-4.], [0.,0.]])
    rng = torch.Generator().manual_seed(11409)
    initial = torch.tensor([3., -1.])
    t = 8

    expectation = None  # TODO 1：算均匀抽样的期望向量。
    if expectation is None:
        print('先完成 TODO 1。算均匀抽样的期望向量。')
        return

    variance = None  # TODO 2：按坐标计算总体方差。
    if variance is None:
        print('先完成 TODO 2。按坐标计算总体方差。')
        return

    perm = None  # TODO 3：生成四条数据的一次无放回顺序。
    if perm is None:
        print('先完成 TODO 3。生成四条数据的一次无放回顺序。')
        return

    draw = None  # TODO 4：生成同样数量的有放回索引。
    if draw is None:
        print('先完成 TODO 4。生成同样数量的有放回索引。')
        return

    epoch_gradient = None  # TODO 5：计算无放回一轮的平均梯度（参数固定）。
    if epoch_gradient is None:
        print('先完成 TODO 5。计算无放回一轮的平均梯度（参数固定）。')
        return

    draw_gradient = None  # TODO 6：计算有放回这次样本的平均梯度。
    if draw_gradient is None:
        print('先完成 TODO 6。计算有放回这次样本的平均梯度。')
        return

    rate = None  # TODO 7：将初始率 0.3 按 1/√(t+1) 衰减。
    if rate is None:
        print('先完成 TODO 7。将初始率 0.3 按 1/√(t+1) 衰减。')
        return

    next_point = None  # TODO 8：用第二次均值更新，并把第二坐标梯度缩小一半。
    if next_point is None:
        print('先完成 TODO 8。用第二次均值更新，并把第二坐标梯度缩小一半。')
        return

    torch.testing.assert_close(expectation,epoch_gradient)
    assert bool((variance > 0).all()) and next_point.shape == initial.shape
    print('抽样索引',draw.tolist(),'新参数',next_point.tolist())


if __name__ == '__main__':
    main()
