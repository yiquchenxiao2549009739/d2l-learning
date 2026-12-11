"""11.2 投影和 logsumexp 的两个数值证明。"""
import torch


def main():
    x = torch.tensor([3., -1.], dtype=torch.float64)
    y = x.new_tensor([-1., 2.])
    a = x.new_tensor([1., 2.])
    logits = x.new_tensor([0., 1., 2.])

    matrix = None  # TODO 1：构造投影到过原点直线的矩阵。
    if matrix is None:
        print('先完成 TODO 1。构造投影到过原点直线的矩阵。')
        return

    point_x = None  # TODO 2：用矩阵投影 x。
    if point_x is None:
        print('先完成 TODO 2。用矩阵投影 x。')
        return

    point_y = None  # TODO 3：用同一矩阵投影 y。
    if point_y is None:
        print('先完成 TODO 3。用同一矩阵投影 y。')
        return

    original = None  # TODO 4：计算投影前距离。
    if original is None:
        print('先完成 TODO 4。计算投影前距离。')
        return

    distance = None  # TODO 5：计算投影后距离。
    if distance is None:
        print('先完成 TODO 5。计算投影后距离。')
        return

    prob = None  # TODO 6：得到 logits 的 softmax。
    if prob is None:
        print('先完成 TODO 6。得到 logits 的 softmax。')
        return

    hessian = None  # TODO 7：用概率构造 logsumexp 的 Hessian。
    if hessian is None:
        print('先完成 TODO 7。用概率构造 logsumexp 的 Hessian。')
        return

    spectrum = None  # TODO 8：计算 Hessian 的特征值。
    if spectrum is None:
        print('先完成 TODO 8。计算 Hessian 的特征值。')
        return

    assert abs(float(point_x@a))<1e-12 and float(distance)<=float(original)
    assert float(spectrum.min())>-1e-12
    print('距离',float(original),float(distance),'谱',spectrum.tolist())


if __name__ == '__main__':
    main()
