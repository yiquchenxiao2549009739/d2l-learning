"""11.1 同一机器学习问题的训练误差、评估误差和鞍点。"""
import torch


def main():
    x = torch.tensor([-1., -.5, 0., .5, 1.], dtype=torch.float64)
    y = x.sin() + torch.tensor([.1, -.1, .1, -.1, .1], dtype=x.dtype)
    grid = torch.linspace(-1, 1, 61, dtype=x.dtype)

    powers = None  # TODO 1：创建四阶多项式的幂次索引，含常数项。
    if powers is None:
        print('先完成 TODO 1。创建四阶多项式的幂次索引，含常数项。')
        return

    matrix = None  # TODO 2：创建训练设计矩阵。
    if matrix is None:
        print('先完成 TODO 2。创建训练设计矩阵。')
        return

    param = None  # TODO 3：用最小二乘拟合训练标签。
    if param is None:
        print('先完成 TODO 3。用最小二乘拟合训练标签。')
        return

    fitted = None  # TODO 4：计算训练点预测。
    if fitted is None:
        print('先完成 TODO 4。计算训练点预测。')
        return

    objective = None  # TODO 5：计算训练目标的平均平方误差。
    if objective is None:
        print('先完成 TODO 5。计算训练目标的平均平方误差。')
        return

    holdout = None  # TODO 6：计算独立网格对无噪声正弦的误差。
    if holdout is None:
        print('先完成 TODO 6。计算独立网格对无噪声正弦的误差。')
        return

    hessian = None  # TODO 7：计算原点处 x²−y² 的二维 Hessian。
    if hessian is None:
        print('先完成 TODO 7。计算原点处 x²−y² 的二维 Hessian。')
        return

    eigen = None  # TODO 8：算 Hessian 的两个实特征值。
    if eigen is None:
        print('先完成 TODO 8。算 Hessian 的两个实特征值。')
        return

    assert objective < 1e-20 and holdout > 0.005
    torch.testing.assert_close(eigen,x.new_tensor([-2.,2.]))
    print('训练和网格误差',float(objective),float(holdout))


if __name__ == '__main__':
    main()
