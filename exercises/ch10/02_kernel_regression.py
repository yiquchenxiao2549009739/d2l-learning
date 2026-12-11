"""10.2 核汇聚与留一误差。"""
import torch


def main():
    x = torch.tensor([0., 1., 2., 3.])
    y = torch.tensor([0.1, 0.9, 0.2, -0.8])
    q = torch.tensor([0.9, 2.1])
    sigma = .4

    distance = None  # TODO 1：将每个查询与每个键做差。
    if distance is None:
        print('先完成 TODO 1。将每个查询与每个键做差。')
        return

    score = None  # TODO 2：根据带宽计算高斯核的对数打分。
    if score is None:
        print('先完成 TODO 2。根据带宽计算高斯核的对数打分。')
        return

    weights = None  # TODO 3：对每个查询将核分数归一化。
    if weights is None:
        print('先完成 TODO 3。对每个查询将核分数归一化。')
        return

    prediction = None  # TODO 4：将权重和值组合为预测。
    if prediction is None:
        print('先完成 TODO 4。将权重和值组合为预测。')
        return

    loo_scores = None  # TODO 5：令训练点轮流做查询，计算方形分数。
    if loo_scores is None:
        print('先完成 TODO 5。令训练点轮流做查询，计算方形分数。')
        return

    allow = None  # TODO 6：构造排除同编号键的布尔矩阵。
    if allow is None:
        print('先完成 TODO 6。构造排除同编号键的布尔矩阵。')
        return

    loo = None  # TODO 7：遮蔽对角线后沿键轴归一化。
    if loo is None:
        print('先完成 TODO 7。遮蔽对角线后沿键轴归一化。')
        return

    error = None  # TODO 8：计算留一预测与观测的均方误差。
    if error is None:
        print('先完成 TODO 8。计算留一预测与观测的均方误差。')
        return

    assert weights.shape == (2,4) and prediction.shape == (2,)
    torch.testing.assert_close(loo.diag(), torch.zeros(4))
    torch.testing.assert_close(loo.sum(1),torch.ones(4))
    assert error > 0
    print('核回归值',prediction.tolist(),'留一 MSE',float(error))


if __name__ == '__main__':
    main()
