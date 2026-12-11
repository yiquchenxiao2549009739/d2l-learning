"""10.3 异维双线性打分与全空遮蔽。"""
import torch


def main():
    q = torch.tensor([[1., .5], [.5, 1.], [2., 0.]])
    k = torch.eye(3)
    bridge = torch.tensor([[0., 1., 0.], [1., 0., 1.]])
    v = torch.tensor([[1., 0.], [0., 1.], [2., 2.]])
    lengths = torch.tensor([3, 2, 0])

    projected = None  # TODO 1：将查询投影到键的特征宽度。
    if projected is None:
        print('先完成 TODO 1。将查询投影到键的特征宽度。')
        return

    scores = None  # TODO 2：对投影查询和键做点积。
    if scores is None:
        print('先完成 TODO 2。对投影查询和键做点积。')
        return

    allowed = None  # TODO 3：根据有效长度生成掩码。
    if allowed is None:
        print('先完成 TODO 3。根据有效长度生成掩码。')
        return

    blocked = None  # TODO 4：将被遮蔽的分数设为负无穷。
    if blocked is None:
        print('先完成 TODO 4。将被遮蔽的分数设为负无穷。')
        return

    safe = None  # TODO 5：将全空行临时表示为有限数。
    if safe is None:
        print('先完成 TODO 5。将全空行临时表示为有限数。')
        return

    distribution = None  # TODO 6：沿键轴计算 softmax。
    if distribution is None:
        print('先完成 TODO 6。沿键轴计算 softmax。')
        return

    weights = None  # TODO 7：将包括空行在内的不可读权重清零。
    if weights is None:
        print('先完成 TODO 7。将包括空行在内的不可读权重清零。')
        return

    result = None  # TODO 8：对值向量做加权。
    if result is None:
        print('先完成 TODO 8。对值向量做加权。')
        return

    assert scores.shape == (3,3) and result.shape == (3,2)
    torch.testing.assert_close(weights.sum(-1),torch.tensor([1.,1.,0.]))
    assert not bool(weights[~allowed].any()) and not bool(result[-1].any())
    print('有效行和',weights.sum(-1).tolist(),'输出',result.tolist())


if __name__ == '__main__':
    main()
