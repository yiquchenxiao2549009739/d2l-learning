"""10.1 注意力查询、权重和值。"""
import torch


def main():
    q = torch.tensor([[1., 0.], [0., 1.]])
    k = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    v = torch.tensor([[2., 0.], [0., 2.], [1., 1.]])

    raw = None  # TODO 1：让每个查询与每个键配对做点积。
    if raw is None:
        print('先完成 TODO 1。让每个查询与每个键配对做点积。')
        return

    scores = None  # TODO 2：按查询宽度缩放分数。
    if scores is None:
        print('先完成 TODO 2。按查询宽度缩放分数。')
        return

    weights = None  # TODO 3：在键轴做归一化。
    if weights is None:
        print('先完成 TODO 3。在键轴做归一化。')
        return

    totals = None  # TODO 4：统计每个查询分配的总权重。
    if totals is None:
        print('先完成 TODO 4。统计每个查询分配的总权重。')
        return

    top = None  # TODO 5：找每个查询读取最强的键索引。
    if top is None:
        print('先完成 TODO 5。找每个查询读取最强的键索引。')
        return

    output = None  # TODO 6：按权重汇聚值。
    if output is None:
        print('先完成 TODO 6。按权重汇聚值。')
        return

    replaced = None  # TODO 7：反向排列值，保持原权重再汇聚。
    if replaced is None:
        print('先完成 TODO 7。反向排列值，保持原权重再汇聚。')
        return

    uniform = None  # TODO 8：对零分数计算均匀分布。
    if uniform is None:
        print('先完成 TODO 8。对零分数计算均匀分布。')
        return

    assert raw.shape == (2,3) and top.tolist() == [0,1]
    torch.testing.assert_close(totals,torch.ones(2))
    torch.testing.assert_close(uniform @ v,v.mean(0).expand_as(output))
    assert not torch.allclose(output,replaced)
    print('行和',totals.tolist(),'输出',output.tolist())


if __name__ == '__main__':
    main()
