"""10.5 手算多头的布局和按头消融。"""
import torch


def main():
    torch.manual_seed(10508)
    q = torch.randn(2,3,8)
    k = torch.randn(2,4,8)
    v = torch.randn(2,4,8)
    heads, width = 2, 4

    qh = None  # TODO 1：查询由 B,Q,8 按头变为 B,H,Q,4。
    if qh is None:
        print('先完成 TODO 1。查询由 B,Q,8 按头变为 B,H,Q,4。')
        return

    kh = None  # TODO 2：键由 B,K,8 按头变为 B,H,K,4。
    if kh is None:
        print('先完成 TODO 2。键由 B,K,8 按头变为 B,H,K,4。')
        return

    vh = None  # TODO 3：按相同规则组织值。
    if vh is None:
        print('先完成 TODO 3。按相同规则组织值。')
        return

    scores = None  # TODO 4：每个头计算缩放点积。
    if scores is None:
        print('先完成 TODO 4。每个头计算缩放点积。')
        return

    weights = None  # TODO 5：沿键轴归一化。
    if weights is None:
        print('先完成 TODO 5。沿键轴归一化。')
        return

    pooled = None  # TODO 6：各头读取自己的值。
    if pooled is None:
        print('先完成 TODO 6。各头读取自己的值。')
        return

    merged = None  # TODO 7：把头拼接回同一个查询的特征轴。
    if merged is None:
        print('先完成 TODO 7。把头拼接回同一个查询的特征轴。')
        return

    dropped = None  # TODO 8：将头索引 1 置零后再拼接。
    if dropped is None:
        print('先完成 TODO 8。将头索引 1 置零后再拼接。')
        return

    assert weights.shape == (2,2,3,4) and merged.shape == (2,3,8)
    torch.testing.assert_close(dropped[...,:width],merged[...,:width])
    assert not bool(dropped[...,width:].any())
    print('每头权重',tuple(weights.shape),'拼接',tuple(merged.shape))


if __name__ == '__main__':
    main()
