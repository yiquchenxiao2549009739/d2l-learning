"""9.1 综合练习，补全两个重置顺序与一条固定门记忆路径。"""
import math

import torch


def main():
    dtype = torch.float64
    old = torch.tensor([1., 2.], dtype=dtype)
    reset = torch.tensor([0., 1.], dtype=dtype)
    update = torch.tensor([0.8, 0.2], dtype=dtype)
    weight = torch.tensor([[1., 2.], [3., 4.]], dtype=dtype)
    input_term = torch.tensor([0.1, -0.2], dtype=dtype)

    before = None  # TODO 1：先将重置门作用在旧状态，再做行矩阵相乘。
    after = None  # TODO 2：先做行矩阵相乘，再对结果应用重置门。
    if before is None or after is None:
        print('完成 TODO 1–2，检查矩阵如何混合状态坐标。')
        return

    textbook = None  # TODO 3：按教材重置顺序构造候选，加输入项并压缩。
    native = None  # TODO 4：按 PyTorch 重置顺序构造候选，循环偏置取零。
    new_h = None  # TODO 5：用 update 混合旧状态与教材候选。
    if any(value is None for value in (textbook, native, new_h)):
        print('完成 TODO 3–5，区分候选和最终写入的状态。')
        return
    assert not torch.allclose(before, after)
    assert new_h.shape == old.shape

    start = torch.tensor(0.5, dtype=dtype, requires_grad=True)
    current = start
    keep = 0.9
    for _ in range(12):
        current = None  # TODO 6：候选固定为 −0.2，执行一次状态混合。
        if current is None:
            print('完成 TODO 6，用固定更新门连接 12 个时间步。')
            return
    grad = None  # TODO 7：提取 current 相对于 start 的标量梯度。
    predicted = None  # TODO 8：写出 12 步直接梯度的理论值。
    if grad is None or predicted is None:
        print('完成 TODO 7–8，对照自动求导和时间链的乘积。')
        return
    assert math.isclose(float(grad), predicted, rel_tol=1e-12)
    print(f'候选 {textbook.tolist()} / {native.tolist()}，状态 {new_h.tolist()}')
    print(f'直接梯度 {float(grad):.9f}，解析值 {predicted:.9f}')


if __name__ == '__main__':
    main()
