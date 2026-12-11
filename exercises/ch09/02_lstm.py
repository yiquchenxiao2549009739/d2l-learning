"""9.2 综合练习，从一个记忆步到两块状态的传递。"""
import math

import torch


def main():
    packed = torch.tensor([[1.1, -0.3, 0.8, 0.1, 0.2, 0.6, -1.0, 0.7]],
                          dtype=torch.float64)
    old_c = torch.tensor([[1.5, -0.6]], dtype=torch.float64, requires_grad=True)

    groups = None  # TODO 1：沿特征轴按 i,f,g,o 拆成四个两列张量。
    if groups is None:
        print('完成 TODO 1，注意分组沿最后一轴进行。')
        return
    raw_i, raw_f, raw_g, raw_o = groups

    gates = None  # TODO 2：对 i、f、o 使用相同的门激活，保持 i,f,o 顺序。
    g = None  # TODO 3：将候选限制在 (−1,1)。
    if gates is None or g is None:
        print('完成 TODO 2–3，区分门值与有符号候选。')
        return
    i, f, o = gates

    c = None  # TODO 4：按本步遗忘和写入得到新记忆。
    h = None  # TODO 5：用当前输出门读出新的隐状态。
    if c is None or h is None:
        print('完成 TODO 4–5，先更新 C，再读 H。')
        return
    assert c.shape == h.shape == (1, 2)
    assert float(h.abs().max()) < 1

    carry = None  # TODO 6：加层轴，构造下一批的 (H,C)，两项都分离计算图。
    if carry is None:
        print('完成 TODO 6，保持 H 和 C 两项都能继续传值。')
        return
    assert all(state.shape == (1, 1, 2) and not state.requires_grad for state in carry)

    grad = None  # TODO 7：对 c 的元素和求关于 old_c 的梯度。
    expected = None  # TODO 8：写出第一个坐标的单步直接梯度。
    if grad is None or expected is None:
        print('完成 TODO 7–8，对照当前记忆的直接路径。')
        return
    assert math.isclose(float(grad[0, 0]), float(expected), rel_tol=1e-12)
    print(f'C={c.tolist()} H={h.tolist()}，直接梯度 {grad.tolist()}')


if __name__ == '__main__':
    main()
