"""9.3 综合练习，手写两层时间递推并核对分段状态。"""
import torch
from torch import nn


def run_steps(core, x, state):
    h0, h1 = state.unbind(0)
    outputs = []
    for frame in x:
        first_input = None  # TODO 1：第 0 层的输入仿射项。
        first_memory = None  # TODO 2：第 0 层用旧 h0 计算循环仿射项。
        if first_input is None or first_memory is None:
            return None
        h0 = None  # TODO 3：计算第 0 层的当前隐状态。
        if h0 is None:
            return None
        second_input = None  # TODO 4：以当前 h0 计算第 1 层输入仿射项。
        second_memory = None  # TODO 5：第 1 层用旧 h1 计算循环仿射项。
        if second_input is None or second_memory is None:
            return None
        h1 = None  # TODO 6：计算第 1 层的当前隐状态。
        if h1 is None:
            return None
        outputs.append(h1)
    stacked = None  # TODO 7：按层首轴组织 (L,B,h) 的末状态。
    if stacked is None:
        return None
    return torch.stack(outputs), stacked


def main():
    torch.manual_seed(9309)
    core = nn.RNN(3, 4, num_layers=2, dtype=torch.float64)
    x = torch.randn(6, 2, 3, dtype=torch.float64)
    h = torch.randn(2, 2, 4, dtype=torch.float64)
    complete = run_steps(core, x, h)
    if complete is None:
        print('完成 TODO 1–7，注意同一步下层先更新。')
        return
    y, end = complete
    ref, ref_end = core(x, h)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(end, ref_end)

    first, boundary = run_steps(core, x[:3], h)
    tail = None  # TODO 8：从 boundary 开始运行最后三步。
    if tail is None:
        print('完成 TODO 8，检查两层的状态如何继续传递。')
        return
    last, final = tail
    torch.testing.assert_close(torch.cat([first, last]), y)
    torch.testing.assert_close(final, end)
    print(f'顶层输出 {tuple(y.shape)}，所有层末态 {tuple(end.shape)}，分段核对通过。')


if __name__ == '__main__':
    main()
