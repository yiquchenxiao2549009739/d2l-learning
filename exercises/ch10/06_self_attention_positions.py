"""10.6 构造位置编码并核对排列性质。"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch
from lessons.ch10.attention import MultiHead


def main():
    torch.manual_seed(10608)
    x = torch.randn(1,5,8)
    permutation = torch.tensor([4,1,0,3,2])
    layer = MultiHead(8,2)
    read = lambda t: layer(t,t,t)[0]

    position = None  # TODO 1：生成 0 到 4 的位置并保留一列。
    if position is None:
        print('先完成 TODO 1。生成 0 到 4 的位置并保留一列。')
        return

    frequency = None  # TODO 2：生成宽 8 的四个频率倍率。
    if frequency is None:
        print('先完成 TODO 2。生成宽 8 的四个频率倍率。')
        return

    phase = None  # TODO 3：用位置与频率组合角度。
    if phase is None:
        print('先完成 TODO 3。用位置与频率组合角度。')
        return

    code = None  # TODO 4：交错放置每组相位的正弦与余弦。
    if code is None:
        print('先完成 TODO 4。交错放置每组相位的正弦与余弦。')
        return

    moved = None  # TODO 5：重排词后运行无位置自注意力。
    if moved is None:
        print('先完成 TODO 5。重排词后运行无位置自注意力。')
        return

    expected = None  # TODO 6：运行无位置自注意力后重排输出。
    if expected is None:
        print('先完成 TODO 6。运行无位置自注意力后重排输出。')
        return

    fixed = None  # TODO 7：重排词但保持位置向量留在原槽位，再运行。
    if fixed is None:
        print('先完成 TODO 7。重排词但保持位置向量留在原槽位，再运行。')
        return

    shifted = None  # TODO 8：用原词和位置做注意力，然后重排输出。
    if shifted is None:
        print('先完成 TODO 8。用原词和位置做注意力，然后重排输出。')
        return

    torch.testing.assert_close(moved,expected)
    assert code.shape == (5,8) and not torch.allclose(fixed,shifted)
    print('位置 0',code[0].tolist(),'改序差',float((fixed-shifted).detach().abs().max()))


if __name__ == '__main__':
    main()
