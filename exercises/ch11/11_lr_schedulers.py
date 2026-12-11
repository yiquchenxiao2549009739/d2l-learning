"""11.11 一次生成可复核的学习率日程并检验里程碑。"""
from math import cos, pi


def main():
    base,end=.18,.02
    limit=8
    marks=[3,5]
    warm=2

    indices = None  # TODO 1：生成含末端的从零开始的索引。
    if indices is None:
        print('先完成 TODO 1。生成含末端的从零开始的索引。')
        return

    counts = None  # TODO 2：给每个索引统计已到达的里程碑数量。
    if counts is None:
        print('先完成 TODO 2。给每个索引统计已到达的里程碑数量。')
        return

    multistep = None  # TODO 3：生成乘数为 0.4 的分段日程。
    if multistep is None:
        print('先完成 TODO 3。生成乘数为 0.4 的分段日程。')
        return

    ratios = None  # TODO 4：把索引线性映射到零和一之间。
    if ratios is None:
        print('先完成 TODO 4。把索引线性映射到零和一之间。')
        return

    polynomial = None  # TODO 5：用指数 2 和两个端点组成多项式曲线。
    if polynomial is None:
        print('先完成 TODO 5。用指数 2 和两个端点组成多项式曲线。')
        return

    cosine = None  # TODO 6：从同一比率构造余弦曲线。
    if cosine is None:
        print('先完成 TODO 6。从同一比率构造余弦曲线。')
        return

    warmup = None  # TODO 7：生成前 warm 个索引的线性预热。
    if warmup is None:
        print('先完成 TODO 7。生成前 warm 个索引的线性预热。')
        return

    combined = None  # TODO 8：将预热和走到末端的余弦衰减拼接。
    if combined is None:
        print('先完成 TODO 8。将预热和走到末端的余弦衰减拼接。')
        return

    assert len(combined)==len(indices) and abs(combined[warm]-base)<1e-12
    assert round(multistep[5],8)==.0288
    assert polynomial[4]<cosine[4] and abs(combined[-1]-end)<1e-12
    print('预热曲线',[round(x,5) for x in combined])


if __name__ == '__main__':
    main()
