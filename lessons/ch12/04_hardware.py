"""12.4 相同的矩阵乘法，逐条做和整批做，每条样本花多久？"""
from lab import arguments, now_ms, show
from statistics import median
import torch


def by_row(x, weight):
    return torch.cat([row[None, :] @ weight for row in x])


def by_batch(x, weight):
    return x @ weight


def elapsed(fn, x, weight):
    repeats = max(2, 128 // len(x))
    start = now_ms()
    for _ in range(repeats):
        fn(x, weight)
    return (now_ms() - start) * 1000 / (repeats * len(x))


def experiment(width):
    raw = torch.randn(256, width, dtype=torch.float64)
    weight = torch.randn(width, width, dtype=raw.dtype)
    rows = []
    for size in [1, 4, 16, 64, 256]:
        x = raw[:size]
        a, b = by_row(x, weight), by_batch(x, weight)
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
        timings = {"row": [], "batch": []}
        methods = [("row", by_row), ("batch", by_batch)]
        for i in range(11):
            for key, fn in (methods if i % 2 == 0 else methods[::-1]):
                us = elapsed(fn, x, weight)
                if i >= 2:
                    timings[key].append(us)
        rows.append(dict(size=size, row_us=median(timings["row"]),
                         batch_us=median(timings["batch"]), trials_us=timings,
                         max_error=(a-b).abs().max().item()))
    return dict(device="CPU", threads=torch.get_num_threads(), width=width,
                weight_bytes=weight.numel() * weight.element_size(), rows=rows)


if __name__ == "__main__":
    args = arguments(__doc__, "width", 256, (64, 256, 512), "输入和输出的特征数")
    if args.guided:
        print("同一张权重表被 256 条样本使用，能把 256 次调用合成几次？")
    d = experiment(args.width)
    row = d["rows"][-1]
    show(4, args, d, f"批量 256 时，逐条 {row['row_us']:.3f} 微秒/条，"
         f"整批 {row['batch_us']:.3f} 微秒/条。比较同一批量下两种写法。")
