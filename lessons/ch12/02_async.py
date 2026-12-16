"""12.2 让同一批矩阵乘法只跑一次，在提交和完成处各读一次钟。"""
from lab import arguments, compute, now_ms, show, wait, workload
from statistics import median
import torch


def measure(x, weight, count):
    wait(x)
    start = now_ms()
    result = compute(x, weight, count)
    submitted = now_ms()
    wait(result)
    finished = now_ms()
    return result, [submitted - start, finished - start]


def experiment(count, cpu):
    x, weight, device = workload(cpu)
    for _ in range(3):
        measure(x, weight, count)
    trials = []
    for _ in range(9):
        result, times = measure(x, weight, count)
        assert 0 <= times[0] <= times[1]
        trials.append(times)
    torch.testing.assert_close(result, x)
    return dict(device=device, size=len(x), count=count, trials_ms=trials,
                submit_ms=median(t[0] for t in trials), finish_ms=median(t[1] for t in trials),
                max_error=(result - x).abs().max().item())


if __name__ == "__main__":
    args = arguments(__doc__, "count", 48, (12, 48, 96), "矩阵乘法次数", devices=True)
    if args.guided:
        print("如果 Python 已经从函数返回，能否立刻停表？")
    d = experiment(args.count, args.cpu)
    print(d["device"], "方阵边长", d["size"])
    show(2, args, d, f"调用返回 {d['submit_ms']:.3f} ms，确认完成 {d['finish_ms']:.3f} ms。"
         "两次读数共用起点，不能相加。")
