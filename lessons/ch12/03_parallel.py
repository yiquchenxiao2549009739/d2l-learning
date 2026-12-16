"""12.3 把一次等待移到独立工作后面，比较相同任务的总耗时。"""
from lab import arguments, compute, now_ms, show, wait, workload
import torch


def prepare(raw):
    # 每行独立做标准化，模拟 CPU 准备下一批数据。
    centered = raw - raw.mean(dim=1, keepdim=True)
    return centered / (centered.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()


def schedule(x, weight, count, raw, early):
    wait(x)
    start = now_ms()
    result = compute(x, weight, count)
    first = now_ms()
    if early:
        wait(result)
        second = now_ms()
        batch = prepare(raw)
    else:
        batch = prepare(raw)
        second = now_ms()
        wait(result)
    end = now_ms()
    return result, batch, [first-start, second-first, end-second]


def experiment(count, cpu):
    x, weight, device = workload(cpu)
    raw = torch.randn(2048, 1024)
    expected = prepare(raw)
    rows = {"early": [], "late": []}
    for i in range(12):
        for early in ((True, False) if i % 2 == 0 else (False, True)):
            result, batch, trace = schedule(x, weight, count, raw, early)
            if i >= 3:
                rows["early" if early else "late"].append(trace)
            # 正确性核对在计时之外，CPU 和设备两份结果都要检查。
            assert torch.equal(batch, expected) and torch.equal(result, x)
            del result, batch
    typical = {k: sorted(v, key=sum)[4] for k, v in rows.items()}
    return dict(device=device, size=len(x), count=count, trials_ms=rows,
                typical_ms=typical, equal=True)


if __name__ == "__main__":
    args = arguments(__doc__, "count", 48, (12, 48, 96), "矩阵乘法次数", devices=True)
    if args.guided:
        print("准备下一批数据用到了上一批的结果吗？等在哪里更合适？")
    d = experiment(args.count, args.cpu)
    t = d["typical_ms"]
    print(d["device"], "两种次序的输出完全相同")
    show(3, args, d, f"先等再准备 {sum(t['early']):.3f} ms，先准备再等 {sum(t['late']):.3f} ms。"
         "看两行的终点，缩短等待有机会节约总时间。")
