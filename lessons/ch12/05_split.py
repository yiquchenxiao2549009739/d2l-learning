"""12.5 单机模拟两份模型。分组后，每条样本还有同样的发言权吗？"""
from lab import arguments, show
import torch


def gradient(targets):
    w = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    loss = (w - targets).square().mean() / 2
    loss.backward()
    return w.grad.item()


def experiment(cut):
    y = torch.tensor([1., 1., 1., 5.], dtype=torch.float64)
    groups = [y[:cut], y[cut:]]
    sizes = [len(g) for g in groups]
    local = [gradient(g) for g in groups]
    naive = sum(local) / 2
    weighted = sum(n * g for n, g in zip(sizes, local)) / len(y)
    full = gradient(y)
    assert weighted == full == -2
    assert (naive == full) == (cut == 2)
    return dict(targets=y.tolist(), split=sizes, local=local, full=full, naive=naive,
                weighted=weighted, lr=0.5, per_example=[1/(2*n) for n in sizes for _ in range(n)])


if __name__ == "__main__":
    args = arguments(__doc__, "cut", 3, (2, 3), "第一组分得几条样本")
    if args.guided:
        print("两组人数不同，两个局部均值能直接各占一半吗？")
    d = experiment(args.cut)
    print("分组大小", d["split"], "各组梯度", d["local"])
    show(5, args, d, f"整批 {d['full']}，按组平均 {d['naive']}，按样本加权 {d['weighted']}。"
         f"从 0 更新一步，正确的 w 为 {-d['lr']*d['weighted']}。")
