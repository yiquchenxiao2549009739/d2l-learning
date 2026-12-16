"""12.6 在本机启动两个 CPU 进程，亲眼验证 DDP 的梯度平均。"""
from lab import CACHE, arguments, show

from datetime import timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


def train(rank, cut, correct):
    # 两份网络都从 w=0 开始。rank 表示当前进程的编号。
    layer = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    torch.nn.init.zeros_(layer.weight)
    model = DDP(layer)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    targets = torch.tensor([1., 1., 1., 5.], dtype=torch.float64)
    y = (targets[:cut] if rank == 0 else targets[cut:]).view(-1, 1)
    x = torch.ones_like(y)
    world = dist.get_world_size()
    total = len(targets)
    trace = [0.0]
    gradients = []
    for _ in range(6):
        optimizer.zero_grad()
        errors = (model(x) - y).square() / 2
        loss = errors.sum() * world / total if correct else errors.mean()
        loss.backward()
        gradients.append(layer.weight.grad.item())
        optimizer.step()
        trace.append(layer.weight.item())
    return dict(weights=trace, gradients=gradients, samples=len(y))


def worker(rank, directory, cut):
    torch.set_num_threads(1)
    root = Path(directory)
    # Windows 上的 FileStore 使用短相对路径，避免中文目录的 URL 编码问题。
    os.chdir(root)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            store=dist.FileStore("store", 2),
                            timeout=timedelta(seconds=60))
    try:
        results = {"weighted": train(rank, cut, True), "naive": train(rank, cut, False)}
        (root / f"{rank}.json").write_text(json.dumps(results), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def experiment(cut):
    with TemporaryDirectory(dir=CACHE) as directory:
        mp.spawn(worker, args=(directory, cut), nprocs=2, join=True)
        ranks = [json.loads((Path(directory) / f"{i}.json").read_text(encoding="utf-8"))
                 for i in range(2)]
    reference = [2 * (1 - 0.5**k) for k in range(7)]
    for mode in ("weighted", "naive"):
        assert ranks[0][mode]["weights"] == ranks[1][mode]["weights"]
        assert ranks[0][mode]["gradients"] == ranks[1][mode]["gradients"]
    assert ranks[0]["weighted"]["weights"] == reference
    return dict(backend="CPU / Gloo", split=[cut, 4-cut], ranks=ranks, reference=reference)


if __name__ == "__main__":
    args = arguments(__doc__, "cut", 3, (2, 3), "第一个进程分得几条样本")
    if args.guided:
        print("两个进程的参数完全一致，是否足以证明它们算对了？")
    d = experiment(args.cut)
    rows = d["ranks"][0]
    show(6, args, d, f"两个进程始终一致。第 6 步按样本加权得到 {rows['weighted']['weights'][-1]}，"
         f"直接平均得到 {rows['naive']['weights'][-1]}，整批答案为 {d['reference'][-1]}。")
