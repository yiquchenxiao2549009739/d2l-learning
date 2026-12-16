"""第 12 章共用的运行、计时与出图入口。实验代码只看各节的 experiment 即可。"""
import argparse
import json
import os
from pathlib import Path
import sys
import webbrowser
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/ch12"
LOCAL = ROOT / "artifacts/ch12"
CACHE = ROOT / ".cache/ch12"
CACHE.mkdir(parents=True, exist_ok=True)
for key, folder in (("MPLCONFIGDIR", "matplotlib"), ("CUDA_CACHE_PATH", "cuda"),
                    ("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp")):
    directory = ROOT / ".cache" / folder
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(directory)

import torch


def arguments(title, flag, default, choices, hint, *, devices=False):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--" + flag, default=default, type=int, choices=choices, help=hint)
    if devices:
        parser.add_argument("--cpu", action="store_true", help="只看 CPU 顺序执行的对照")
    parser.add_argument("--record", action="store_true", help="用默认设置重建讲义的图和数据")
    parser.add_argument("--no-open", action="store_true", help="只保存图，不启动浏览器")
    parser.add_argument("--guided", action="store_true", help="先给出观察问题")
    args = parser.parse_args()
    value = getattr(args, flag)
    if args.record and (value != default or getattr(args, "cpu", False)):
        parser.error("改参时请去掉 --record，结果会单独保存在 artifacts/ch12")
    torch.manual_seed(12)
    torch.set_num_threads(1)
    return args


def show(n, args, metrics, takeaway):
    from plots import draw

    folder = REPORTS if args.record else LOCAL
    images = folder / "figures"
    images.mkdir(parents=True, exist_ok=True)
    data = dict(section=f"12.{n}", torch=str(torch.__version__), **metrics)
    graph = images / f"12_{n}.png"
    draw(n, data, graph)
    record = folder / f"12_{n}_metrics.json"
    record.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(takeaway)
    print("图", graph)
    print("数据", record)
    page = REPORTS / "index.html"
    if page.exists():
        # 只替换刚刚运行的那幅图，其余六节保留讲义的默认结果。
        query = "" if args.record else f"?run={n}"
        address = f"{page.as_uri()}{query}#s{n}"
        print("看图讲解", address)
        if not args.no_open and sys.stdout.isatty():
            webbrowser.open(address)


def workload(cpu):
    """两节共用同一份矩阵工作量。右乘单位阵，便于逐元素核对。"""
    device = "cuda:0" if not cpu and torch.cuda.is_available() else "cpu"
    size = 1024 if device != "cpu" else 256
    x = torch.randn(size, size, device=device)
    identity = torch.eye(size, device=device)
    name = torch.cuda.get_device_name(0) if x.is_cuda else "CPU"
    return x, identity, name


def compute(x, weight, count):
    for _ in range(count):
        x = x @ weight
    return x


def wait(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)


def now_ms():
    return perf_counter() * 1000
