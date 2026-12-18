"""第 15 章公共入口。每节的 experiment 负责计算和画图。"""
import argparse
import json
import os
from pathlib import Path
import sys
import webbrowser
import hashlib

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ch15"
LOCAL = ROOT / "artifacts/ch15"
REPORTS = ROOT / "reports/ch15"
for key, sub in [("MPLCONFIGDIR", "matplotlib"), ("CUDA_CACHE_PATH", "cuda"),
                 ("TEMP", "tmp"), ("TMP", "tmp"), ("TMPDIR", "tmp")]:
    folder = ROOT / ".cache" / sub
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch

INK, GREEN, BLUE, ORANGE = "#17384b", "#00786e", "#365E9F", "#c95322"

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"],
                     "font.size": 12, "text.color": INK, "axes.unicode_minus": False,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlecolor": INK})


def panels(title, columns=2, rows=1, *, bottom=.15, top=.81, gap=.12):
    fig, axes = plt.subplots(rows, columns, figsize=(8.2, 4.85), squeeze=False)
    fig.subplots_adjust(left=.045, right=.955, bottom=bottom, top=top,
                        hspace=.33, wspace=gap)
    fig.text(.04, .91, title, weight="bold", fontsize=17)
    return fig, axes.ravel()


def foot(fig, note):
    fig.text(.5, .047, note, ha="center", fontsize=12, color=GREEN)


def run(n, question, flag, options, fn, hint):
    parser = argparse.ArgumentParser(description=question)
    parser.add_argument("--"+flag, type=int, default=options[0], choices=options, help=hint)
    parser.add_argument("--guided", action="store_true", help="先给出观察问题")
    parser.add_argument("--no-open", action="store_true", help="保存图后不打开网页")
    parser.add_argument("--cpu", action="store_true", help="强制用 CPU 运行")
    parser.add_argument("--record", action="store_true", help="重建讲义默认记录或指定的对照记录")
    args = parser.parse_args()
    value = getattr(args, flag)
    if args.record and (value not in options[:2] or args.cpu):
        parser.error("归档只支持手册中的两档参数与自动选用的设备。")
    if args.guided:
        print(f"15.{n}  {question}", flush=True)
    torch.set_num_threads(3)
    torch.manual_seed(1500+n)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if n in (2, 3, 5, 6, 7) and not args.cpu and torch.cuda.is_available() else "cpu"
    fig, data, message = fn(value, device)
    folder = REPORTS if args.record else LOCAL
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    stem = f"15_{n}" + ("_compare" if args.record and value == options[1] else "")
    png = folder / "figures" / f"{stem}.png"
    fig.savefig(png, dpi=180, facecolor="white")
    plt.close(fig)
    metrics = dict(section=f"15.{n}", device=device, option={flag:value},
                   seed=1500+n, torch=str(torch.__version__), **data)
    path = folder / f"{stem}_metrics.json"
    path.write_bytes((json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf8"))
    print(message)
    print("图", png)
    print("数据", path)
    query = f"?run={n}" if not args.record else (f"?compare={n}" if value == options[1] else "")
    url = (REPORTS / "index.html").as_uri()+query+f"#s{n}"
    print("看图讲解", url)
    if not args.no_open and sys.stdout.isatty():
        webbrowser.open(url)

def resource(name, root=DATA):
    # 只读本地资源，使用训练集和验证集，路径与准备方法见实验记录。
    fingerprints = {
        "imdb.json": "bfe352f819380fe6a233e494ee07eb934b1ac134e0b80bd3c0ab1d8043ff9fae",
        "snli.json": "7c858e6092898464af6452f8dc968fc935234eececa850351cebdc5088efd047",
        "glove.6B.50d.zip": "0b8703943ccdb6eb788e6f091b8946e82231bc4d",
        "bert.small.torch.zip": "c72329e68a732bef0452e4b96a1c341c8910f81f",
    }
    path = root / name
    digest = fingerprints[name]
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {name}，请按 reports/ch15/verification.md 准备。")
    h = hashlib.new("sha1" if len(digest) == 40 else "sha256")
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"{name} 校验失败，请按 reports/ch15/verification.md 核对版本。")
    return path
