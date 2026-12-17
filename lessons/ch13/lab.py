"""第 13 章公共入口。每节的 experiment 负责计算和画图。"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ch13"
LOCAL = ROOT / "artifacts/ch13"
REPORTS = ROOT / "reports/ch13"
for key, sub in [("MPLCONFIGDIR", "matplotlib"), ("CUDA_CACHE_PATH", "cuda"),
                 ("TEMP", "tmp"), ("TMP", "tmp"), ("TMPDIR", "tmp")]:
    folder = ROOT / ".cache" / sub
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

INK, GREEN, BLUE, ORANGE = "#17384b", "#00786e", "#365E9F", "#c95322"
AQUA, GOLD = "#32ffe4", "#ffbd32"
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


def picture(ax, image, caption=""):
    ax.imshow(image)
    ax.axis("off")
    if caption:
        ax.set_title(caption, fontsize=12, pad=8)


def box(ax, coords, color=AQUA, label="", **kw):
    x1, y1, x2, y2 = [float(v) for v in coords]
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, lw=2.2, fill=False, ec=color, **kw))
    if label:
        ax.text(x1, y1, label, color=INK, backgroundcolor=color, va="top",
                fontsize=10, clip_on=True)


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
        print(f"13.{n}  {question}", flush=True)
    torch.set_num_threads(3)
    torch.manual_seed(1300+n)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if n in (2, 7, 8, 11, 12, 13, 14) and not args.cpu and torch.cuda.is_available() else "cpu"
    fig, data, message = fn(value, device)
    folder = REPORTS if args.record else LOCAL
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    stem = f"13_{n}" + ("_compare" if args.record and value == options[1] else "")
    png = folder / "figures" / f"{stem}.png"
    fig.savefig(png, dpi=180, facecolor="white")
    plt.close(fig)
    if "submission" in data:
        table = data.pop("submission")
        csvfile = folder / f"{stem}_demo.csv"
        with csvfile.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file, lineterminator="\n").writerows(table)
        print("本地演示 CSV", csvfile)
    metrics = dict(section=f"13.{n}", device=device, option={flag:value},
                   seed=1300+n, torch=str(torch.__version__), **data)
    path = folder / f"{stem}_metrics.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf8")
    print(message)
    print("图", png)
    print("数据", path)
    query = f"?run={n}" if not args.record else (f"?compare={n}" if value == options[1] else "")
    url = (REPORTS / "index.html").as_uri()+query+f"#s{n}"
    print("看图讲解", url)
    if not args.no_open and sys.stdout.isatty():
        webbrowser.open(url)
