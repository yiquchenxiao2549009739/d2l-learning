"""只负责把实验记录画成图，计时不含画图。"""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.patches import Patch, Rectangle
import numpy as np

INK = "#16374B"
BLUE = "#365E9F"
GREEN = "#00776F"
ORANGE = "#C65726"
PALE = "#E4EEF1"
MUTED = "#486476"


def setup(title, subtitle, *, left=.12, right=.95, bottom=.17, top=.76):
    fig, ax = plt.subplots(figsize=(7.5, 4.65))
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    fig.text(.04, .90, title, fontsize=17, weight="bold", color=INK)
    fig.text(.04, .817, subtitle, fontsize=11.5, color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALE, linewidth=1)
    ax.tick_params(length=0, pad=5)
    return fig, ax


def graph(d):
    fig, ax = setup("同一个预测值，两种执行方式",
                    f"四条目标值为 {', '.join(str(int(y)) for y in d['targets'])}    ·    两种损失的最大差为 {d['max_error']:g}")
    x, a, b = map(np.array, (d["weights"], d["eager"], d["fx"]))
    ax.plot(x, a, color=GREEN, label="直接执行", lw=3)
    ax.plot(x[::4], b[::4], "o", mfc="white", mec=ORANGE, mew=2, ms=7, label="FX 图执行")
    best = a.argmin()
    ax.scatter(x[best], a[best], s=90, color=INK, zorder=4)
    ax.annotate(f"最低点  w = {x[best]:g}", xy=(x[best], a[best]), xytext=(0, 40),
                textcoords="offset points", ha="center", color=INK,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.set(xlabel="共同的预测值 w", ylabel="平均损失", xticks=range(-1, 6))
    ax.set_ylim(bottom=0 if a.min() else -.3)
    ax.legend(loc="upper center", ncol=2)
    return fig


def asynchronous(d):
    cpu = d["device"] == "CPU"
    fig, ax = setup("同一起点，什么时候停表？",
                    f"{'CPU 同步对照' if cpu else 'CUDA 实测'}    ·    {d['count']} 次矩阵乘法    ·    9 次计时的中位数",
                    left=.20, bottom=.21, top=.73)
    times = [d["submit_ms"], d["finish_ms"]]
    ax.grid(False)
    ax.grid(axis="x", color=PALE)
    ax.barh([1, 0], times, height=.42, color=[ORANGE, GREEN])
    for i, value in enumerate(times):
        ax.text(value + .025*max(times), 1-i, f"{value:.3f}", va="center", fontsize=13)
    ax.set(yticks=[1, 0], yticklabels=["调用返回", "确认完成"],
           xlabel="从开始到读表的时间（毫秒）", xlim=(0, max(times)*1.34), ylim=(-.55, 1.55))
    return fig


def parallel(d):
    cpu = d["device"] == "CPU"
    fig, ax = setup("同样两件事，只移动等待的位置",
                    f"{'CPU 同步对照' if cpu else 'CPU 端时间线'}    ·    每行选总耗时居中的一次    ·    {d['count']} 次矩阵乘法",
                    left=.19, bottom=.20, top=.65)
    rows = [d["typical_ms"][key] for key in ("early", "late")]
    colors = [BLUE, ORANGE, GREEN]
    labels = ["矩阵计算" if cpu else "提交运算", "空等待函数" if cpu else "等待完成", "准备下一批"]
    longest = max(map(sum, rows))
    for i, order in enumerate(((0, 1, 2), (0, 2, 1))):
        elapsed = 0
        for k, part in zip(order, rows[i]):
            ax.barh(1-i, part, left=elapsed, height=.46, color=colors[k])
            elapsed += part
        ax.text(elapsed + .02*longest, 1-i, f"{elapsed:.2f}", va="center")
    ax.grid(False)
    ax.grid(axis="x", color=PALE)
    ax.set(yticks=[1, 0], yticklabels=["先等", "后等"], xlabel="主线程经过的时间（毫秒）",
           xlim=(0, longest*1.22), ylim=(-.55, 1.55))
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
              ncol=3, loc="lower center", bbox_to_anchor=(.45, 1.0), borderaxespad=0)
    return fig


def hardware(d):
    fig, ax = setup("同一批数据，每条样本要花多久？",
                    f"CPU 单线程    ·    {d['width']} × {d['width']} 权重矩阵    ·    数值越低越快",
                    left=.145, right=.84, top=.72)
    idx = np.arange(len(d["rows"]))
    for label, key, color in (("逐条调用", "row_us", ORANGE), ("整批调用", "batch_us", GREEN)):
        values = [r[key] for r in d["rows"]]
        ax.plot(idx, values, "o-", lw=2.8, ms=7, label=label, color=color)
        ax.annotate(f"{values[-1]:.2f}", (idx[-1], values[-1]), xytext=(12, 0),
                    textcoords="offset points", va="center", color=color)
    ax.set_xlabel("一个批次的样本数")
    ax.set_ylabel("微秒 / 条")
    ax.set_xticks(idx, [r["size"] for r in d["rows"]])
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.52, .98), ncol=2)
    return fig


def split(d):
    a, b = d["split"]
    fig, ax = setup(f"分成 {a} + {b} 条，谁的影响变大了？",
                    f"按组平均的梯度为 {d['naive']:g}    ·    按样本平均的梯度为 {d['weighted']:g}",
                    left=.13, top=.68)
    idx = np.arange(4)
    for delta, weights, label, color in ((-.18, d["per_example"], "按组平均", ORANGE),
                                         (.18, [.25]*4, "按样本平均", GREEN)):
        bars = ax.bar(idx+delta, weights, width=.34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v*100:.1f}%" for v in weights], fontsize=10, padding=3)
    ax.set(ylabel="每条样本的权重", ylim=(0, .6), yticks=[0,.25,.50])
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    ax.set_xticks(idx, [f"样本 {i+1}\n目标 {y:g}" for i, y in enumerate(d["targets"])])
    ax.axvline(a-.5, color=MUTED, ls="--", lw=1)
    ax.legend(ncol=2, bbox_to_anchor=(.50, .98), loc="lower center")
    return fig


def ddp(d):
    a, b = d["split"]
    fig, ax = setup("两个进程同步了，预测值就一定对吗？",
                    f"本机 CPU 双进程    ·    每步分到 {a} + {b} 条    ·    学习率 0.5",
                    top=.655)
    rank = d["ranks"][0]
    ax.plot(rank["naive"]["weights"], "--", color=ORANGE, lw=3, label="局部均值")
    ax.plot(rank["weighted"]["weights"], color=GREEN, lw=2.8, label="样本加权")
    ax.plot(d["reference"], "o", mec=INK, mfc="white", mew=1.8, ms=7, label="整批参照")
    ax.set(xticks=range(7), xlabel="完成的更新次数", ylabel="预测值 w", ylim=(-.12, 3.2))
    ax.legend(ncol=3, bbox_to_anchor=(.50, .99), loc="lower center")
    ax.set_xlim(-.25, 7.1)
    for mode, c in (("weighted", GREEN), ("naive", ORANGE)):
        if mode == "naive" and a == b:
            continue
        v = rank[mode]["weights"][-1]
        ax.text(6.15, v, f"{v:.3f}", color=c, va="center")
    return fig


def server(d):
    n = d["workers"]
    fig, ax = setup("跟踪环里第 0 块的值",
                    "从左到右读    ·    浅色是局部值，橙色是部分和，绿色是完整的和",
                    left=.135, right=.975, bottom=.19, top=.685)
    trace = np.array(d["first_key_trace"]).T
    total = d["sum"][0]
    for i in range(n):
        for j in range(2*n - 1):
            value = trace[i, j]
            c = GREEN if value == total else ("#FAC699" if value != trace[i, 0] else PALE)
            ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, facecolor=c))
            ax.text(j, i, f"{value:g}", va="center", ha="center", fontsize=10 if n>4 else 14,
                    color="white" if c == GREEN else INK)
    ax.grid(False)
    ax.set(xlim=(-.5, 2*n-1.5), ylim=(n-.5, -.5), xlabel="已完成的通信轮数",
           xticks=range(2*n-1), yticks=range(n), yticklabels=[f"节点 {i}" for i in range(n)])
    ax.axvline(n-.5, color=INK, ls="--", lw=1)
    ax.text((n-1)/2, -.5-n*.095, "初值与逐次相加", ha="center", va="center", color=INK)
    ax.text((3*n-2)/2, -.5-n*.095, "分发", ha="center", va="center", color=GREEN)
    return fig


def draw(n, data, path):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"],
                         "font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.labelpad": 6, "legend.frameon": False, "legend.fontsize": 11}):
        fig = [graph, asynchronous, parallel, hardware, split, ddp, server][n-1](data)
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
