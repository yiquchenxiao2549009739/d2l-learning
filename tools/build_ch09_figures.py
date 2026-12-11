"""从第 9 章正式实验记录生成手册用图。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/ch09"
TEAL, BLUE, GOLD, GREY = "#147e83", "#26648b", "#9e6019", "#657987"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / f"{name}.png", dpi=160)
    plt.close(fig)


def axes(y, x=None):
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    ax.set_ylabel(y)
    if x:
        ax.set_xlabel(x)
    ax.grid(axis="y", color="#d7e2e9", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def trace(record, series, name):
    fig, ax = axes("验证困惑度", "参数更新次数")
    for key, label, color, style in series:
        points = record["models"][key]["trace"]
        ax.plot([p["updates"] for p in points],
                [p["validation"]["perplexity"] for p in points],
                style, color=color, label=label, linewidth=2, markersize=4)
    ax.legend(frameon=False)
    save(fig, name)


def record(section):
    return json.loads((REPORTS / f"9_{section}_metrics.json").read_text(encoding="utf-8"))


def main():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 11, "axes.unicode_minus": False})
    (REPORTS / "figures").mkdir(exist_ok=True)

    gru = record(1)
    fig, ax = axes("直接梯度", "固定更新门 z")
    ax.bar([str(p["keep"]) for p in gru["memory"]],
           [p["direct_gradient"] for p in gru["memory"]], color=TEAL, width=.54)
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 4)
    save(fig, "9_1_memory")
    trace(gru, [("rnn", "普通 RNN", GREY, "o-"), ("gru", "内置 GRU", TEAL, "s-"),
                ("textbook", "教材 GRU", GOLD, "^-")], "9_1_training")

    lstm = record(2)
    fig, ax = axes("第 20 步的状态值", "固定遗忘门 f")
    points = lstm["cell"]
    x = range(len(points))
    for offset, key, color, label in [(-.18, "cell", BLUE, "记忆 C"),
                                      (.18, "hidden", GOLD, "隐状态 H")]:
        ax.bar([i + offset for i in x], [p[key] for p in points],
               color=color, width=.32, label=label)
    ax.set_xticks(list(x), [str(p["forget"]) for p in points])
    ax.legend(frameon=False)
    save(fig, "9_2_cell")
    trace(lstm, [("lstm", "内置 LSTM", BLUE, "o-"), ("manual", "手写 LSTM", GOLD, "x--")],
          "9_2_training")

    fig, ax = axes("闭环 RMSE", "预测步长")
    values = lstm["regression"]["closed"]
    horizons = [p["horizon"] for p in values]
    ax.plot(horizons, [p["rmse"] for p in values], "o-", color=TEAL, linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons, [str(h) for h in horizons])
    ax.set_ylim(bottom=0)
    save(fig, "9_2_forecast")

    deep = record(3)
    fig, ax = axes("验证困惑度")
    cases = [("lstm_2l_10k", "两层 LSTM\n10k"), ("gru_2l_10k", "两层 GRU\n10k"),
             ("lstm_1l_10k", "单层 LSTM\n10k"), ("lstm_2l_20k", "两层 LSTM\n20k")]
    ppl = [deep["models"][k]["trace"][-1]["validation"]["perplexity"] for k, _ in cases]
    bars = ax.bar([label for _, label in cases], ppl, color=[BLUE, GREY, GOLD, TEAL], width=.58)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylim(0, 13)
    save(fig, "9_3_validation")

    fig, ax = axes("留出困惑度")
    for offset, p, label, color in [(-.18, "held_a", "来源 A", BLUE),
                                     (.18, "held_b", "来源 B", GOLD)]:
        values = [deep["mixture"][case][p] for case in ("A_only", "mixed")]
        bars = ax.bar([offset, 1 + offset], values, color=color, width=.32, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks([0, 1], ["仅用 A", "A 与 B 各半"])
    ax.set_ylim(0, 12)
    ax.legend(frameon=False)
    save(fig, "9_3_mixture")


if __name__ == "__main__":
    main()
