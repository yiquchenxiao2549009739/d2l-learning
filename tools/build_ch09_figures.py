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


def bidirectional_figures():
    result = record(4)
    fig, ax = axes("填空概率")
    for offset, key, color, label in [(-.18, "forward_only", GREY, "左侧"),
                                      (.18, "posterior", TEAL, "左右两侧")]:
        ax.bar([offset, 1+offset], result["hmm"][key], width=.32, color=color, label=label)
    ax.set_xticks([0, 1], ["词元 0", "词元 1"])
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    save(fig, "9_4_hmm")

    fig, ax = axes("验证准确率")
    labels = ["单向 8", "双向 8+8", "单向 16"]
    rows = result["tags"]
    heights = [rows[k]["validation_accuracy"] for k in ("forward", "both", "forward_wide")]
    bars = ax.bar(labels, heights, width=.55, color=[GREY, TEAL, BLUE])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylim(0, 1.14)
    save(fig, "9_4_tags")


def translation_data_figures():
    result = record(5)
    fig, ax = axes("词表大小（含保留词元）", "训练句对数")
    for freq, style in [(1, "--"), (2, "-")]:
        rows = [item for item in result["sweep"] if item["min_frequency"] == freq]
        for label, key, color in [("源", "source_vocab", BLUE), ("目标", "target_vocab", GOLD)]:
            ax.plot([r["examples"] for r in rows], [r[key] for r in rows], "o"+style,
                    color=color, label=f"{label}，阈值 {freq}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 512, 2048, 8192], ["128", "512", "2048", "8192"])
    ax.legend(frameon=False)
    save(fig, "9_5_vocab")

    fig, ax = axes("训练句数", "有效长度（含 EOS）")
    row = result["folds"]["train"]
    for offset, label, key, color in [(-.18, "源", "source_length_bins", BLUE),
                                      (.18, "目标", "target_length_bins", GOLD)]:
        ax.bar([i+offset for i in range(3,11)], row[key][3:11], width=.32, color=color, label=label)
    ax.set_xticks(list(range(3,11)))
    ax.legend(frameon=False)
    save(fig, "9_5_lengths")


def interface_figure():
    result = record(6)["interfaces"]
    fig, ax = axes("每样本解码初态元素数")
    options = [("direct_gru", "GRU → GRU"), ("gru_to_lstm", "GRU → LSTM"),
               ("lstm_to_gru", "LSTM → GRU")]
    values = [sum(layers*width for layers, _, width in result[key]["initial_shapes"]) for key,_ in options]
    bars = ax.bar([label for _,label in options], values, width=.5, color=[TEAL, BLUE, GOLD])
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_ylim(0, max(values)+5)
    save(fig, "9_6_interface")


def seq2seq_figures():
    rows = record(7)["models"]
    cases = [("gru", "GRU", TEAL), ("no_mask", "无掩码", GREY),
             ("feedback", "预测反馈", GOLD), ("lstm", "LSTM", BLUE),
             ("wide_gru", "宽 GRU", "#734b91")]
    fig, ax = axes("验证困惑度", "参数更新次数")
    for key, label, color in cases:
        history = rows[key]["history"]
        ax.plot([r["step"] for r in history], [r["validation"]["perplexity"] for r in history],
                "o-", markersize=4, color=color, label=label)
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=2)
    save(fig, "9_7_ppl")

    fig, ax = axes("平均句级 BLEU-2")
    values = [rows[key]["generated_validation"]["mean_sentence_bleu2"] for key,_,_ in cases]
    bars = ax.bar([label for _,label,_ in cases], values, color=[c for _,_,c in cases], width=.55)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, max(values)+.045)
    save(fig, "9_7_bleu")


def search_figures():
    result = record(8)
    fig, ax = axes("返回序列的联合概率")
    w = result["toy"]["widths"]
    bars = ax.bar(["贪心", "束宽 2", "无剪枝"], [w[k]["probability"] for k in ("1","2","8")],
                  color=[GREY, TEAL, BLUE], width=.5)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, .4)
    save(fig, "9_8_toy")

    fig, ax = axes("平均句级 BLEU-2", "中位耗时（毫秒 / 句）")
    for row in result["translation"]:
        x = row["milliseconds_per_sentence"]
        y = row["scores"]["mean_sentence_bleu2"]
        ax.scatter(x, y, color=GOLD if row["alpha"] else TEAL)
        label = f'{row["width"]} / {row["alpha"]:g}'
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_ylim(.085, .13)
    ax.set_xlim(left=0, right=1.18*max(r["milliseconds_per_sentence"] for r in result["translation"]))
    ax.set_title("标注为束宽 / 长度指数", loc="left", fontsize=10)
    save(fig, "9_8_translation")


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

    bidirectional_figures()
    translation_data_figures()
    interface_figure()
    seq2seq_figures()
    search_figures()


if __name__ == "__main__":
    main()
