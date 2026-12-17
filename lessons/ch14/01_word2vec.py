"""14.1 用两张手设的二维词向量表，看同一句话怎样产生两种训练任务。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
import torch
from torch.nn import functional as F


def experiment(cbow, device):
    words = ["cats", "like", "milk", "trains", "rails"]
    # 两套参数分别供输入查表、候选词打分。这里先固定数值，14.4 再学习它们。
    source = torch.tensor([[1., 2], [2, 0], [-1, 2], [-1, 0], [0, -1]])
    target = torch.tensor([[1., 0], [0, 1], [1, 0], [-1, 0], [0, -1]])
    inputs, labels = ([0, 2], [1]) if cbow else ([1], [0, 2])
    query = source[inputs].mean(0)
    scores = target @ query
    prob = scores.softmax(dim=0)
    loss = -prob[labels].log().sum()
    ref = F.cross_entropy(scores.expand(len(labels), -1), torch.tensor(labels), reduction="sum")
    torch.testing.assert_close(loss, ref)
    mode = "CBOW" if cbow else "Skip-gram"
    fig, (a, b) = panels(f"{mode}   /   同一句话，换一个预测方向", gap=.34)
    fig.subplots_adjust(left=.065, right=.945, top=.76, bottom=.2)
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    a.set_title("蓝色是输入，橙色是要预测的词", fontsize=12)
    for i, x in enumerate([.12, .5, .88]):
        a.text(x, .66, words[i], ha="center", va="center", color="white", fontsize=14,
               bbox=dict(boxstyle="round,pad=.4", fc=BLUE if i in inputs else ORANGE, ec="none"))
    for x in [.12, .88]:
        xy, start = ((.5, .56), (x, .56)) if cbow else ((x, .56), (.5, .56))
        a.annotate("", xy=xy, xytext=start, arrowprops=dict(arrowstyle="->", color=GREEN,
                   connectionstyle="arc3,rad=" + str(.65 if xy[0]>start[0] else -.65), lw=2))
    a.text(.5, .16, "输入向量   "+str([int(q) for q in query]), ha="center", fontsize=14)
    bars = b.barh(words, prob.tolist(), color=[ORANGE if i in labels else "#c6d6e2" for i in range(5)])
    b.set(xlim=(0, 1), xticks=[0, .5, 1])
    b.invert_yaxis()
    b.set_title("全词表的预测概率", fontsize=12)
    b.bar_label(bars, labels=[f"{p:.1%}" for p in prob], padding=4, fontsize=11)
    foot(fig, f"手设词向量    ·    {len(labels)} 个目标的负对数概率之和 {loss:.3f}")
    return fig, dict(words=words, inputs=inputs, labels=labels, query=query.tolist(),
                     scores=scores.tolist(), probabilities=prob.tolist(), loss=float(loss)), (
        f"{mode} 输入 {[words[i] for i in inputs]}，预测 {[words[i] for i in labels]}，损失 {loss:.3f}。")


if __name__ == "__main__":
    run(1, "给出 like 猜两边，还是给出两边猜 like？", "cbow", [0, 1], experiment, "是否改用 CBOW")
