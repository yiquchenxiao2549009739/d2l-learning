"""14.2 把一对真实邻居和噪声词分别打分，用小数字核对负采样目标。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE
import torch
from torch.nn import functional as F


def experiment(negatives, device):
    # 复用 14.1 里 like 对 milk、trains、rails 的三个分数，固定抽样结果方便核算。
    names = ["milk", "trains", "rails"][:1+negatives]
    scores = torch.tensor([2., -2., 0.])[:1+negatives]
    labels = torch.zeros_like(scores)
    labels[0] = 1
    terms = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    loss = terms.sum()
    prob = scores.sigmoid()
    ref = -prob[0].log() - (1-prob[1:]).log().sum()
    torch.testing.assert_close(loss, ref)
    fig, axes = panels("负采样   /   一次判断一个词对", gap=.40)
    fig.subplots_adjust(left=.135, right=.945, top=.76, bottom=.20)
    for i, (ax, values, title) in enumerate(zip(axes, [prob, terms], ["判为真邻居的概率", "每一对贡献的损失"])):
        bars = ax.barh(names, values.tolist(), height=.52, color=[GREEN]+[ORANGE]*negatives)
        ax.set(xlim=(0, 1.14), xticks=[0, .5, 1])
        ax.set_title(title, fontsize=13)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{v:.1%}" if i==0 else f"{v:.3f}" for v in values], padding=4)
    foot(fig, f"中心词 like    ·    绿色是真实邻居，橙色是噪声    ·    总损失 {loss:.3f}")
    return fig, dict(words=names, logits=scores.tolist(), labels=labels.tolist(),
                     prob=prob.tolist(), terms=terms.tolist(), loss=float(loss)), (
        f"1 个正例，{negatives} 个负例。各项损失加起来是 {loss:.3f}。")


if __name__ == "__main__":
    run(2, "一个得分为零的噪声词，为什么仍然产生损失？", "negatives", [2, 1], experiment, "固定噪声词的数量")
