"""14.4 在 PTB 上训练两张独立的嵌入表，观察固定验证样本和近邻。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from ptb import corpus, make_batch
import torch
from torch import nn
from torch.nn import functional as F


def row_loss(model, batch):
    centers, candidates, labels, valid = batch
    v = model[0](centers)
    u = model[1](candidates)
    scores = torch.bmm(u, v.unsqueeze(2)).squeeze(2)
    terms = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    return (terms * valid).sum(1) / valid.sum(1)


def experiment(epochs, device):
    words, noise, train, valid, _ = corpus()
    def build(lines, seed):
        return [t.to(device) for t in make_batch(lines, 2, noise, seed)]
    training, held = build(train, 1403), build(valid, 1414)
    model = nn.ModuleList([nn.Embedding(len(words), 48, padding_idx=0) for _ in range(2)]).to(device)
    for table in model:
        nn.init.normal_(table.weight, std=.1)
        with torch.no_grad():
            table.weight[0].zero_()
    opt = torch.optim.Adam(model.parameters(), lr=.018)
    query = words.index("million")
    @torch.no_grad()
    def evaluate():
        values = F.normalize(model[0].weight, dim=1)
        scores = values @ values[query]
        scores[[0, query]] = -2
        vals, ids = scores.topk(5)
        return float(row_loss(model, held).mean()), [words[i] for i in ids], vals.tolist()
    @torch.no_grad()
    def train_loss():
        blocks = zip(*(t.split(4096) for t in training))
        return float(torch.cat([row_loss(model, block) for block in blocks]).mean())
    train_curve = [train_loss()]
    start, before, _ = evaluate()
    history = [start]
    for _ in range(epochs):
        order = torch.randperm(len(training[0]), device=device)
        for i in order.split(512):
            loss = row_loss(model, [t[i] for t in training]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        current, names, sims = evaluate()
        history.append(current)
        train_curve.append(train_loss())
    assert not model[0].weight[0].any()
    fig, (a, b) = panels("学习词向量   /   同一份验证词对，逐轮打分", gap=.55)
    fig.subplots_adjust(left=.10, right=.94, bottom=.23, top=.75)
    a.plot(history, "o-", lw=2, color=ORANGE, label="验证")
    a.plot(train_curve, "s-", lw=2, color=GREEN, label="训练")
    a.legend(loc="lower left", ncol=2, fontsize=10, columnspacing=.6)
    a.set(xlabel="训练轮数", ylim=(0, .8), xticks=range(epochs+1))
    a.set_title("损失（每行先取平均）", fontsize=12)
    a.grid(axis="y", alpha=.22)
    bars = b.barh(names, sims, color=BLUE)
    b.set_title("million 的近邻", fontsize=12)
    b.set(xlim=(0, 1.18), xticks=[0,.5,1], xlabel="余弦相似度")
    b.invert_yaxis()
    b.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    foot(fig, f"固定负样本    ·    {len(training[0]):,} 个训练中心    ·    验证损失从 {start:.3f} 到 {current:.3f}")
    data = dict(train=len(training[0]), valid=len(held[0]), vocab=len(words)-1, loss=history, train_loss=train_curve,
                before=before, neighbors=names, cosine=sims, positives=int(training[2].sum()))
    return fig, data, f"验证损失 {start:.4f} → {current:.4f}，million 的近邻为 {names}。"


if __name__ == "__main__":
    run(4, "词向量真的变了吗？检查损失和邻居。", "epochs", [8, 1], experiment, "训练轮数")
