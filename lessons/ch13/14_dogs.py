"""13.14 给一张图输出 120 个概率。改变温度，观察置信度和排序。"""
from lab import run, panels, foot, GREEN, BLUE
from data import contest, backbone, maps
import torch
from torch import nn
from torch.nn.functional import cross_entropy


def fit(features, y, ids):
    torch.manual_seed(1314)
    head = nn.Linear(features.size(1), 120).to(features.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.005)
    for _ in range(22):
        for batch in torch.as_tensor(ids)[torch.randperm(len(ids))].split(64):
            loss = cross_entropy(head(features[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()


def experiment(temperature, device):
    x, y, train, valid, ids, classes = contest(dogs=True)
    assert len(classes) == len(valid) == 120
    features = maps(x, backbone(device), device).mean((2, 3))
    y = y.to(device)
    head = fit(features, y, train)
    logits = head(features[valid]).detach()
    acc = float((logits.argmax(1) == y[valid]).float().mean())
    nll = float(cross_entropy(logits / temperature, y[valid]))
    final = fit(features, y, list(range(len(y))))
    scores = final(features[len(y):]).detach()
    prob = (scores / temperature).softmax(dim=1)
    torch.testing.assert_close(prob.sum(1), torch.ones_like(prob[:, 0]))
    assert torch.equal(scores.argmax(1), prob.argmax(1))
    table = [["id"] + classes] + [[key] + row for key, row in zip(ids, prob.tolist())]
    assert len(table) == 11 and all(len(row) == 121 for row in table)
    top = scores[0].topk(4).indices
    fig,(a,b) = panels("细粒度分类   /   改变温度，观察同一张照片的概率", gap=.40)
    fig.subplots_adjust(left=.09, bottom=.20, top=.76)
    for ax, t, col in [(a,1,BLUE), (b,temperature,GREEN)]:
        values = (scores[0]/t).softmax(0)[top].cpu().tolist()
        ax.barh(range(4), values, color=col, height=.58)
        for j,v in enumerate(values):
            ax.text(v+.025 if v < .76 else v-.025, j, f"{v:.1%}", va="center", fontsize=11,
                    ha="left" if v < .76 else "right", color="#17384b" if v < .76 else "white")
        ax.set(xticks=[0,.5,1], xlim=(0,1), yticks=[], ylim=(3.6,-.6))
        for j in range(4):
            ax.text(.01,j-.34,classes[top[j].item()].replace("_"," "), fontsize=10, va="bottom")
        ax.set_title(f"{'基准' if ax == a else '本次'}   T = {t}",pad=16)
        ax.spines["left"].set_visible(False)
    foot(fig, f"首张测试图仅显示前四名    ·    每行 120 类概率和为 1    ·    验证交叉熵 {nll:.3f}")
    d = dict(train=len(train), valid=len(valid), accuracy=acc, log_loss=nll,
             first_top4=[classes[i] for i in top.tolist()], first_prob=prob[0,top].tolist(),
             max_sum_error=float((prob.sum(1)-1).abs().max()), submission=table)
    return fig, d, f"验证准确率 {acc:.2%}，交叉熵 {nll:.4f}，已生成 10 行 120 类概率。"


if __name__ == "__main__":
    run(14, "第一名相同，交叉熵也相同吗？", "temperature", [2,1,4], experiment, "softmax 前的温度")
