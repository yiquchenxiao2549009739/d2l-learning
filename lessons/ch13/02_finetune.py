"""13.2 把已有的图像特征用在热狗二分类，选择是否解冻最后一个卷积块。"""
from lab import run, panels, foot, GREEN, ORANGE
from data import archive, load_rgb, backbone, maps
import torch
from torch import nn
from torchvision import transforms as T


def dataset():
    transform = T.Compose([T.Resize(172), T.CenterCrop(160), T.ToTensor()])
    x, y, train, valid = [], [], [], []
    with archive("hotdog.zip") as z:
        for target, label in enumerate(["not-hotdog", "hotdog"]):
            paths = sorted(p for p in z.namelist()
                           if p.startswith(f"hotdog/train/{label}/") and p.endswith(".png"))
            for i,path in enumerate(paths[:120]):
                (train if i < 96 else valid).append(len(x))
                x.append(transform(load_rgb(z,path)))
                y.append(target)
    return torch.stack(x), torch.tensor(y), train, valid


def experiment(tail, device):
    x, y, train, valid = dataset()
    net = backbone(device)
    features = maps(x, net[:-1], device)
    last = net[-1].eval().requires_grad_(bool(tail))
    head = nn.Linear(1280, 2).to(device)
    model = nn.Sequential(last, nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)
    optimizer = torch.optim.SGD([
        {"params": last.parameters(), "lr": .001},
        {"params": head.parameters(), "lr": .01}], momentum=.9)
    y = y.to(device)
    ce = nn.CrossEntropyLoss()
    before = last[0].weight.detach().clone()
    history = []
    for epoch in range(7):
        if epoch:
            for i in torch.as_tensor(train)[torch.randperm(len(train))].split(32):
                loss = ce(model(features[i]), y[i])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            scores = model(features[valid])
            history.append([float(ce(scores,y[valid])), float((scores.argmax(1)==y[valid]).float().mean())])
    change = float((before-last[0].weight.detach()).abs().max())
    assert (change > 0) == bool(tail)
    fig, (a,b) = panels("微调   /   旧特征配上一个新分类头", gap=.32, top=.78, bottom=.2)
    fig.subplots_adjust(left=.105)
    for i,(ax,label,col) in enumerate([(a,"验证交叉熵",ORANGE),(b,"验证准确率",GREEN)]):
        ax.plot([v[i] for v in history], "o-", color=col, lw=2)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.25)
        ax.set_xlabel("训练轮数")
    b.set_ylim(0,1.05)
    foot(fig, f"{'微调最后一块' if tail else '冻结全部主干'}    ·    末块卷积权重最大变化 {change:.5f}    ·    末轮准确率 {history[-1][1]:.1%}")
    return fig, dict(train=len(train), valid=len(valid), validation=history, max_change=change), (
        f"末块权重最大变化 {change:.6f}，验证准确率 {history[0][1]:.2%} → {history[-1][1]:.2%}。")


if __name__ == "__main__":
    run(2, "换分类任务时，哪些参数需要重新学？", "tail", [1,0], experiment, "是否微调主干末块")
