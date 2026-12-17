"""13.13 读小包、分层验证、重训，然后按每张图的 ID 输出类别。"""
from lab import run, panels, foot, GREEN
from data import contest
import torch
from torch import nn
from torch.nn.functional import cross_entropy


def classifier():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(384, 10))


def fit(x, y, ids, valid, augment):
    torch.manual_seed(1313)
    model = classifier().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    order = torch.Generator().manual_seed(13)
    flips = torch.Generator().manual_seed(1)
    history = []
    for _ in range(12):
        model.train()
        indices = torch.as_tensor(ids)[torch.randperm(len(ids), generator=order)]
        for i in indices.split(64):
            batch = x[i].clone()
            if augment:
                take = torch.rand(len(batch), generator=flips) < 0.5
                batch[take] = batch[take].flip(-1)
            loss = cross_entropy(model(batch), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        if valid:
            with torch.no_grad():
                logits = model(x[valid])
                history.append(float((logits.argmax(1) == y[valid]).float().mean()))
    return model, history


def experiment(augment, device):
    x, y, train, valid, ids, classes = contest()
    x, y = (x.to(device)-0.5)*2, y.to(device)
    _, curve = fit(x, y, train, valid, augment)
    final, _ = fit(x, y, list(range(len(y))), [], augment)
    with torch.no_grad():
        pred = final(x[len(y):]).argmax(1).tolist()
    table = [["id", "label"]] + [[key, classes[k]] for key, k in zip(ids, pred)]
    assert len(table) == 6 and len(set(ids)) == 5
    fig, (a,b) = panels("图像分类   /   验证模型，再给无标签图片填类别", gap=.26)
    fig.subplots_adjust(left=.10, bottom=.20, top=.77)
    a.plot(range(1,13), [v*100 for v in curve], "o-", color=GREEN)
    a.set(xlabel="训练轮数", ylabel="验证准确率（%）", xticks=[1,4,8,12], ylim=(0,100))
    a.grid(axis="y", alpha=.2)
    a.set_title("训练时随机翻转" if augment else "训练时不翻转")
    b.axis("off")
    cells = b.table(cellText=table[1:], colLabels=["图像 ID", "预测类别"], cellLoc="center",
                    loc="center", bbox=[0,0,1,1])
    cells.auto_set_font_size(False)
    cells.set_fontsize(12)
    for (r,c), cell in cells.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#d7eae6" if r == 0 else "#f1f5f7")
    b.set_title("重训后输出的 5 行")
    foot(fig, f"第 12 轮验证准确率 {curve[-1]:.1%}    ·    右表没有真实标签，不能算测试准确率")
    return fig, dict(train=len(train), valid=len(valid), classes=classes, accuracy=curve,
                     submission=table), f"验证 {curve[-1]:.1%}，全量重训后生成 5 行图像类别。"


if __name__ == "__main__":
    run(13, "哪些图片用来挑方案，哪些只需要输出预测？", "augment", [1,0], experiment, "训练时是否随机水平翻转")
