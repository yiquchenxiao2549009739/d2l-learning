"""13.11 用全卷积网络输出每个像素的行人得分。"""
from lab import run, panels, picture, foot
from data import pedestrian, backbone, maps, as_image
from PIL import Image
import numpy as np
import torch
from torch import nn
from torchvision.transforms.functional import to_tensor


def dataset():
    x, y = [], []
    for i in range(170):
        photo, mask, _ = pedestrian(i)
        x.append(to_tensor(photo.resize((192,160), Image.Resampling.BILINEAR)))
        ids = np.array(mask.resize((192,160), Image.Resampling.NEAREST))
        y.append(torch.from_numpy(ids > 0).long())
    return torch.stack(x), torch.stack(y)


def decoder(channels):
    score = nn.Conv2d(channels, 2, kernel_size=1)
    up = nn.ConvTranspose2d(2, 2, 32, stride=16, padding=8, groups=2, bias=False)
    ramp = 1 - (torch.arange(32) - 15.5).abs()/16
    with torch.no_grad():
        up.weight.copy_(ramp[:,None] * ramp[None,:])
    return nn.Sequential(score, up)


def experiment(epochs, device):
    x, y = dataset()
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1311))
    train, valid = order[:138], order[138:]
    # 先固定主干，缓存每幅图的特征图。训练过程中只改解码器。
    features = maps(x, backbone(device)[:14], device)
    assert features.shape[2:] == (10, 12)
    head = decoder(features.size(1)).to(device)
    y = y.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=.006)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.,2.], device=device))
    scores = []
    for _ in range(epochs):
        for ids in train[torch.randperm(len(train))].split(16):
            logits = head(features[ids])
            loss = criterion(logits, y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = head(features[valid]).argmax(1)
            truth = y[valid]
            inter = (pred & truth).sum().item()
            union = (pred | truth).sum().item()
            scores.append(inter/union)
    assert pred.shape == truth.shape
    overlay = as_image(x[valid[0]])
    mask = pred[0].cpu().numpy().astype(bool)
    overlay[mask] = .5*overlay[mask] + [.02,.46,.37]
    fig, axes = panels("从一个类别到一张类别图   /   固定主干，学习像素得分", columns=3)
    picture(axes[0], as_image(x[valid[0]]), "验证集第 1 张")
    picture(axes[1], np.where(truth[0].cpu().numpy()[:,:,None]>0, [10,150,124], [231,239,239]), "真实行人区域")
    picture(axes[2], overlay, f"第 {epochs} 轮预测")
    foot(fig, f"10 × 12 的特征图恢复为 160 × 192    ·    验证集前景 IoU {scores[-1]:.1%}")
    d = dict(train=len(train), valid=len(valid), first_index=int(valid[0]), feature=list(features.shape),
             foreground_iou=scores, intersection=inter, union=union, accuracy=float((truth==pred).float().mean()))
    return fig, d, f"32 张验证图共用一个交集与并集，前景 IoU 为 {inter}/{union} = {scores[-1]:.2%}。"


if __name__ == "__main__":
    run(11, "预测对背景，是否也能勾准行人的轮廓？", "epochs", [16,1], experiment, "解码器训练轮数")
