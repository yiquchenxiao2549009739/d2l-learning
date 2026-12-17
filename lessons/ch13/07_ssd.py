"""13.7 两层小型 SSD。每图一个香蕉，每个锚框预测前景得分和四个偏移。"""
from lab import run, panels, picture, box, foot, GOLD, AQUA
from data import archive, bananas, backbone, maps
from detection import anchors, encode, decode
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.ops import box_iou, nms


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Conv2d(c,64,3,padding=1),
                                    nn.ReLU(), nn.Conv2d(64,5,1)) for c in (32,96)])

    def forward(self, fine, coarse):
        rows = []
        for feature, head in zip((fine, coarse), self.heads):
            pred = head(feature)
            rows.append(pred.flatten(2).transpose(1,2))
        output = torch.cat(rows, dim=1)
        return output[:,:,0], output[:,:,1:]


def targets(prior, truth):
    iou = box_iou(truth, prior)
    keep = iou >= .45
    keep[torch.arange(len(truth)), iou.argmax(1)] = True
    offsets = encode(prior, truth[:,None,:])
    torch.testing.assert_close(decode(prior, offsets), truth[:,None,:].expand_as(offsets))
    return keep, offsets


def experiment(epochs, device):
    with archive("banana-detection.zip") as z:
        train, a = bananas(z, "train", 0, 384)
        valid, b = bananas(z, "val", 0, 64)
    convert = T.Compose([T.Resize((128,128)), T.ToTensor()])
    x = torch.stack([convert(im) for im in train+valid])
    truth = torch.cat([a,b])/256
    prior = torch.cat([anchors(16,.18), anchors(8,.26)])
    positive, delta = targets(prior, truth[:len(a)])
    net = backbone(device)
    fine = maps(x, net[:7], device)
    with torch.no_grad():
        coarse = torch.cat([net[7:14](f) for f in fine.split(32)])
    assert (fine.shape[-1],coarse.shape[-1]) == (16,8)
    model = Heads().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    pos, delta = positive.to(device), delta.to(device)
    history = []
    for _ in range(epochs):
        losses = []
        for ids in torch.randperm(len(train)).split(32):
            scores, shifts = model(fine[ids],coarse[ids])
            active = pos[ids]
            cls = F.binary_cross_entropy_with_logits(scores, active.float(),
                                                     pos_weight=scores.new_tensor(40.))
            loc = F.smooth_l1_loss(shifts[active],delta[ids][active])
            loss = cls + 2 * loc
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses)/len(losses))
    with torch.no_grad():
        scores, shifts = model(fine[len(train):], coarse[len(train):])
        boxes = decode(prior, shifts.cpu()).clamp(0,1)
        probabilities = scores.sigmoid().cpu()
    assert boxes.shape[1] == len(prior) == 320
    # 已知每图恰有一个目标。按分数排序去重，再取最高分框。
    chosen = [nms(p,s,.5)[0].item() for p,s in zip(boxes,probabilities)]
    best = boxes[torch.arange(len(b)),chosen]
    overlaps = box_iou(best, b/256).diag()
    mean = float(overlaps.mean())
    hits = int((overlaps >= .5).sum())
    fig,axes = panels("单次前向   /   每张图从 320 个候选中取最高分框",columns=3)
    for j,ax in enumerate(axes):
        picture(ax, valid[j], f"验证图 {j}    IoU {overlaps[j]:.2f}")
        box(ax,b[j],AQUA)
        box(ax,best[j]*256,GOLD,ls="--")
    foot(fig, f"青色实线为标注    ·    黄色虚线为预测    ·    64 张图中 {hits} 张的 IoU 至少为 0.5")
    metrics = dict(train=len(train),valid=len(valid), positive=int(positive.sum()),
                   loss=history, mean_iou=mean, hits=hits, iou=overlaps.tolist(),
                   boxes=best.tolist())
    return fig, metrics, f"训练 {epochs} 轮，平均 IoU {mean:.3f}，达到 0.5 的有 {hits}/64 张。"


if __name__ == "__main__":
    run(7, "一张图怎样同时预测类别和位置？", "epochs", [12,1], experiment, "训练检测头的轮数")
