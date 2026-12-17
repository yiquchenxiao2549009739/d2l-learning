"""13.4 训练时匹配标注，预测时压掉重复框。分数与候选框是可核算的示例。"""
from lab import run, panels, picture, foot, box, AQUA, GOLD
from data import sample
from torchvision.ops import box_iou, batched_nms
import torch


def experiment(nms, device):
    photo = sample("catdog.jpg")
    truth = torch.tensor([[60.,45.,378.,516.], [400.,112.,655.,493.]])
    anchors = torch.tensor([[45.,35.,360.,500.], [78.,61.,398.,520.],
                            [386.,94.,655.,480.], [2.,4.,110.,120.]])
    best, match = box_iou(anchors, truth).max(dim=1)
    target = torch.where(best >= .5, match+1, 0)
    assert target.tolist() == [1,1,2,0]
    # 分开演示预测阶段，候选框已经做过位置修正。
    boxes = torch.tensor([[60.,45.,378.,516.], [98.,65.,400.,530.], [400.,112.,655.,493.]])
    scores = torch.tensor([.95, .78, .93])
    labels = torch.tensor([1,1,2])
    keep = batched_nms(boxes, scores, labels, nms/100)
    overlap = box_iou(boxes[:1], boxes[1:2]).item()
    assert (1 in keep) == (overlap <= nms/100)
    fig, axes = panels("同一只狗，两个高分框   /   该留下几个？", gap=.06)
    for ax, ids, title in zip(axes, [range(3), keep.tolist()], ["人工候选与分数", f"同类 NMS 门槛 {nms/100:.2f}"]):
        picture(ax, photo, title)
        for i in ids:
            if i == 1:
                box(ax, boxes[i], "#de4e94", ls="--")
                ax.text(386, 515, f"{scores[i]:.2f}", va="bottom", ha="right",
                        color="white", backgroundcolor="#a92068", fontsize=10)
            else:
                box(ax, boxes[i], AQUA if i == 0 else GOLD, f"{scores[i]:.2f}")
    foot(fig, f"两个狗框的 IoU 为 {overlap:.3f}    ·    筛选后保留 {len(keep)} 个框")
    return fig, dict(iou=overlap, labels=target.tolist(), matched_iou=best.tolist(),
                     kept=keep.tolist()), f"训练标签 {target.tolist()}，推理时按分数保留索引 {keep.tolist()}。"


if __name__ == "__main__":
    run(4, "两个高分框会不会报了同一只狗两次？", "nms", [50,90], experiment, "NMS 的 IoU 百分比门槛")
