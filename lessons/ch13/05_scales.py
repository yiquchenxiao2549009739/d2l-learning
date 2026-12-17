"""13.5 让同一大一小两个目标面对两层网格。"""
from lab import run, panels, foot, box, GREEN, ORANGE, BLUE
from detection import anchors
from torchvision.ops import box_iou
import torch


def experiment(grid, device):
    targets = torch.tensor([[.2225,.2225,.4025,.4025], [.53,.53,.97,.97]])
    fig, axes = panels("两套网格看同一对目标   /   中心密度和框大小一起变")
    result = []
    for ax, n, size in zip(axes, [grid,2], [.20,.44]):
        candidates = anchors(n, size)
        best, ids = box_iou(candidates, targets).max(0)
        centers = (candidates[:,:2]+candidates[:,2:])/2
        ax.scatter(*centers.T.tolist(), color=BLUE, s=16)
        for truth, idx in zip(targets, ids):
            box(ax, truth, GREEN)
            box(ax, candidates[idx], ORANGE, ls="--")
        ax.set(xlim=(-.04,1.04), ylim=(1.04,-.04), aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"{n} × {n}  网格    边长 {size:.2f}")
        ax.set_xlabel(f"最高 IoU    小 {best[0]:.2f}    大 {best[1]:.2f}")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#bcd1d8")
        result.append(dict(count=len(candidates), side=size, best=best.tolist()))
    foot(fig, "蓝点是候选中心    ·    绿色为目标框    ·    橙色虚线为匹配最好的锚框")
    return fig, dict(levels=result), f"共 {grid*grid+4} 个锚框。观察两个目标分别在哪一层匹配得更好。"


if __name__ == "__main__":
    run(5, "为什么小物体需要更密的候选中心？", "grid", [8,4,16], experiment, "细网格每边的格数")
