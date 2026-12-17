"""13.8 先看候选区域如何变成固定大小，再看 Mask R-CNN 在猫狗图上的预测。"""
from lab import run, panels, picture, foot, box, GOLD, AQUA
from data import weights, sample
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.ops import roi_pool
from torchvision.transforms.functional import to_tensor


def experiment(mask, device):
    grid = torch.arange(16.).reshape(1, 1, 4, 4)
    rois = torch.tensor([[0., 0, 0, 20, 20], [0., 0, 10, 30, 30]])
    pooled = roi_pool(grid, rois, output_size=(2, 2), spatial_scale=0.1)
    assert pooled[:,0].tolist() == [[[5,6],[9,10]], [[9,11],[13,15]]]
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=480, max_size=800)
    model.load_state_dict(weights("maskrcnn"))
    image = sample("catdog.jpg")
    model.to(device).eval()
    with torch.no_grad():
        result = model([to_tensor(image).to(device)])[0]
    fig,(a,b) = panels("同一个候选区域   /   先定位，再描出轮廓", gap=.055)
    picture(a, image, "模型预测的类别与框")
    overlay = np.array(image).astype(float)
    items = []
    for cls, label, color, rgb in [(18,"狗",AQUA,[32,255,220]), (17,"猫",GOLD,[255,190,30])]:
        idx = torch.where((result["labels"] == cls) & (result["scores"] > .5))[0][0]
        coords = result["boxes"][idx].tolist()
        score = result["scores"][idx].item()
        region = (result["masks"][idx, 0] >= mask / 100).cpu().numpy()
        overlay[region] = .48 * overlay[region] + .52 * np.array(rgb)
        box(a, coords, color, f"{label} {score:.1%}")
        items.append(dict(label=label, score=score, box=coords, pixels=int(region.sum())))
    picture(b, overlay.astype("uint8"), f"掩码概率门槛 {mask/100:.2f}")
    counts = [k["pixels"] for k in items]
    foot(fig, f"狗覆盖 {counts[0]:,} 个像素    ·    猫覆盖 {counts[1]:,} 个像素")
    return fig, dict(pooled=pooled[:,0].tolist(), detections=items), f"两个区域均汇聚成 2×2，狗与猫的前景像素数为 {counts}。"


if __name__ == "__main__":
    run(8, "框里哪些像素属于这个实例？", "mask", [50,90], experiment, "像素概率门槛，单位为百分比")
