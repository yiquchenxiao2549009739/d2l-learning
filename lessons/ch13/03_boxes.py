"""13.3 对同一张图的两个框做格式转换和水平翻转。"""
from lab import run, panels, picture, foot, box, AQUA, GOLD
from data import sample
from torchvision.transforms.functional import hflip
from torchvision.ops import box_convert
import torch

BOXES = torch.tensor([[60.,45.,378.,516.], [400.,112.,655.,493.]])


def mirror(boxes, width):
    out = boxes.clone()
    out[:,0] = width - boxes[:,2]
    out[:,2] = width - boxes[:,0]
    return out


def experiment(flip, device):
    image = sample("catdog.jpg")
    width = image.width
    centers = box_convert(BOXES, "xyxy", "cxcywh")
    restored = box_convert(centers, "cxcywh", "xyxy")
    torch.testing.assert_close(restored, BOXES)
    moved = mirror(BOXES, width) if flip else BOXES
    torch.testing.assert_close(mirror(mirror(BOXES, width), width), BOXES)
    fig,axes = panels("边界框   /   图像和标签要做同一个几何变换",gap=.06)
    for ax, photo, coords, name in zip(axes, [image, hflip(image) if flip else image],
            [BOXES,moved],["输入图像","水平翻转" if flip else "原位对照"]):
        picture(ax,photo,name)
        for target, label, color in zip(coords,["狗","猫"],[AQUA,GOLD]):
            box(ax,target,color,label)
            center = (target[:2]+target[2:])/2
            ax.plot(*center.tolist(), "+", markersize=16, mew=2, color=color)
    foot(fig, f"狗框的水平范围    60 到 378    →    {moved[0,0]:g} 到 {moved[0,2]:g}    ·    框宽仍是 318")
    return fig, dict(size=image.size, centers=centers.tolist(), output=moved.tolist()), f"狗的中心与宽高 {centers[0].tolist()}，变换后的框 {moved[0].tolist()}。"


if __name__ == "__main__":
    run(3, "水平翻转时，为什么左边界要用旧的右边界来算？", "flip", [1,0], experiment, "是否水平翻转")
