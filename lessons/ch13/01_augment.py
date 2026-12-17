"""13.1 固定一个裁剪位置，分开看翻转、裁剪和颜色变化。"""
from lab import run, panels, picture, foot
from data import sample
import torchvision.transforms.functional as TF
import torch


def experiment(crop, device):
    original = sample("cat1.jpg")
    mirrored = TF.hflip(original)
    w, h = original.size
    size = [h * crop // 100, w * crop // 100]
    patch = TF.center_crop(original, size)
    restored = TF.resize(patch, [h,w], antialias=True)
    colored = TF.adjust_saturation(restored, 0.25)
    assert torch.equal(TF.to_tensor(TF.hflip(mirrored)), TF.to_tensor(original))
    fig, axes = panels("同一张图   /   外观改变后，标签还能用吗？", 2, 2, top=.82, bottom=.105, gap=.02)
    for i, (photo,title) in enumerate(zip([original, mirrored, restored, colored],
              ["输入", "水平翻转", f"中心裁剪后放大   边长 {crop}%", "再把饱和度降到 25%"])):
        picture(axes[i], photo, title)
    fraction = size[0]*size[1]/(w*h)
    foot(fig, f"保留面积 {fraction:.2%}     ·     输出仍是 {w} × {h}，放大不能找回被裁掉的部分")
    return fig, dict(size=[w,h], crop_hw=size, area=fraction), f"裁剪后暂为 {size}（高、宽），保留面积 {fraction:.2%}。"


if __name__ == "__main__":
    run(1, "尺寸恢复了，丢掉的信息也恢复了吗？", "crop", [70,45,100], experiment, "宽和高分别保留的百分比")
