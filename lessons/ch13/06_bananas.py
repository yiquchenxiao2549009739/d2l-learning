"""13.6 从 CSV 找图片，归一化坐标，再画回来核对。"""
from lab import run, panels, picture, foot, box, AQUA
from data import archive, bananas
from torchvision.transforms.functional import resize, to_tensor
import torch


def experiment(index, device):
    with archive("banana-detection.zip") as z:
        photos, coords = bananas(z, "val", index, 4)
    images = torch.stack([to_tensor(img) for img in photos])
    scale = torch.tensor([256,256,256,256])
    relative = coords / scale
    assert relative.min() >= 0 and relative.max() <= 1
    torch.testing.assert_close(relative * scale, coords)
    smaller = resize(photos[0], [128,128], antialias=True)
    moved = relative[0] * 128
    fig, (a,b) = panels("从一行标注找到香蕉   /   缩放之后再画一次", gap=.06)
    picture(a, photos[0], f"验证图 {index}.png   256 × 256")
    picture(b, smaller, "缩放至 128 × 128")
    box(a, coords[0])
    box(b, moved, AQUA)
    foot(fig, f"左上角   ({coords[0,0]:g}, {coords[0,1]:g})   →   ({moved[0]:g}, {moved[1]:g})    ·    两张图按相同版面宽度展示")
    return fig, dict(batch=list(images.shape), original=coords[0].tolist(), scaled=moved.tolist(),
                     relative=relative[0].tolist()), f"图像批次 {list(images.shape)}，第一个框在缩放后为 {moved.tolist()}。"


if __name__ == "__main__":
    run(6, "只把图片缩小一半，框会跑到哪里？", "index", [0,1,2], experiment, "从哪一张验证图开始读取")
