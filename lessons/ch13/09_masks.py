"""13.9 同一个像素，在实例图和语义图中分别代表什么？"""
from lab import run, panels, picture, foot, plt
from data import pedestrian
import numpy as np
from PIL import Image


def experiment(index, device):
    photo, raw, name = pedestrian(index)
    shape = (240, 224)
    image = photo.resize(shape, Image.Resampling.BILINEAR)
    ids = np.array(raw.resize(shape, Image.Resampling.NEAREST))
    semantic = (ids > 0).astype(np.uint8)
    original = set(np.unique(np.array(raw)).tolist())
    assert set(np.unique(ids)).issubset(original)
    people = np.unique(ids[semantic > 0])
    colors = plt.get_cmap("tab10")(ids % 10)[..., :3]
    overlay = np.array(image)/255.
    fg = semantic.astype(bool)
    overlay[fg] = .25*overlay[fg] + .75*colors[fg]
    fig, axes = panels("每个像素一个标签   /   谁是行人，谁是背景？", columns=3)
    picture(axes[0], image, "输入图像")
    picture(axes[1], overlay, f"实例编号   {len(people)} 人")
    picture(axes[2], np.where(fg[:,:,None], [8,138,127], [226,236,237]), "语义类别   人与背景")
    foot(fig, f"行人占 {semantic.mean():.1%}    ·    只猜背景也能得到 {1-semantic.mean():.1%} 像素准确率")
    return fig, dict(name=name, labels=people.tolist(), foreground_pixels=int(semantic.sum()),
                     size=shape, fraction=float(semantic.mean())), f"{name} 共 {len(people)} 个行人实例，合并后前景占 {semantic.mean():.2%}。"


if __name__ == "__main__":
    run(9, "两个行人要分配同一个类别吗？", "index", [0,1,2], experiment, "按文件名排序的图像序号")
