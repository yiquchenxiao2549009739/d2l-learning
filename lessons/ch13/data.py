"""本地数据读取与预训练特征。仅使用本机材料，通过校验后再加载权重。"""
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

from lab import DATA
from PIL import Image
import numpy as np
import torch
from torchvision import models, transforms as T

ARCHIVES = {
    "banana-detection.zip": "5de26c8fce5ccdea9f91267273464dc968d20d72",
    "hotdog.zip": "fba480ffa8aa7e0febbb511d181409f899b9baa5",
    "kaggle_cifar10_tiny.zip": "2068874e4b9a9f0fb07ebe0ad2b29754449ccacd",
    "kaggle_dog_tiny.zip": "0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d",
}
IMAGES = {
    "cat1.jpg": "f9c5b905d908b97eeeb64ff34a46fa8b143f88f8",
    "catdog.jpg": "60b7d540db03eef6b9834329bccc4417ef349bf6",
    "rainier.jpg": "b0193ffd8ecea1631ac1092130017b884faafa30",
    "autumn-oak.jpg": "bbe11f01403b9726bbc625589550e574fc45980a",
}
MODELS = {
    "mobilenet_v2-7ebf99e0.pth": "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",
    "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth": "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0",
    "vgg16-397923af.pth": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
}
NORMAL = T.Normalize([.485, .456, .406], [.229, .224, .225])


def verified(path, digest):
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path.name}，请按 reports/ch13/verification.md 准备材料。")
    h = hashlib.new("sha256" if len(digest) == 64 else "sha1")
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"{path.name} 校验失败，请重新核对来源。")
    return path


def sample(name):
    return Image.open(verified(DATA/name, IMAGES[name])).convert("RGB")


def archive(name):
    return ZipFile(verified(DATA/name, ARCHIVES[name]))


def weights(key):
    name = next(n for n in MODELS if n.startswith(key))
    path = DATA / name
    if not path.exists():
        path = Path.home() / ".cache/torch/hub/checkpoints" / name
    return torch.load(verified(path, MODELS[name]), map_location="cpu", weights_only=True)


def backbone(device):
    net = models.mobilenet_v2(weights=None)
    net.load_state_dict(weights("mobilenet"))
    return net.features.eval().requires_grad_(False).to(device)


def load_rgb(z, path):
    with Image.open(BytesIO(z.read(path))) as img:
        return img.convert("RGB")


def rows(z, name):
    return list(csv.reader(StringIO(z.read(name).decode("utf-8-sig"))))[1:]


def bananas(z, split, start, count):
    root = f"banana-detection/bananas_{split}/"
    records = rows(z, root+"label.csv")[start:start+count]
    imgs, coords = [], []
    for name, cls, x1, y1, x2, y2 in records:
        image = load_rgb(z, root+"images/"+name)
        assert cls == "0" and image.size == (256, 256)
        imgs.append(image)
        coords.append([int(x1), int(y1), int(x2), int(y2)])
    assert len(imgs) == count
    return imgs, torch.tensor(coords, dtype=torch.float32)


def pedestrian(i):
    root = DATA / "PennFudanPed"
    files = sorted((root / "PNGImages").glob("*.png"))
    if len(files) != 170:
        raise ValueError("请将 PennFudanPed 的 PNGImages 与 PedMasks 放到 data/ch13/PennFudanPed。")
    path = files[i]
    image = Image.open(path).convert("RGB")
    mask = Image.open(root / "PedMasks" / (path.stem + "_mask.png"))
    assert mask.size == image.size
    return image, mask, path.stem


def contest(dogs=False):
    """从教材小包按文件名关联标签，每类留固定数量，测试图单独保存 ID。"""
    name = "kaggle_dog_tiny" if dogs else "kaggle_cifar10_tiny"
    labels, ext, held = ("labels.csv", ".jpg", 1) if dogs else ("trainLabels.csv", ".png", 20)
    with archive(name+".zip") as z:
        mapping = dict(rows(z, name+"/"+labels))
        classes = sorted(set(mapping.values()))
        train_ids = sorted(mapping)
        test_ids = [Path(n).stem for n in z.namelist()
                    if n.startswith(name+"/test/") and n.endswith(ext)]
        test_ids.sort(key=str if dogs else int)
        assert len(train_ids) == 1000 and len(set(test_ids)) == (10 if dogs else 5)
        assert set(train_ids).isdisjoint(test_ids)
        images = []
        for split, ids in (("train", train_ids), ("test", test_ids)):
            for key in ids:
                img = load_rgb(z, f"{name}/{split}/{key}{ext}")
                if dogs:
                    img = T.CenterCrop(160)(T.Resize(184)(img))
                images.append(T.ToTensor()(img))
    y = torch.tensor([classes.index(mapping[key]) for key in train_ids])
    train, valid = [], []
    rng = torch.Generator().manual_seed(1313)
    for i in range(len(classes)):
        ids = (y == i).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=rng)].tolist()
        assert len(ids) > held
        train.extend(ids[held:])
        valid.extend(ids[:held])
    assert not set(train).intersection(valid) and len(train) + len(valid) == len(y)
    return torch.stack(images), y, train, valid, test_ids, classes


@torch.no_grad()
def maps(images, model, device, batch=32):
    return torch.cat([model(NORMAL(x.to(device))) for x in images.split(batch)])


def as_image(tensor):
    return np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0., 1.)
