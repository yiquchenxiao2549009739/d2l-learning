"""13.5 和 13.7 共享的几何。坐标都相对于图像宽、高。"""
import torch
from torchvision.ops import box_convert


def anchors(n, side):
    line = (torch.arange(n) + 0.5) / n
    yy, xx = torch.meshgrid(line, line, indexing="ij")
    center = torch.stack((xx, yy), dim=-1).reshape(-1,2)
    return torch.cat((center-side/2, center+side/2), dim=1)


def encode(prior, target):
    a = box_convert(prior, "xyxy", "cxcywh")
    b = box_convert(target, "xyxy", "cxcywh")
    shift = (b[..., :2]-a[:, :2])/a[:, 2:]
    scale = (b[..., 2:]/a[:, 2:]).log()
    return torch.cat((shift, scale), dim=-1)


def decode(prior, offset):
    a = box_convert(prior, "xyxy", "cxcywh")
    center = a[:, :2] + offset[..., :2] * a[:, 2:]
    size = a[:, 2:] * offset[..., 2:].exp()
    return box_convert(torch.cat((center, size), dim=-1), "cxcywh", "xyxy")
