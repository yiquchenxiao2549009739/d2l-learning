"""共享注意力原语，布尔遮蔽中 True 表示可读的位置。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def valid_mask(lengths, width):
    return torch.arange(width, device=lengths.device) < lengths[..., None]


def masked_softmax(scores, allowed=None):
    """在最后一轴归一化。全遮蔽行返回全零，避免 NaN。"""
    if allowed is None:
        return scores.softmax(dim=-1)
    masked = scores.masked_fill(~allowed, -torch.inf)
    empty = ~allowed.any(dim=-1, keepdim=True)
    repaired = torch.where(empty, torch.zeros_like(masked), masked)
    return repaired.softmax(dim=-1).masked_fill(~allowed, 0.)


class AdditiveAttention(nn.Module):
    def __init__(self, query_width, key_width, width, dropout=0.):
        super().__init__()
        self.query = nn.Linear(query_width,width,bias=False)
        self.key = nn.Linear(key_width,width,bias=False)
        self.score = nn.Linear(width,1,bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, allowed=None):
        interaction = self.query(query).unsqueeze(-2) + self.key(key).unsqueeze(-3)
        scores = self.score(interaction.tanh()).squeeze(-1)
        weights = masked_softmax(scores,allowed)
        return self.dropout(weights) @ value, weights


def scaled_dot(query, key, value, allowed=None, *, dropout=0., training=False):
    scores = (query @ key.transpose(-2,-1)) / math.sqrt(query.shape[-1])
    weights = masked_softmax(scores,allowed)
    return F.dropout(weights,dropout,training) @ value, weights


class MultiHead(nn.Module):
    def __init__(self, width, heads, dropout=0.):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError('模型宽度须能被正整数头数整除')
        self.heads = heads
        self.width = width
        self.dropout = dropout
        self.q = nn.Linear(width,width)
        self.k = nn.Linear(width,width)
        self.v = nn.Linear(width,width)
        self.out = nn.Linear(width,width)

    def split(self, x):
        return x.reshape(x.shape[0],x.shape[1],self.heads,self.width//self.heads).transpose(1,2)

    def merge(self, x):
        return x.transpose(1,2).reshape(x.shape[0],x.shape[2],self.width)

    def key_values(self, key, value):
        return self.split(self.k(key)), self.split(self.v(value))

    def forward(self, query, key, value, allowed=None, *, keep_heads=None):
        return self.attend(query,*self.key_values(key,value),allowed,keep_heads=keep_heads)

    def attend(self, query, keys, values, allowed=None, *, keep_heads=None):
        if allowed is not None:
            allowed = allowed.unsqueeze(1)
        out, weights = scaled_dot(self.split(self.q(query)),keys,values,allowed,
                                  dropout=self.dropout,training=self.training)
        if keep_heads is not None:
            out = out * keep_heads[None,:,None,None]
        return self.out(self.merge(out)), weights


def sinusoidal(positions, width, dtype=torch.float32):
    if width < 1:
        raise ValueError('位置编码宽度必须为正')
    features = torch.arange(0,width,2,device=positions.device,dtype=dtype)
    angle = positions.to(dtype).unsqueeze(-1) * torch.pow(10000., -features/width)
    return torch.stack((angle.sin(),angle.cos()),dim=-1).flatten(-2)[..., :width]


def causal_mask(queries, keys):
    return keys[None,:] <= queries[:,None]
