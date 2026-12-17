"""14.8–14.10 共用的微型 BERT。双向编码后分别做遮词预测和下一句判断。"""
import torch
from torch import nn

PAD, CLS, SEP, MASK, UNK = range(5)
SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]
WIDTH = 48


class TinyBert(nn.Module):
    def __init__(self, size, hidden=64):
        super().__init__()
        self.word = nn.Embedding(size, hidden, padding_idx=PAD)
        self.segment = nn.Embedding(2, hidden)
        self.position = nn.Embedding(WIDTH, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden, 4, dim_feedforward=128, dropout=.1,
                                       activation="gelu", batch_first=True)
            for _ in range(2)])
        self.mlm = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.LayerNorm(hidden), nn.Linear(hidden, size))
        self.nsp = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def encode(self, ids, segments, hidden_keys=None):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.word(ids) + self.segment(segments) + self.position(positions)
        x = self.norm(x)
        ignore = ids.eq(PAD)
        if hidden_keys is not None:
            ignore = ignore | hidden_keys
        for block in self.blocks:
            x = block(x, src_key_padding_mask=ignore)
        return x

    def forward(self, ids, segments, selected):
        encoded = self.encode(ids, segments)
        # 布尔选择只保留待预测位置，省去对整段文字的词表投影。
        return self.mlm(encoded[selected]), self.nsp(encoded[:, 0])
