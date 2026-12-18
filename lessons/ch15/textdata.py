"""两组文本任务用固定样本。词表仅由训练文本建立，演示句子不参与训练。"""
from collections import Counter
from zipfile import ZipFile
import json
import numpy as np
import torch
from lab import ROOT, resource

REVIEWS = ["this movie was great", "this movie was terrible", "the story was slow but the ending was wonderful"]
PREMISE = "a child in a red coat is running"
CLAIMS = ["a child is running", "the child is standing still", "the child is running to school"]
PAIRS = [(PREMISE, h) for h in CLAIMS]
LABELS = ["蕴含", "矛盾", "中立"]


def samples(name):
    data = json.loads(resource(name+".json").read_text("utf8"))
    return data["train"], data["valid"]


def vocabulary(train, minimum=2):
    counter = Counter(w for row in train for text in row[:-1] for w in text.split())
    words = ["<pad>", "<unk>"] + [w for w,c in counter.most_common() if c >= minimum]
    return {w:i for i,w in enumerate(words)}


def encode(texts, vocab, width):
    x = torch.zeros(len(texts), width, dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in text.split()[:width]]
        x[i, :len(ids)] = torch.tensor(ids)
    return x


def glove(vocab):
    # 复用上一章 50 维预训练表，只读当前任务词表中的行。
    matrix = np.zeros((len(vocab),50), dtype="float32")
    found = np.zeros(len(vocab), dtype=bool)
    path = resource("glove.6B.50d.zip", ROOT/"data/ch14")
    with ZipFile(path) as z, z.open("glove.6B.50d/vec.txt") as f:
        for line in f:
            key, values = line.split(b" ",1)
            i = vocab.get(key.decode("utf8"))
            if i is not None and i > 1:
                matrix[i] = np.fromstring(values, sep=" ", dtype=np.float32)
                found[i] = True
    assert found.sum() > 100
    matrix[~found] = matrix[found].mean(0)
    matrix[0] = 0
    return torch.from_numpy(matrix), int(found.sum())


def task_data(name, width, device):
    train, valid = samples(name)
    vocab = vocabulary(train)
    vectors, matched = glove(vocab)
    def batch(rows):
        *columns, y = zip(*rows)
        data = [encode(col,vocab,width).to(device) for col in columns]
        return (*data,torch.tensor(y, device=device))
    return batch(train),batch(valid),vocab,vectors,matched
