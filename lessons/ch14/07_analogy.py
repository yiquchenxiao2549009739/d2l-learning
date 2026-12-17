"""14.7 在预训练的 50 维 GloVe 词表里分别寻找近邻和类比答案。"""
from lab import run, panels, foot, GREEN, BLUE, resource
from zipfile import ZipFile
import numpy as np
import torch
from torch.nn import functional as F


def load_vectors():
    words, values = [], []
    with ZipFile(resource("glove.6B.50d.zip")) as z, z.open("glove.6B.50d/vec.txt") as f:
        for line in f:
            word, raw = line.decode("utf8").rstrip().split(" ", 1)
            row = np.fromstring(raw, sep=" ", dtype=np.float32)
            if len(row) == 50:
                words.append(word)
                values.append(row)
    return words, torch.from_numpy(np.stack(values))


def experiment(japan, device):
    words, vectors = load_vectors()
    normalized = F.normalize(vectors, dim=1)
    nation = "japan" if japan else "italy"
    a, b, c = [words.index(w) for w in ["france","paris",nation]]
    def search(query, exclude):
        scores = normalized @ F.normalize(query, dim=0)
        scores[exclude] = -torch.inf
        sims, ids = scores.topk(4)
        assert all(i not in exclude for i in ids.tolist())
        return [words[i] for i in ids], sims.tolist()
    near = search(vectors[c], [c])
    direction = vectors[b] - vectors[a]
    query = vectors[c] + direction
    result = search(query, [a, b, c])
    fig, axes = panels("找相似词与做类比   /   换一个查询向量", gap=.64)
    fig.subplots_adjust(left=.164, right=.95, top=.755, bottom=.235)
    for ax, (names, sims), label, color in zip(axes, [near, result],
            [nation, nation+" + (paris - france)"], [BLUE, GREEN]):
        bars = ax.barh(names,sims,color=color,height=.58)
        ax.invert_yaxis()
        ax.set_title(label, fontsize=13)
        ax.set(xlim=(0,1.15),xticks=[0,.5,1], xlabel="余弦相似度")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=11)
    foot(fig, f"GloVe    ·    {len(words):,} 个候选词，50 维    ·    两次检索分别排除各自的输入词")
    return fig, dict(shape=list(vectors.shape), country=nation, near=near[0], near_scores=near[1],
                     analogy=result[0], analogy_scores=result[1]), (
        f"{nation} 的最近邻为 {near[0][0]}。加上关系向量后首位为 {result[0][0]}。")


if __name__ == "__main__":
    run(7, "与国家相近的词，和它的首都是同一个词吗？", "japan", [0, 1], experiment, "将 italy 换成 japan")
