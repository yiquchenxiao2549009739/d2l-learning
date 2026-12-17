"""14.3 把 PTB 中一句保留下来的话变成带标签和掩码的小批量。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE, INK
from ptb import corpus, make_batch
from matplotlib.colors import ListedColormap
import torch


def experiment(window, device):
    words, noise, train, _, total = corpus()
    line = next(row for row in train if len(row)==5 and len(set(row))==5
                and all(words[w].isalpha() and len(words[w])<=7 for w in row))
    centers, names, labels, valid = make_batch([line], window, noise, 1403)
    samples = [words[i] for i in line]
    positives = labels.sum(1).int()
    assert torch.equal(positives * 5, valid.sum(1))
    fig, (a,) = panels("把一句话拆成五行   /   每行换一个中心词", columns=1)
    fig.subplots_adjust(left=.175, right=.95, top=.72, bottom=.29)
    matrix = valid.int() + labels.int()
    a.imshow(matrix, cmap=ListedColormap(["#e6ecef", BLUE, GREEN]), vmin=0, vmax=2, aspect="auto")
    a.set(yticks=range(5), yticklabels=samples, xticks=[], ylabel="中心词")
    a.set_title("沿用下采样后的顺序     "+"   ".join(samples), pad=16, fontsize=13)
    for r in range(5):
        for j in range(names.size(1)):
            a.text(j, r, ["·","0","1"][int(matrix[r,j])], color="white" if valid[r,j] else INK,
                   ha="center", va="center")
    a.set_xlabel("绿色 1 为邻居     蓝色 0 为噪声     灰点为填充", labelpad=10)
    count = int(labels.sum())
    foot(fig, f"窗口半径 {window}    ·    {count} 对邻居，{4*count} 对噪声，{int((~valid).sum())} 格填充")
    data = dict(vocab=len(words)-1, eligible=total, centers=sum(map(len,train)),
                words=samples, positive_counts=positives.tolist(), valid_counts=valid.sum(1).tolist(),
                pairs=count, pad=int((~valid).sum()), shape=list(names.shape),
                positive_words=[[words[j] for j in row[mask.bool()]] for row, mask in zip(names,labels)])
    return fig, data, f"中心词依次为 {samples}。候选表 {list(names.shape)}，每行真实邻居数 {positives.tolist()}。"


if __name__ == "__main__":
    run(3, "句首的中心词为什么有更多填充？", "window", [2, 1], experiment, "固定的单侧窗口半径")
