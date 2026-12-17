"""14.9 查看一个实际的 WikiText-2 相邻句对，区分选中、替换和填充。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE, INK
from bert import PAD, MASK
from wiki import paragraphs, adjacent, vocabulary, pack
import random
from matplotlib.patches import Rectangle


def experiment(percent, device):
    train = paragraphs("train")
    words, ids = vocabulary(train)
    _, a, b = next(row for row in adjacent(train)
                   if row[1]==["i","did","not","know","then"] and row[2]==["i","do","not","know","now"])
    tokens, segments, labels = pack(a, b, ids, random.Random(1409), percent)
    n = tokens.index(PAD)
    chosen = [i for i,x in enumerate(labels) if x!=-100]
    original = [words[labels[i]] if i in chosen else words[tokens[i]] for i in range(n)]
    after = [words[i] for i in tokens[:n]]
    fig, (ax,) = panels("BERT 训练样本   /   哪几个位置真的要交答案？", columns=1)
    ax.set(xlim=(-1.55,n), ylim=(-.35,4.35))
    ax.axis("off")
    rows = [original, [str(x) for x in segments[:n]], after,
            [original[i] if i in chosen else "·" for i in range(n)]]
    for r, values in enumerate(rows):
        y = 3-r
        ax.text(-.22, y+.35, ["原句","句段","输入","目标"][r], ha="right", va="center", weight="bold")
        for i, word in enumerate(values):
            active = i in chosen and r>=2
            color = ORANGE if active else (GREEN if segments[i] else BLUE) if r==1 else "#e3eef0"
            ax.add_patch(Rectangle((i+.025,y),.95,.70,fc=color,ec="none"))
            ax.text(i+.5,y+.35,word,ha="center",va="center",fontsize=8 if len(word)>4 else 11,
                    color="white" if active or r==1 else INK)
            if r==0:
                ax.text(i+.5,y+.96,str(i),ha="center",fontsize=10)
    foot(fig,f"选中 {len(chosen)} / 10 个普通词    ·    句对相邻，标签 1    ·    右侧 {len(tokens)-n} 个填充位未画出")
    data = dict(original=original, inputs=after, segments=segments[:n], positions=chosen,
                answers=[original[i] for i in chosen], masks=tokens.count(MASK), padding=len(tokens)-n, nsp=1)
    return fig,data,f"选中下标 {chosen}，目标词 {data['answers']}，实际 [MASK] 数为 {data['masks']}。"


if __name__ == "__main__":
    run(9, "选中预测的位置一定都显示 [MASK] 吗？", "percent", [15,30], experiment, "候选词中选作预测目标的比例")
