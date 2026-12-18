"""15.4 从一段文本变成两个有顺序的输入，区分蕴含、矛盾和中立。"""
from lab import run, panels, foot, GREEN, ORANGE, BLUE, INK
from textdata import samples, vocabulary, encode, PREMISE, CLAIMS, LABELS
from collections import Counter


def experiment(reverse, device):
    train, valid = samples("snli")
    vocab = vocabulary(train)
    p,h,y = zip(*train)
    a,b = encode(p,vocab,32),encode(h,vocab,32)
    counts = [Counter(y)[k] for k in range(3)]
    dev = [Counter(x[2] for x in valid)[k] for k in range(3)]
    assert counts == [3200]*3 and dev == [300]*3
    assert a.size() == b.size() == (9600,32)
    # 手工标注的对照题。假定同一个孩子、同一时间，正反方向重新判断。
    explanations = [
        ["删去衣服细节，动作仍然成立。","同一时刻，正在跑与静止站立冲突。","前提没有给出去向，去学校有可能。"],
        ["仅知道在跑，无法推出外套颜色。","静止站立与正在跑不能同时成立。","知道去学校，也推不出穿了红外套。"]]
    examples = []
    for i, h in enumerate(CLAIMS):
        premise, claim = (h, PREMISE) if reverse else (PREMISE, h)
        gold = ([2,1,2] if reverse else [0,1,2])[i]
        examples.append(dict(p=premise,h=claim,label=gold,why=explanations[reverse][i]))
    direction = "交换两句" if reverse else "从原前提出发"
    fig,(ax,) = panels(f"前提能推出假设吗？   /   {direction}", columns=1, top=.835)
    ax.axis("off")
    for i,item in enumerate(examples):
        y = .92 - i*.33
        color = [GREEN,ORANGE,BLUE][item["label"]]
        ax.text(.02,y,"前提",color=INK,fontsize=11,va="center")
        ax.text(.02,y-.106,"假设",color=color,fontsize=11,va="center",weight="bold")
        ax.text(.13,y,item["p"],fontsize=12,va="center")
        ax.text(.13,y-.106,item["h"],fontsize=12,va="center",color=color)
        ax.text(.88,y-.05,LABELS[item["label"]],color="white",ha="center",va="center",
                bbox=dict(boxstyle="round,pad=.38",fc=color,ec="none"))
        if i<2:
            ax.axhline(y-.22,color="#cedeeb",lw=1)
    ax.set(xlim=(0,1),ylim=(0,1))
    foot(fig,"上图为人工判断    ·    SNLI 训练子集每类 3200 对，验证每类 300 对")
    data = dict(train_counts=counts,valid_counts=dev,vocab=len(vocab),shape=list(a.shape),
                truncated=[sum(len(t.split())>32 for t in col) for col in (p,h)],
                examples=examples,labels=LABELS)
    return fig,data,f"前提和假设各有 {list(a.shape)} 个位置。三题依次为 {[LABELS[x['label']] for x in examples]}。"


if __name__ == "__main__":
    run(4, "交换前提和假设，标签一定不变吗？",
        "reverse",[0,1],experiment,"是否交换手写句对的方向")
