"""15.1 一条影评如何成为一行编号，长度上限又改变了哪些信息？"""
from lab import run, panels, foot, BLUE, GREEN, ORANGE
from textdata import samples, vocabulary, encode
import torch


def experiment(length, device):
    train, valid = samples("imdb")
    vocab = vocabulary(train)
    texts = [s for s,y in train]
    x = encode(texts, vocab, length)
    sizes = torch.tensor([len(s.split()) for s in texts])
    valid_len = sizes.clamp(max=length)
    assert torch.equal(x.ne(0).sum(1),valid_len)
    assert sum(y for _,y in train)==len(train)//2
    capacities = [32,64,96,128,160,192,224,256]
    stats = []
    for width in capacities:
        used = int(sizes.clamp(max=width).sum())
        stats.append(dict(width=width, kept=used, cut=int((sizes>width).sum()),
                          padding=len(train)*width-used))
    selected = next(r for r in stats if r["width"]==length)
    total = int(sizes.sum())
    fig,(a,b) = panels("影评装进矩阵   /   读到哪里，空出多少位置？", gap=.38)
    fig.subplots_adjust(left=.117,right=.94,top=.75,bottom=.245)
    a.hist(sizes.clamp(max=399).numpy(),bins=list(range(0,401,40)),color=BLUE,rwidth=.9)
    a.axvline(length,color=ORANGE,linewidth=2.5)
    a.set(xticks=[0,100,200,300,400],xlabel="词数（末栏含所有长评）",ylabel="影评条数")
    a.set_title(f"橙线为长度上限 {length}", fontsize=12,pad=12)
    rate = [selected["kept"]/total,selected["padding"]/x.numel()]
    bars = b.bar(["保留原词","填充占位"],[r*100 for r in rate],color=[GREEN,ORANGE],width=.56)
    b.set(ylim=(0,110),ylabel="比例（%）")
    b.set_title("分母分别是原词数、总格数", fontsize=12,pad=12)
    b.bar_label(bars,labels=[f"{v:.1%}" for v in rate],padding=3)
    foot(fig, f"训练集 {len(train)} 条    ·    {selected['cut']} 条需要截断    ·    未知词有独立编号")
    metrics = dict(train=len(train),valid=len(valid),pos=sum(y for _,y in train),
                   vocab=len(vocab),total=total,shape=list(x.shape),unknown=int(x.eq(1).sum()),
                   stats=stats,selected=selected)
    return fig,metrics,f"矩阵 {list(x.shape)}。原词保留 {rate[0]:.2%}，填充占格 {rate[1]:.2%}。"


if __name__ == "__main__":
    run(1, "同一批影评，长度上限减半会失去多少词？", "length",
        [128,64,32,96,160,192,224,256], experiment, "每条影评保留的最大词数")
