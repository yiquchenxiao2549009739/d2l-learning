"""14.8 让相同位置的 bank 看到或看不到两句中不同的词。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from bert import TinyBert, SPECIAL, CLS, SEP
import torch


@torch.no_grad()
def experiment(context, device):
    sentences = ["the river bank was wet", "the city bank was busy"]
    words = SPECIAL + sorted(set(" ".join(sentences).split()))
    ids = torch.tensor([[CLS]+[words.index(w) for w in s.split()]+[SEP] for s in sentences])
    segments = torch.zeros_like(ids)
    net = TinyBert(len(words)).eval()
    different = ids[0].ne(ids[1])
    hidden_keys = None if context else different.expand_as(ids)
    raw = net.word(ids)[:, 3]
    out = net.encode(ids, segments, hidden_keys)[:, 3]
    delta = (out[0]-out[1]).abs()
    distance = float(delta.norm())
    assert torch.equal(raw[0], raw[1])
    assert (distance > 1e-5) == bool(context)
    fig, (a,b) = panels("同一个 bank   /   改变旁边的词，保持位置相同", rows=2, columns=1)
    a.set_position([.085,.61,.85,.22])
    b.set_position([.11,.24,.825,.255])
    a.axis("off")
    for i, row in enumerate(ids):
        for j, token in enumerate(row):
            color = GREEN if j==3 else (ORANGE if context else "#859aa5") if different[j] else BLUE
            a.text((j+.5)/7,.73-.51*i,words[token],ha="center",va="center",color="white",fontsize=12,
                   bbox=dict(boxstyle="round,pad=.3",fc=color,ec="none"))
    b.bar(range(1,65),delta.tolist(),width=.78,color=GREEN)
    b.set(xlim=(0,65),ylim=(0, max(.46, float(delta.max())*1.08)),xlabel="bank 向量的 64 个分量",
          ylabel="绝对差值")
    b.set_title("两句的不同词可见" if context else "灰色词在两层中都不能提供信息",fontsize=12,pad=8)
    foot(fig,f"随机初始化，未训练    ·    查表距离 0    ·    编码后距离 {distance:.4f}")
    return fig,dict(sentences=sentences, changed=different.nonzero().flatten().tolist(), raw_distance=0.,
                    distance=distance, absolute_delta=delta.tolist()), (
        f"bank 输入向量相同，两层双向编码后欧氏距离为 {distance:.4f}。")


if __name__ == "__main__":
    run(8, "用不同句子里的 bank 做一次对照。", "context", [1,0], experiment, "是否允许读取有差异的位置")
