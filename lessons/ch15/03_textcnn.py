"""15.3 并排看几个词，再把每个卷积通道最强的响应交给分类头。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from textdata import task_data, REVIEWS, encode
from training import fit
import torch
from torch import nn


class TextCNN(nn.Module):
    def __init__(self, vectors, widths):
        super().__init__()
        self.fixed = nn.Embedding.from_pretrained(vectors.clone(),freeze=True,padding_idx=0)
        self.tuned = nn.Embedding.from_pretrained(vectors.clone(),freeze=False,padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(100,96//len(widths),w) for w in widths])
        self.output = nn.Sequential(nn.Dropout(.35),nn.Linear(96,2))

    def responses(self, ids):
        x = torch.cat([self.fixed(ids), self.tuned(ids)], dim=-1).transpose(1,2)
        sizes = ids.ne(0).sum(1,keepdim=True)
        results = []
        for conv in self.convs:
            y = conv(x).relu()
            end = torch.arange(y.size(2), device=x.device) + conv.kernel_size[0]
            valid = end <= sizes
            results.append(y.masked_fill(~valid[:,None,:], 0.))
        return results

    def forward(self, ids):
        peaks = [r.amax(dim=2) for r in self.responses(ids)]
        return self.output(torch.cat(peaks, dim=1))


def experiment(wide, device):
    train, valid, vocab, vectors, matched = task_data("imdb",128,device)
    widths = [3,4,5] if wide else [1]
    model = TextCNN(vectors,widths).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.002)
    history = fit(model, train, valid, 2, 6, opt, 1502)
    sample = encode(REVIEWS,vocab,24).to(device)
    with torch.no_grad():
        scores = model(sample)
        torch.testing.assert_close(scores,model(sample[:,:16]),atol=1e-5,rtol=1e-5)
        prob = scores.softmax(1)[:,1].tolist()
        tokens = REVIEWS[-1].split()
        # 在第一个宽度的所有通道中，展示峰值最高的一个通道。
        k = widths[0]
        raw = model.responses(sample[-1:])[0][0,:,:len(tokens)-k+1]
        channel = int(raw.amax(1).argmax())
        values = raw[channel].tolist()
        top = int(raw[channel].argmax())
        phrases = [" ".join(tokens[i:i+k]) for i in range(len(values))]
    assert model.fixed.weight.grad is None and model.tuned.weight.grad is not None
    fig, (a,) = panels(f"textCNN   /   宽度 {k} 的窗口逐词滑动", columns=1)
    fig.subplots_adjust(left=.10,right=.94,top=.73,bottom=.26)
    bars = a.bar(range(1,len(values)+1),values,color=[ORANGE if i==top else BLUE for i in range(len(values))])
    a.set(xticks=range(1,len(values)+1), xlabel="窗口起点（从 1 开始）",ylabel="通道响应")
    a.set_ylim(0,max(values)*1.22+.05)
    a.set_title(REVIEWS[-1],fontsize=14,pad=12)
    a.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    rate = history[-1]["correct"]/len(valid[-1])
    foot(fig,f"通道 {channel} 的峰值窗口    {phrases[top]}    ·    模型末轮验证准确率 {rate:.1%}")
    data = dict(widths=widths, channel=channel, windows=phrases, response=values, top=top,
                reviews=REVIEWS,prob=prob,history=history,vocab=len(vocab),matched=matched,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return fig,data,f"宽度 {widths}，第一个卷积分支的峰值窗口为 {phrases[top]}，验证 {history[-1]['correct']}/800。"


if __name__ == "__main__":
    run(3, "哪一段文字在一个卷积通道里留下了最大值？",
        "wide",[1,0],experiment,"使用宽度 3、4、5，或只看单词")
