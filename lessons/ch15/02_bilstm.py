"""15.2 固定词向量，比较单向和双向 LSTM。忽略每条影评末尾的填充。"""
from lab import run, panels, foot, BLUE, GREEN, ORANGE
from textdata import task_data, REVIEWS, encode
from training import fit
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ReviewRNN(nn.Module):
    def __init__(self, vectors, both):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(vectors, freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(50, 48, bidirectional=bool(both), batch_first=True)
        self.output = nn.Linear(96 if both else 48, 2)

    def forward(self, ids):
        lengths = ids.ne(0).sum(1).cpu()
        packed = pack_padded_sequence(self.embed(ids), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        summary = h.transpose(0, 1).flatten(1)
        return self.output(summary)


def experiment(bidirectional, device):
    train, valid, vocab, vectors, matched = task_data("imdb",128,device)
    model = ReviewRNN(vectors,bidirectional).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    history = fit(model, train, valid, 2, 6, opt, 1502)
    with torch.no_grad():
        sample = encode(REVIEWS,vocab,24).to(device)
        scores = model(sample)
        torch.testing.assert_close(scores,model(sample[:,:16]),atol=1e-5,rtol=1e-5)
        prob = scores.softmax(1)[:,1].tolist()
    assert model.embed.weight.grad is None
    mode = "双向" if bidirectional else "单向"
    fig,(a,b) = panels(f"{mode} LSTM   /   从整段状态得到一个判断",gap=.38)
    fig.subplots_adjust(left=.11,right=.94,bottom=.24,top=.74)
    rates = [r["correct"]/r["count"] for r in history]
    a.plot(range(7),[r*100 for r in rates],"o-",color=GREEN,lw=2)
    a.axhline(50,ls="--",color="#8296a1")
    a.set(xticks=range(7),ylim=(35,100),xlabel="训练轮数",ylabel="准确率（%）")
    a.set_title("同一批 800 条验证影评",fontsize=12,pad=10)
    bars = b.bar(["great","terrible","slow …\nbut …"],[v*100 for v in prob],color=[BLUE,ORANGE,GREEN],width=.63)
    b.set(ylim=(0,115),xticks=range(3),ylabel="好评概率（%）")
    b.set_title("三条手写短评",fontsize=12,pad=10)
    b.bar_label(bars,labels=[f"{v:.1%}" for v in prob],padding=3,fontsize=11)
    dim = model.output.in_features
    foot(fig,f"每条摘要 {dim} 维    ·    验证准确率 {rates[-1]:.1%}    ·    短评只用来观察模型反应")
    data = dict(history=history, reviews=REVIEWS, prob=prob, vocab=len(vocab), matched=matched,
                dim=dim, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return fig,data,f"{mode}汇总 {dim} 维，末轮验证 {history[-1]['correct']}/800。"


if __name__ == "__main__":
    run(2, "从两个方向读，最后怎样变成一个好评概率？",
        "bidirectional",[1,0],experiment,"是否同时从两个方向读取")
