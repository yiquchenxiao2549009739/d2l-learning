"""15.5 可分解注意力网络。在相同模型上切换正常对齐和均匀对齐。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from textdata import PAIRS, LABELS, task_data, encode
from training import fit, evaluate
import torch
from torch import nn


def mlp(width):
    return nn.Sequential(nn.Dropout(.15), nn.Linear(width,96), nn.ReLU(),
                         nn.Dropout(.15), nn.Linear(96,96), nn.ReLU())


def align(scores, keys):
    # 在归一化之前排除填充列。每条文本至少有一个有效词。
    logits = scores.masked_fill(~keys[:,None,:], -torch.inf)
    return logits.softmax(-1)


class CompareNet(nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(vectors, freeze=True, padding_idx=0)
        self.attend = mlp(50)
        self.compare = mlp(100)
        self.aggregate = nn.Sequential(mlp(192),nn.Linear(96,3))
        self.uniform = False

    def forward(self, left, right, inspect=False):
        a,b = self.embedding(left),self.embedding(right)
        va,vb = left.ne(0), right.ne(0)
        scores = self.attend(a) @ self.attend(b).transpose(1,2)
        if self.uniform:
            scores = torch.zeros_like(scores)
        ab = align(scores, vb)
        ba = align(scores.transpose(1,2), va)
        matched_a, matched_b = ab @ b, ba @ a
        u = self.compare(torch.cat([a,matched_a],-1))
        v = self.compare(torch.cat([b,matched_b],-1))
        # 只累加有效查询，避免补齐长度改变句子向量。
        summary_a = (u * va.unsqueeze(-1)).sum(1)
        summary_b = (v * vb.unsqueeze(-1)).sum(1)
        output = self.aggregate(torch.cat([summary_a,summary_b],dim=1))
        return (output, ab, ba) if inspect else output


def experiment(uniform, device):
    train, valid, vocab, vectors, matched = task_data("snli",32,device)
    model = CompareNet(vectors).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.0015)
    hist = fit(model,train,valid,3,7,opt,1505,batch_size=128)
    model.uniform = bool(uniform)
    result = evaluate(model,valid,3)
    left,right = [encode(col,vocab,32).to(device) for col in zip(*PAIRS)]
    with torch.no_grad():
        scores,ab,ba = model(left,right,True)
        for weights,key in [(ab,right),(ba,left)]:
            torch.testing.assert_close(weights.sum(2),torch.ones_like(weights[:,:,0]))
            assert not weights.masked_select(key.eq(0)[:,None,:]).any()
        torch.testing.assert_close(scores,model(left[:,:10],right[:,:10]),atol=2e-5,rtol=2e-5)
    # 第三题中新增了“去学校”，查看它与前提各词的对齐。
    idx = 2
    p,h = [s.split() for s in PAIRS[idx]]
    matrix = ba[idx,:len(h),:len(p)].cpu()
    prob = scores.softmax(1).cpu()
    fig,(ax,b) = panels("从对齐到判断   /   假设中的每个词看向哪里？", gap=.43)
    ax.set_position([.118,.29,.48,.44])
    b.set_position([.73,.29,.235,.44])
    ax.imshow(matrix,vmin=0,vmax=1,cmap="GnBu",aspect="auto")
    ax.set(yticks=range(len(h)),yticklabels=h,xticks=range(len(p)),xticklabels=p)
    ax.tick_params(axis="both",labelsize=10)
    ax.tick_params(axis="x",rotation=36)
    ax.set_title("每行相加为 1，颜色越深权重越大",fontsize=11,pad=14)
    bars = b.bar(LABELS,prob[idx].tolist(),color=[GREEN,ORANGE,BLUE])
    b.set(ylim=(0,1.14),yticks=[0,.5,1])
    b.tick_params(labelsize=10)
    b.set_title("第三题的类别概率",fontsize=11,pad=14)
    b.bar_label(bars,labels=[f"{v:.0%}" for v in prob[idx]],fontsize=10,padding=2)
    title = "均匀对齐" if uniform else "学习到的对齐"
    foot(fig,f"{title}    ·    前提沿列、假设沿行    ·    验证答对 {result['correct']}/900")
    data = dict(history=hist,valid=result,examples=PAIRS,probs=prob.tolist(),labels=LABELS,
                left=p,right=h,attention=matrix.tolist(),vocab=len(vocab),matched=matched)
    return fig,data,f"{title}，验证 {result['correct']}/900。第三题预测为{LABELS[int(prob[idx].argmax())]}。"


if __name__ == "__main__":
    run(5,"如果让每个词平均看向整句，判断会变吗？","uniform",[0,1],experiment,"评估时是否改成均匀权重")
