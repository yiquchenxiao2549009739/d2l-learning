"""15.6 同一份 BERT 表示可以接不同输出头。用一个问答样本练习找起止位置。"""
from lab import run, panels, foot, GREEN, BLUE, ORANGE
from textdata import PREMISE, CLAIMS, REVIEWS
from bert_input import load_bert, encode_pairs, pack
import torch
from torch import nn
from torch.nn import functional as F


def experiment(steps, device):
    bert, vocab = load_bert()
    encoder = bert.encoder.to(device).eval().requires_grad_(False)
    question = "what is the child wearing"
    inputs = [(REVIEWS[0],None), (PREMISE,CLAIMS[0]), (question,PREMISE)]
    tokens, segments, lengths = encode_pairs(inputs,vocab,device,24)
    with torch.no_grad():
        z = encoder(tokens,segments,lengths)
        # 前三个头只检查输出形状，不把随机分数当作预测。
        one = nn.Linear(256,2).to(device)(z[0:1,0])
        pair = nn.Linear(256,3).to(device)(z[1:2,0])
        tags = nn.Linear(256,4).to(device)(z[0:1,1:len(REVIEWS[0].split())+1])
    words,_ = pack(question,PREMISE,24)
    first = len(question.split()) + 2
    passage = words[first:-1]
    hidden = z[2,first:len(words)-1]
    assert passage == PREMISE.split()
    target = torch.tensor([passage.index("red"),passage.index("coat")],device=device)
    head = nn.Linear(256,2).to(device)
    opt = torch.optim.Adam(head.parameters(),lr=.015)
    losses = []
    for step in range(steps+1):
        scores = head(hidden).T
        loss = F.cross_entropy(scores,target)
        losses.append(float(loss.detach()))
        if step < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    assert all(p.grad is None for p in encoder.parameters())
    prob = scores.detach().softmax(1).cpu()
    # 比较所有合法区间，结束位置不能在开始位置之前。
    joint = torch.triu(prob[0,:,None]*prob[1,None,:])
    lo,hi = divmod(int(joint.argmax()),len(passage))
    answer = " ".join(passage[lo:hi+1])
    fig,(a,) = panels(f"抽取式问答   /   只训练起止位置分类头 {steps} 步",columns=1)
    fig.subplots_adjust(left=.11,right=.94,top=.73,bottom=.24)
    x = torch.arange(len(passage)).numpy()
    a.axvspan(3.55,5.45,color="#ddedeb",alpha=.75,zorder=0)
    a.bar(x-.17,prob[0].numpy(),width=.34,color=GREEN,label="开始")
    a.bar(x+.17,prob[1].numpy(),width=.34,color=BLUE,label="结束")
    a.set(xticks=x,xticklabels=passage,ylim=(0,1.13),ylabel="位置概率",xlabel="只在原文中选位置")
    a.set_title(question+" ?",fontsize=14,pad=10)
    a.legend(loc="upper left",ncol=2)
    foot(fig,f"浅色区为目标 red coat    ·    预测 {answer}    ·    只用一个样本演示")
    data = dict(question=question,passage=passage,prob=prob.tolist(),target=target.tolist(),
                offsets=[lo,hi],answer=answer,loss=losses,first=first,shapes=[list(t.shape) for t in (one,pair,tags,scores)])
    return fig,data,f"输出形状 {data['shapes']}，选中原文下标 {lo} 到 {hi}，片段为 {answer}。"


if __name__=="__main__":
    run(6,"问答时应该读句首，还是读每个词的位置？","steps",[30,0,1,5],experiment,"只更新问答头的次数")
