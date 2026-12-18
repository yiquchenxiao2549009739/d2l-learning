"""15.7 对照只训练新分类头与微调预训练层，两次使用相同的句对和批次顺序。"""
from lab import run, panels, foot, BLUE, GREEN, ORANGE
from bert_input import load_bert, encode_pairs, pack
from textdata import PAIRS, LABELS, samples
from training import fit
import torch
from torch import nn


class Inference(nn.Module):
    def __init__(self, bert, tune):
        super().__init__()
        self.encoder = bert.encoder.requires_grad_(bool(tune))
        self.hidden = bert.hidden.requires_grad_(bool(tune))
        # 教材 d2l 的 forward 使用 pos_embedding.data。两组都固定位置表。
        self.encoder.pos_embedding.requires_grad_(False)
        self.output = nn.Linear(256,3)

    def forward(self, tokens, segments, lengths):
        z = self.encoder(tokens,segments,lengths)
        summary = self.hidden(z[:,0])
        return self.output(summary)


def experiment(tune, device):
    bert, vocab = load_bert()
    train, valid = samples("snli")
    def prepare(rows):
        inputs = encode_pairs([(p,h) for p,h,_ in rows],vocab,device)
        return (*inputs,torch.tensor([y for _,_,y in rows],device=device))
    model = Inference(bert,tune).to(device)
    del bert
    before = model.encoder.token_embedding.weight.detach().clone()
    groups = [{"params":model.output.parameters(), "lr":.001}]
    if tune:
        groups.append({"params":[p for layer in (model.encoder,model.hidden)
                                  for p in layer.parameters() if p.requires_grad], "lr":.0001})
    opt = torch.optim.Adam(groups)
    hist = fit(model,prepare(train),prepare(valid),3,3,opt,1507,batch_size=64)
    shift = float((model.encoder.token_embedding.weight.detach()-before).abs().max())
    assert (shift>0)==bool(tune)
    with torch.no_grad():
        logits = model(*encode_pairs(PAIRS,vocab,device))
        short = model(*encode_pairs(PAIRS,vocab,device,24))
        torch.testing.assert_close(logits,short,atol=3e-5,rtol=3e-5)
        prob = logits.softmax(1).cpu()
    title = "微调预训练层和分类头" if tune else "只训练新分类头"
    fig,(a,b) = panels("BERT 句对分类   /   "+title,gap=.56)
    fig.subplots_adjust(left=.11,right=.947,bottom=.245,top=.735)
    rates = [t["correct"]/t["count"] for t in hist]
    a.plot(range(4),[r*100 for r in rates],"o-",color=GREEN,lw=2)
    a.axhline(100/3,color="#8198a4",ls="--")
    a.set(xticks=range(4),ylim=(20,90),xlabel="训练轮数",ylabel="验证准确率（%）")
    a.set_title("每类各 300 对",fontsize=12,pad=12)
    table = hist[-1]["confusion"]
    b.imshow(table,cmap="GnBu",vmin=0,vmax=300,aspect="auto")
    b.set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS,xlabel="模型预测",ylabel="真实标签")
    b.set_title("末轮混淆矩阵",fontsize=12,pad=12)
    for i,row in enumerate(table):
        for j,x in enumerate(row):
            b.text(j,i,str(x),ha="center",va="center",fontsize=13,color="white" if x>178 else "#153649")
    foot(fig,f"末轮答对 {hist[-1]['correct']}/900    ·    词嵌入最大改变量 {shift:.5f}    ·    对角线是正确预测")
    data = dict(history=hist, labels=LABELS,examples=PAIRS,probs=prob.tolist(),change=shift,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                train_cut=sum(len(p.split())+len(h.split())+3>48 for p,h,_ in train),
                valid_cut=sum(len(p.split())+len(h.split())+3>48 for p,h,_ in valid))
    return fig,data,f"{title}，末轮验证 {hist[-1]['correct']}/900，词表权重最大变化 {shift:.6f}。"


if __name__=="__main__":
    run(7,"同一批句对，开放预训练层更新会发生什么？","tune",[1,0],experiment,"是否微调编码器与已有隐藏层")
