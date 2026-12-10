"""8.6 综合练习：用框架双层 RNN 衔接字符批、状态、线性读出与训练。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.manual_seed(8605)
    torch.set_num_threads(1)
    char='abcd'
    ids=torch.tensor([[0,1,2,3,0,1,2], [2,3,0,1,2,3,0]])
    x,y=ids[:,:-1],ids[:,1:]
    v,h,layers=len(char),8,2
    rnn=None  # TODO 1：创建时间优先、输入宽为 v 的双层 RNN。
    readout=None  # TODO 2：建立从隐宽 h 到词表 v 的线性层。
    if rnn is None or readout is None:
        print('先完成 TODO 1–2，拼出循环层与词表读出。')
        return
    encoded=None  # TODO 3：转置 ID 并做浮点独热。
    labels=None  # TODO 4：标签也按时间优先展开。
    if encoded is None or labels is None:
        print('完成 TODO 3–4，核对独热与标签顺序。')
        return
    assert encoded.shape==(6,2,4) and labels.tolist()==[1,3,2,0,3,1,0,2,1,3,2,0]
    initial=None  # TODO 5：为两层、两行建立零隐状态。
    if initial is None:
        print('完成 TODO 5，核对隐状态的三个轴。')
        return
    assert initial.shape==(layers,len(x),h)

    def score(inputs,state):
        hidden,final=rnn(inputs,state)
        logits=None  # TODO 6：先展平前两轴，再映射到词表得分。
        return logits,final

    saved,final=score(encoded,initial)
    if saved is None:
        print('完成 TODO 6，得到 12 行、4 列的得分。')
        return
    assert saved.shape==(12,4) and final.shape==(2,2,8)
    optimizer=torch.optim.Adam([*rnn.parameters(),*readout.parameters()],lr=.03)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        logits,_=score(encoded,initial)
        loss=None  # TODO 7：对原始得分与整数标签求平均交叉熵。
        if loss is None:
            print('完成 TODO 7，用位置对齐的标签训练。')
            return
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(rnn.parameters())+list(readout.parameters()),1.)
        optimizer.step()

    with torch.no_grad():
        logits,_=score(encoded,initial)
        ppl=math.exp(F.cross_entropy(logits,labels))
        prefix=F.one_hot(torch.tensor([[0],[1],[2]]),v).float()
        prediction,_=score(prefix,torch.zeros(layers,1,h))
        next_id=None  # TODO 8：读取前缀末步的贪心类别。
        if next_id is None:
            print('完成 TODO 8，先读完字符 abc 再给下一项。')
            return
    assert int(logits.argmax(1).eq(labels).sum())==12 and next_id==3
    print(f'12/12，冻结 PPL {ppl:.6f}，abc 的下一项 {char[next_id]}')


if __name__=='__main__':
    main()
