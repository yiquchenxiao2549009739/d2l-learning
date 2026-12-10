"""8.5 综合练习：在两条字符流上训练可生成下一字符的 RNN。"""
import math

import torch
from torch.nn import functional as F


def main():
    letters = 'abcd'
    ids = torch.tensor([[0,1,2,3,0,1,2], [2,3,0,1,2,3,0]])
    x, y = ids[:, :-1], ids[:, 1:]
    v, h = len(letters), 6
    g = torch.Generator().manual_seed(8505)
    wx = (.15*torch.randn(v,h,generator=g)).requires_grad_()
    wh = (.15*torch.randn(h,h,generator=g)).requires_grad_()
    wo = (.15*torch.randn(h,v,generator=g)).requires_grad_()
    bh = torch.zeros(h,requires_grad=True)
    bo = torch.zeros(v,requires_grad=True)
    params = [wx,wh,wo,bh,bo]

    def forward(steps, state):
        encoded = None  # TODO 1：将 (B,T) 转成时间优先的独热浮点张量。
        if encoded is None:
            return None, state
        logits = []
        for current in encoded:
            step = None  # TODO 2：用当前输入、旧状态、偏置和 tanh 更新状态。
            if step is None:
                return None, state
            state = step
            score = None  # TODO 3：从新状态得到 v 类得分。
            if score is None:
                return None, state
            logits.append(score)
        return torch.cat(logits,dim=0), state

    labels = None  # TODO 4：把标签按时间优先的顺序展平。
    scores, _ = forward(x,torch.zeros(2,h))
    if labels is None or scores is None:
        print('先完成 TODO 1–4，核对得分和标签的时间顺序。')
        return
    assert scores.shape == (12,4)
    assert labels.tolist() == [1,3,2,0,3,1,0,2,1,3,2,0]
    for _ in range(60):
        logits, _ = forward(x,torch.zeros(2,h))
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        with torch.no_grad():
            norm = None  # TODO 5：按所有参数梯度求全局 L2 范数。
            if norm is None:
                print('完成 TODO 5，计算裁剪前的梯度范数。')
                return
            scale = min(1.0, .5 / max(float(norm), 1e-12))
            for p in params:
                updated = None  # TODO 6：用学习率0.5及裁剪系数做 SGD 更新。
                if updated is None:
                    print('完成 TODO 6，更新后清空梯度。')
                    return
                p.grad = None

    with torch.no_grad():
        scores, _ = forward(x,torch.zeros(2,h))
        ce = F.cross_entropy(scores,labels)
        ppl = None  # TODO 7：用冻结模型的平均交叉熵求困惑度。
        logits, _ = forward(torch.tensor([[0,1,2]]),torch.zeros(1,h))
        next_id = None  # TODO 8：选预热后最后一行得分的最大类。
        if ppl is None or next_id is None:
            print('完成 TODO 7–8，核对困惑度和贪心下一项。')
            return
    assert (scores.argmax(1)==labels).sum() == 12 and next_id == 3
    print(f'训练样本 12/12，困惑度 {ppl:.6f}，abc 的下一项 {letters[next_id]}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
